"""评估agent，读取已完成执行轨迹，组织独立标签评估、资源测量并输出报告。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, pstdev


from apt_detection_agent.agent.trace import read_investigation, investigation_completed, read_trace_document, run_metadata_path, trace_path
from apt_detection_agent.evaluation.labels import build_positive_windows, load_ground_truth, load_label_manifest, load_evaluation_universe
from apt_detection_agent.evaluation.metrics import confusion_metrics, evaluate_run, ratio
from apt_detection_agent.utils.storage import atomic_json, digest, file_hash
from apt_detection_agent.utils.configuration import MethodPaths


def build_report(config):
    """核对分区、冻结配置与执行资源后汇总独立评估报告。"""
    partitions = config["partitions"]
    if not partitions or len(set(partitions)) != len(partitions):
        raise ValueError("report partitions must be nonempty and unique")
    expected = set(partitions)
    groups, inputs = defaultdict(dict), []
    # 加载每次运行并校验实验身份和分区归属。
    for row in config["runs"]:
        key = (row["configuration"], row["execution_profile"])
        if row["execution_profile"] not in {"cold_integrated", "warm_cached"}:
            raise ValueError("cold_integrated/warm_cached profile must be recorded explicitly")
        identity = row["partition"]
        if identity not in expected or identity in groups[key]:
            raise ValueError("duplicate or unregistered partition result")
        path = Path(row["metrics"])
        result = json.loads(path.read_text())
        metadata = result["metadata"]
        if metadata["partition"] != identity or metadata["freeze_hash"] != config["freeze_hash"]:
            raise ValueError("metric identity differs from report grid/freeze")
        profile = metadata.get("execution_profile")
        if profile != key[1] or metadata.get("warm_cached") is not (profile == "warm_cached"):
            raise ValueError("report profile differs from measured run metadata")
        if not metadata.get("hardware_profile") or not metadata.get("concurrency_profile"):
            raise ValueError("report requires frozen hardware/concurrency identity")
        streaming = result.get("streaming", {})
        if "execution_profile" in streaming and any(
            streaming.get(k) != metadata[k] for k in ("execution_profile", "warm_cached", "hardware_profile", "concurrency_profile")
        ):
            raise ValueError("efficiency metadata differs from recorded telemetry")
        groups[key][identity] = result
        inputs.append({"configuration": key[0], "execution_profile": key[1], "partition": identity, "metrics_hash": file_hash(path)})
    output = []
    # 检查配置网格完整性后分别聚合分区统计。
    for (name, cache), results in sorted(groups.items()):
        if set(results) != expected:
            raise ValueError("incomplete partition results")
        identities = {
            digest({k: value["metadata"][k] for k in ("execution_profile", "hardware_profile", "concurrency_profile")})
            for value in results.values()
        }
        if len(identities) != 1:
            raise ValueError("hardware/concurrency changed within one report configuration")
        node_only = {value["metadata"]["node_only"] for value in results.values()}
        if len(node_only) != 1:
            raise ValueError("baseline capabilities differ within one configuration")
        output.append(
            {
                "configuration": name,
                "execution_profile": cache,
                "warm_cached": cache == "warm_cached",
                "efficiency_table": ("main" if cache == "cold_integrated" else "extension"),
                "per_partition": results,
                "aggregate": aggregate_partitions([results[p] for p in partitions]),
            }
        )
    if not output:
        raise ValueError("empty report grid")
    return {
        "freeze_hash": config["freeze_hash"],
        "partitions": partitions,
        "std_ddof": 0,
        "cold_integrated": [row for row in output if row["execution_profile"] == "cold_integrated"],
        "warm_cached": [row for row in output if row["execution_profile"] == "warm_cached"],
        "inputs": inputs,
    }


def report_main(argv=None):
    """读取报告配置并保存跨分区汇总。"""
    parser = argparse.ArgumentParser(description="Evaluate system performance, investigation outcomes and detection delays")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    atomic_json(args.output, build_report(json.loads(args.config.read_text())))


def read_completed_run(path):
    """读取已完成的全程或限定窗口调查，按新格式提取 SFT 与奖励所需事实。"""
    root = Path(path)
    paths = MethodPaths(root, "agent")
    manifest = json.loads(run_metadata_path(root).read_text())
    if manifest["task"]["split_role"] != "agent_train" or not investigation_completed(manifest):
        raise ValueError("training signals require a completed Agent-Train segment")
    spans = read_trace_document(trace_path(root))["events"]
    starts, decisions, snapshots = {}, [], []
    initial_incidents = []
    for row in spans:
        kind, payload = row["kind"], row["payload"]
        if kind == "initial_state":
            initial_incidents = payload["initial_incidents"]
        elif kind == "decision_start":
            starts[row["span_id"]] = payload["context"]
        elif kind == "decision_end":
            decisions.append({**payload, "context": starts[payload["context_ref"]]})
        elif kind == "memory_transaction" and payload.get("provisional") is not None:
            snapshots.append(payload["provisional"])
    investigation = read_investigation(root)
    return {
        "manifest": manifest,
        "snapshots": snapshots,
        "alerts": investigation["alerts"],
        "initial_incidents": initial_incidents,
        "decisions": decisions,
        "spans": spans,
        "artifact_paths": {
            "run": str(paths.runtime / "run.json"),
            "decisions": str(trace_path(root)),
            "investigation": str(paths.investigation),
        },
        "source_run_id": manifest["task"]["run_id"],
    }


def mean_std(values):
    """统计有效分区的均值、总体标准差及缺失数量。"""
    valid = [value for value in values if value is not None]
    return {
        "mean": mean(valid) if valid else None,
        "std": pstdev(valid) if valid else None,
        "n_valid": len(valid),
        "n_unavailable": len(values) - len(valid),
    }


def aggregate_partitions(results):
    """分别聚合节点、攻击和告警图指标，保留微平均与宏平均。"""
    if not results:
        raise ValueError("at least one partition result is required")
    counts = {key: sum(result["node"][key] for result in results) for key in ("tp", "fp", "tn", "fn")}
    micro = confusion_metrics(**counts)
    macro = {key: mean_std([result["node"][key] for result in results]) for key in ("precision", "recall", "f1", "accuracy", "mcc")}
    detected = sum(result["attack"]["detected"] for result in results)
    total = sum(result["attack"]["total"] for result in results)
    # 按真实攻击数加权，避免再次读取逐攻击明细。
    coverage_sum = sum(result["attack"]["macro_node_coverage"] * result["attack"]["total"]
                       for result in results if result["attack"]["total"])
    output = {
        "partitions": len(results),
        "node_micro": micro,
        "node_macro": macro,
        "attack_micro": {
            "detected": detected,
            "total": total,
            "recall": ratio(detected, total),
            "macro_node_coverage": ratio(coverage_sum, total),
        },
    }
    if all("alert_graph" in result for result in results):
        tp, fp, fn = [sum(result["alert_graph"][key] for result in results) for key in ("agtp", "agfp", "agfn")]
        output["alert_graph_micro"] = {
            "agtp": tp,
            "agfp": fp,
            "agfn": fn,
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        }
    if all("online_node" in result and "tp" in result["online_node"] for result in results):
        tp, fp, fn = [sum(result["online_node"][key] for result in results) for key in ("tp", "fp", "fn")]
        output["online_node_micro"] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "undetectable": sum(result["online_node"]["undetectable"] for result in results),
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        }
    return output


def evaluate_agent_output(settings, output):
    # GT 仅在独立的完成后评价命令中加载，不进入准备配置、工具或策略。

    """读取独立标签评估已保存调查，保留原始运行用量。"""
    attacks, starts = load_ground_truth(settings["evaluation"]["source_metadata"], settings["task"]["partition"])
    universe = load_evaluation_universe(settings["task"]["partition"], settings["prepare_path"])
    campaigns = next(
        p["campaigns"]
        for p in load_label_manifest(settings["evaluation"]["source_metadata"])["partitions"]
        if p["partition"] == settings["task"]["partition"]
    )
    investigation = read_investigation(output)
    results = MethodPaths(Path(output), "agent").results
    windows = json.loads((results / "window_timings.json").read_text())
    campaign_ends = {c["campaign_id"]: c["attack_end_ns"] for c in campaigns}
    source = settings.get("dataset")
    scope = set(universe)
    positives = (
        build_positive_windows(
            settings["task"]["partition"],
            {key: nodes & scope for key, nodes in attacks.items()},
            starts,
            campaign_ends,
            windows,
            source,
        )
        if source
        else None
    )
    result = evaluate_run(
        universe,
        attacks,
        investigation["alerts"],
        investigation["alert_history"],
        starts,
        effectiveness_only=True,
        agent_windows=windows,
        campaign_ends=campaign_ends,
        positives=positives,
    )
    if positives is None:
        result["online_node"] = {"status": "unavailable_missing_dataset_identity"}
    manifest = json.loads(run_metadata_path(output).read_text())
    result["metadata"] = {
        "partition": settings["task"]["partition"],
        "run_status": manifest["status"],
        "purpose": "agent_evaluation",
        "evaluation_period": (
            "full_population_at_segment_end"
            if settings["task"].get("window_count") is not None or settings["task"].get("start_window", 1) != 1
            else "full_fixed_test_graph_population"
        ),
        "start_window": settings["task"]["start_window"],
        "window_count": settings["task"]["window_count"],
    }
    result["evaluation_status"] = "complete"
    write_agent_evaluation(results, result)
    return result["node"]


def write_agent_evaluation(results, result):
    """先发布逐攻击明细，再发布整次评估的汇总及完成状态。"""
    result = result.copy()
    comparison = result.pop("node_comparison")
    delays = {row["campaign_id"]: row for row in result.pop("per_attack_ttd")}
    matches = {row["campaign_id"]: row["alert_id"] for row in result.pop("alert_graph_matching")}
    details = {}
    for row in result.pop("per_attack"):
        campaign = row["campaign_id"]
        details[campaign] = {
            "detected": row["detected"], "node_coverage": row["node_coverage"],
            "event_time_detection": delays[campaign]["event_time_detection"],
            "first_detection": {k: v for k, v in delays[campaign].items() if k not in {"campaign_id", "event_time_detection"}},
            "final_matched_alert_id": matches.get(campaign),
        }
    atomic_json(results / "per_attack.json", details, indent=2)
    atomic_json(results / "node_comparison.json", comparison, indent=2)
    atomic_json(results / "metrics.json", result, indent=2)
