"""评估agent，读取已完成执行轨迹，组织独立标签评估、资源测量并输出报告。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, pstdev


from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES
from apt_detection_agent.agent.trace import (
    read_investigation,
    read_trace_document,
    run_metadata_path,
    trace_path,
)
from apt_detection_agent.evaluation.labels import load_ground_truth
from apt_detection_agent.evaluation.metrics import (
    _history_by_lineage,
    confusion_metrics,
    evaluate_run,
    ratio,
)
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
            raise ValueError(
                "cold_integrated/warm_cached profile must be recorded explicitly"
            )
        identity = row["partition"]
        if identity not in expected or identity in groups[key]:
            raise ValueError("duplicate or unregistered partition result")
        path = Path(row["metrics"])
        result = json.loads(path.read_text())
        metadata = result["metadata"]
        if (
            metadata["partition"] != identity
            or metadata["freeze_hash"] != config["freeze_hash"]
        ):
            raise ValueError("metric identity differs from report grid/freeze")
        profile = metadata.get("execution_profile")
        if profile != key[1] or metadata.get("warm_cached") is not (
            profile == "warm_cached"
        ):
            raise ValueError("report profile differs from measured run metadata")
        if not metadata.get("hardware_profile") or not metadata.get(
            "concurrency_profile"
        ):
            raise ValueError("report requires frozen hardware/concurrency identity")
        streaming = result.get("streaming", {})
        if streaming and any(
            streaming.get(k) != metadata[k]
            for k in (
                "execution_profile",
                "warm_cached",
                "hardware_profile",
                "concurrency_profile",
            )
        ):
            raise ValueError("efficiency metadata differs from recorded telemetry")
        groups[key][identity] = result
        inputs.append(
            {
                "configuration": key[0],
                "execution_profile": key[1],
                "partition": identity,
                "metrics_hash": file_hash(path),
            }
        )
    output = []
    # 检查配置网格完整性后分别聚合分区统计。
    for (name, cache), results in sorted(groups.items()):
        if set(results) != expected:
            raise ValueError("incomplete partition results")
        identities = {
            digest(
                {
                    k: value["metadata"][k]
                    for k in (
                        "execution_profile",
                        "hardware_profile",
                        "concurrency_profile",
                    )
                }
            )
            for value in results.values()
        }
        if len(identities) != 1:
            raise ValueError(
                "hardware/concurrency changed within one report configuration"
            )
        node_only = {value["metadata"]["node_only"] for value in results.values()}
        if len(node_only) != 1:
            raise ValueError("baseline capabilities differ within one configuration")
        output.append(
            {
                "configuration": name,
                "execution_profile": cache,
                "warm_cached": cache == "warm_cached",
                "efficiency_table": (
                    "main" if cache == "cold_integrated" else "extension"
                ),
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
        "cold_integrated": [
            row for row in output if row["execution_profile"] == "cold_integrated"
        ],
        "warm_cached": [
            row for row in output if row["execution_profile"] == "warm_cached"
        ],
        "inputs": inputs,
    }


def report_main(argv=None):
    """读取报告配置并保存跨分区汇总。"""
    parser = argparse.ArgumentParser(
        description="Evaluate system performance, investigation outcomes and detection delays"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    atomic_json(args.output, build_report(json.loads(args.config.read_text())))


def read_completed_run(path):
    """核验当前格式的完整训练轨迹并重建决策和临时案件快照。"""
    root = Path(path)
    paths = MethodPaths(root, "agent")
    files = {
        "run.json": paths.runtime / "run.json",
        "events.jsonl": paths.traces / "events.jsonl",
        "investigation.json": paths.predictions / "investigation.json",
    }
    names = tuple(files)
    for name in names:
        source = files[name]
        if source.is_symlink() or not source.is_file():
            raise ValueError("run requires regular completed artifacts")
    hashes = {name: file_hash(files[name]) for name in names}
    manifest = json.loads(run_metadata_path(root).read_text())
    task = manifest["task"]
    if manifest.get("status") == "failed":
        raise ValueError("failed execution cannot be used as a completed rollout")
    if task["split_role"] != "agent_train" or manifest.get("done") is not True:
        raise ValueError("training signals require completed Agent-Train rollouts")
    if not manifest.get("policy_hash") or not manifest.get("termination_reason"):
        raise ValueError("missing completed run identity")
    ablations = manifest.get("ablations")
    if (
        not isinstance(ablations, dict)
        or set(ablations)
        != {
            "disable_memory",
            "disable_detector",
            "disable_history",
            "disable_compaction",
        }
        or any(type(v) is not bool for v in ablations.values())
    ):
        raise ValueError("completed run requires explicit ablation identity")
    resources = {
        **task["resource_hashes"],
        "policy": manifest["policy_hash"],
        "ablations": digest(ablations),
    }
    tool_result = None
    spans, previous, decisions, snapshots = [], None, [], []
    initial_incidents, initial_state = [], None
    pending = None
    context = None
    # 顺序验证跨度链并重建实际执行的状态和卡片来源。
    for row in read_trace_document(trace_path(root))["events"]:
        body = {key: value for key, value in row.items() if key != "span_hash"}
        if (
            row["sequence_id"] != len(spans) + 1
            or row["previous_hash"] != previous
            or row["span_hash"] != digest(body)
            or row["rollout_id"] != task["run_id"]
            or row["resource_refs"] != resources
        ):
            raise ValueError("span integrity or resource identity mismatch")
        if row["kind"] == "initial_state":
            state = row["payload"]
            if (
                spans
                or initial_state is not None
                or not task.get("source_checkpoint_hash")
            ):
                raise ValueError("unexpected warm-start initial state")
            memory = state["memory"]
            if (
                state["source_checkpoint_hash"] != task["source_checkpoint_hash"]
                or state["source_memory_hash"] != task["initial_memory_hash"]
                or state["initial_memory_hash"] != digest(memory)
                or state["visible_until_exclusive"]
                != task["initial_visible_until_exclusive"]
                or memory["run_id"] != task["run_id"]
                or memory["partition"] != task["partition"]
            ):
                raise ValueError("warm-start source/memory identity mismatch")
            initial_incidents = [
                case["provisional_malicious_nodes"]
                for case in memory["cases"].values()
                if case["provisional_malicious_nodes"]
                and case["status"] not in CLOSED_CASE_STATUSES
            ]
            if state["initial_incidents"] != initial_incidents:
                raise ValueError("initial incidents differ from public warm memory")
            initial_state = state
        elif row["kind"] == "decision_start":
            if pending is not None:
                raise ValueError("incomplete decision boundary")
            pending = row["span_id"]
            context = row["payload"].get("context")
            tool_result = None
        elif row["kind"] == "decision_end":
            if pending is None or row["parent_span_id"] != pending:
                raise ValueError("decision end has no matching start")
            decision = dict(row["payload"])
            if "context_ref" in decision:
                if decision["context_ref"] != pending or context is None:
                    raise ValueError("decision refers to a missing context")
                decision["context"] = context
            decisions.append(decision)
            pending = None
        elif row["kind"] == "tool":
            if (
                pending is None
                or row["parent_span_id"] != pending
                or tool_result is not None
            ):
                raise ValueError("invalid tool producer boundary")
            tool_result = row["payload"]
        elif row["kind"] == "memory_transaction":
            snapshot = row["payload"].get("provisional")
            if snapshot is not None:
                if pending is None or snapshot["decision_index"] != len(decisions):
                    raise ValueError("provisional snapshot belongs to another decision")
                snapshots.append(snapshot)
        previous = row["span_hash"]
        spans.append(row)
    if pending is not None or not decisions:
        raise ValueError("rollout has incomplete or empty decisions")
    if task.get("source_checkpoint_hash") and initial_state is None:
        raise ValueError("warm task lacks its pinned source memory")
    investigation = read_investigation(root)
    history = investigation["alert_history"]
    grouped = _history_by_lineage(history)
    alerts = investigation["alerts"]
    expected = {
        key: rows[-1] for key, rows in grouped.items() if rows[-1]["status"] == "active"
    }
    if (
        len(alerts) != len(expected)
        or {row["alert_id"]: row for row in alerts} != expected
    ):
        raise ValueError("final alerts differ from executed version history")
    if any(
        file_hash(files[name]) != expected_hash
        for name, expected_hash in hashes.items()
    ):
        raise ValueError("run changed during post-rollout evaluation")
    return {
        "manifest": manifest,
        "snapshots": snapshots,
        "alerts": alerts,
        "initial_incidents": initial_incidents,
        "decisions": decisions,
        "spans": spans,
        "artifact_hashes": hashes,
        "source_run_hash": digest(hashes),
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
    counts = {
        key: sum(result["node"][key] for result in results)
        for key in ("tp", "fp", "tn", "fn")
    }
    micro = confusion_metrics(**counts)
    macro = {
        key: mean_std([result["node"][key] for result in results])
        for key in ("precision", "recall", "f1", "accuracy", "mcc")
    }
    detected = sum(result["attack"]["detected"] for result in results)
    total = sum(result["attack"]["total"] for result in results)
    coverages = [
        row["node_coverage"] for result in results for row in result["per_attack"]
    ]
    output = {
        "partitions": len(results),
        "node_micro": micro,
        "node_macro": macro,
        "attack_micro": {
            "detected": detected,
            "total": total,
            "recall": ratio(detected, total),
            "macro_node_coverage": mean(coverages) if coverages else None,
        },
    }
    if all("alert_graph" in result for result in results):
        tp, fp, fn = [
            sum(result["alert_graph"][key] for result in results)
            for key in ("agtp", "agfp", "agfn")
        ]
        output["alert_graph_micro"] = {
            "agtp": tp,
            "agfp": fp,
            "agfn": fn,
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        }
    return output


def evaluate_agent_output(settings, output):
    # GT 仅在独立的完成后评价命令中加载，不进入准备配置、工具或策略。

    """读取独立标签评估已保存调查，保留原始运行用量。"""
    attacks, starts = load_ground_truth(
        settings["evaluation"]["source_metadata"], settings["task"]["partition"]
    )
    universe = json.loads(Path(settings["evaluation"]["universe"]).read_text())
    if isinstance(universe, dict):
        if file_hash(universe["path"]) != universe["hash"]:
            raise ValueError("evaluation universe changed")
        universe = json.loads(Path(universe["path"]).read_text())
    investigation = read_investigation(output)
    results = MethodPaths(Path(output), "agent").results
    current = json.loads((results / "resources.json").read_text())
    usage = current["runtime"]
    result = evaluate_run(
        universe,
        attacks,
        investigation["alerts"],
        investigation["alert_history"],
        starts,
        usage,
    )
    manifest = json.loads(run_metadata_path(output).read_text())
    result["metadata"] = {
        "partition": settings["task"]["partition"],
        "run_status": manifest["status"],
        "purpose": "agent_evaluation",
        "evaluation_period": "full_fixed_test_graph_population",
    }
    result["evaluation_status"] = "complete"
    atomic_json(results / "metrics.json", result, indent=2)
    return result["node"]
