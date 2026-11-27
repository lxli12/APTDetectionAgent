"""实验评价编排、跨运行汇总和报告。"""

# 模块关系：独立评价链路：读取已保存运行及必要标签 → 对齐评价范围 → 计算指标并写出报告；本模块的标签与结果不得回流调查上下文。

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
import argparse
import json

from env.schemas import TERMINAL_CASE_STATUSES
from env.trace import read_investigation, read_trace_document, run_metadata_path
from evaluation.detection_metrics import confusion_metrics, ratio
from evaluation.ground_truth import load_ground_truth
from evaluation.investigation_metrics import (
    _history_by_lineage,
    evaluate_node_submission,
    evaluate_run,
)
from evaluation.system_metrics import summarize_usage
from preprocessing.datasets import source_TEST as TEST
from storage import atomic_json, digest, file_hash, require_test_inputs


# 用途：组合检测、调查和系统指标，生成独立评价报告。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：字典（freeze_hash, partitions, std_ddof, cold_integrated, warm_cached,
# inputs）。
def build_report(config):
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
        if metadata["partition"] != identity or metadata[
            "freeze_hash"
        ] != config["freeze_hash"]:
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
            raise ValueError(
                "incomplete partition results"
            )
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


# 用途：解析评价报告命令行参数并写出报告。
# 输入：argv：CLI 参数序列；None 时由 argparse 读取进程参数；默认 None。
# 返回：None；具体状态／文件更新见下方执行步骤。
def report_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate system performance, investigation outcomes and detection delays"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    atomic_json(args.output, build_report(json.loads(args.config.read_text())))


# 用途：验证运行确实完成及当前接口身份一致后读取结果，拒绝未完成轨迹。
# 输入：path：待读取、写入或核验的路径。
# 返回：字典（manifest, snapshots, alerts, initial_incidents, decisions, spans,
# artifact_hashes, source_run_hash）。
def read_completed_run(path):
    root = Path(path)
    names = (
        (
            "run.json",
            "events.jsonl" if (root / "events.jsonl").exists() else "trace.json",
            "investigation.json",
        )
        if (root / "run.json").exists()
        else (
            "manifest.json",
            "spans.jsonl",
            "final_alerts.json",
            "alert_history.jsonl",
            "provisional_snapshots.jsonl",
        )
    )
    for name in names:
        source = root / name
        if source.is_symlink() or not source.is_file():
            raise ValueError("run requires regular completed artifacts")
    hashes = {name: file_hash(root / name) for name in names}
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
    trace_path = root / (
        "events.jsonl"
        if (root / "events.jsonl").exists()
        else "trace.json" if (root / "trace.json").exists() else "spans.jsonl"
    )
    for row in read_trace_document(trace_path)["events"]:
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
                and case["status"] not in TERMINAL_CASE_STATUSES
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
    # 旧产物存在重复摘要时仍验证一致性；新格式直接使用唯一轨迹重建卡片。
    if (
        "provisional_snapshots" in investigation
        and investigation["provisional_snapshots"] != snapshots
    ):
        raise ValueError("provisional snapshots differ from executed trace")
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
        file_hash(root / name) != expected_hash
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


# 用途：解析 Agent 评价命令并读取已完成运行。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：None；具体状态／文件更新见下方执行步骤。
def evaluate_main():
    parser = argparse.ArgumentParser(
        description="Evaluate system performance, investigation outcomes and detection delays"
    )
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--partition")
    parser.add_argument(
        "--universe",
        type=Path,
        required=True,
        help="JSON unique source node:UUID array",
    )
    parser.add_argument(
        "--submission", type=Path, help="JSON active alert array or baseline node array"
    )
    parser.add_argument(
        "--run",
        type=Path,
        help="Completed Agent-Train run; output post-rollout scalar training signals",
    )
    parser.add_argument(
        "--alert-history", type=Path, help="Complete versioned alert JSONL"
    )
    parser.add_argument(
        "--usage",
        type=Path,
        help="Measured runner usage, including execution profile/hardware/concurrency",
    )
    parser.add_argument(
        "--expected-manifest",
        type=Path,
        required=True,
        help="Previously frozen hidden split manifest",
    )
    parser.add_argument("--node-only", action="store_true")
    parser.add_argument("--frozen-inventory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.run and not args.usage:
        parser.error(
            "formal metric scoring requires --usage with execution profile identity"
        )
    if not args.run and (not args.partition or not args.submission):
        parser.error("metric scoring requires --partition and --submission")
    if not args.run and not args.node_only and not args.alert_history:
        parser.error("alert scoring requires complete --alert-history")
    if args.run and (
        args.node_only or args.submission or args.alert_history or args.usage
    ):
        parser.error(
            "--run training signals cannot be combined with metric submission options"
        )
    manifest = json.loads(args.expected_manifest.read_text())
    run = read_completed_run(args.run) if args.run else None
    partition = run["manifest"]["task"]["partition"] if run else args.partition
    if run and args.partition and partition != args.partition:
        parser.error("run partition differs from --partition")

    freeze_hash = None
    if partition in TEST:
        if not args.frozen_inventory:
            parser.error("Agent-Test scoring requires the test input manifest")

        freeze_hash = require_test_inputs(args.frozen_inventory)
    attacks, starts = load_ground_truth(args.upstream, partition, manifest)
    universe = json.loads(args.universe.read_text())
    submission = json.loads(args.submission.read_text()) if args.submission else None
    usage = json.loads(args.usage.read_text()) if args.usage else {}
    if not run:

        summarize_usage(usage)
        if not usage.get("execution_profile"):
            parser.error("usage must identify cold_integrated or warm_cached execution")
    if run:
        from evaluation.reward import training_signals

        result = training_signals(run, attacks, universe)
    elif args.node_only:
        result = evaluate_node_submission(universe, attacks, submission)
    else:
        history = [
            json.loads(line)
            for line in args.alert_history.read_text().splitlines()
            if line.strip()
        ]
        result = evaluate_run(universe, attacks, submission, history, starts, usage)
    if not run:
        result["metadata"] = {
            **{
                k: usage[k]
                for k in (
                    "execution_profile",
                    "warm_cached",
                    "hardware_profile",
                    "concurrency_profile",
                )
            },
            "partition": partition,
            "node_only": args.node_only,
            "freeze_hash": freeze_hash,
            "ground_truth_manifest_hash": digest(manifest),
            "universe_hash": file_hash(args.universe),
            "submission_hash": file_hash(args.submission),
        }
    atomic_json(args.output, result)


# 用途：汇总多次独立运行的均值、标准差和有效样本数。
# 输入：values：待转换、校验或计算的输入值。
# 返回：字典（mean, std, n_valid, n_unavailable）。
def mean_std(values):
    valid = [value for value in values if value is not None]
    return {
        "mean": mean(valid) if valid else None,
        "std": pstdev(valid) if valid else None,
        "n_valid": len(valid),
        "n_unavailable": len(values) - len(valid),
    }


# 用途：按数据分区汇总评价结果，保留各分区来源。
# 输入：results：各数据分区已经计算的结果。
# 返回：output。
def aggregate_partitions(results):
    """Aggregate metrics across the configured dataset partitions."""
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


# 用途：对已保存 Agent 输出执行独立评价并发布评价状态。
# 输入：settings：本次已解析并冻结的运行设置。
#       output：本阶段的输出位置。
# 返回：result['node']。
def evaluate_agent_output(settings, output):
    # GT 仅在独立的完成后评价命令中加载，不进入准备配置、工具或策略。

    attacks, starts = load_ground_truth(
        settings["evaluation"]["source_metadata"], settings["partition"]
    )
    universe = json.loads(Path(settings["evaluation"]["universe"]).read_text())
    if isinstance(universe, dict):
        if file_hash(universe["path"]) != universe["hash"]:
            raise ValueError("evaluation universe changed")
        universe = json.loads(Path(universe["path"]).read_text())
    investigation = read_investigation(output)
    current = (
        json.loads((output / "metrics.json").read_text())
        if (output / "metrics.json").exists()
        else {}
    )
    usage = current.get("runtime")
    if usage is None:
        usage = json.loads((output / "resource_usage.json").read_text())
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
        "partition": settings["partition"],

        "run_status": manifest["status"],
        "purpose": "agent_train_diagnostic",
        "evaluation_period": "full_fixed_test_graph_population",
    }
    result.update(
        {
            key: current[key]
            for key in ("runtime", "tools", "api_cost_usd", "cost_note")
            if key in current
        }
    )
    result["evaluation_status"] = "complete"
    atomic_json(output / "metrics.json", result, indent=2)
    return result["node"]
