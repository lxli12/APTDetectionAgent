"""读取已完成执行轨迹，组织独立标签评估、资源测量并输出报告。"""

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
import argparse
import json
from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES
from apt_detection_agent.agent.trace import read_investigation, read_trace_document, run_metadata_path
from apt_detection_agent.evaluation.metrics import confusion_metrics, ratio, distribution, summarize_usage
from apt_detection_agent.evaluation.labels import load_ground_truth
from apt_detection_agent.evaluation.metrics import _history_by_lineage, evaluate_node_submission, evaluate_run
from apt_detection_agent.preprocessing.dataset import source_TEST as TEST
from apt_detection_agent.utils.storage import atomic_json, digest, file_hash, require_test_inputs
from bisect import bisect_right
from importlib.metadata import PackageNotFoundError, version as package_version
from math import ceil, isfinite
from statistics import median
import math
import os
import platform
import time
from apt_detection_agent.detectors.configuration import load_config
from apt_detection_agent.detectors.inference import score_is_anomalous
from apt_detection_agent.detectors.artifacts import compact_score_rows, iter_visible_rows, load_deployment, score_release_end
from apt_detection_agent.evaluation.metrics import ratio
from apt_detection_agent.preprocessing.dataset import DatasetAdapter, source_TRAIN as TRAIN
from apt_detection_agent.environment.windows import SourceCalendar
from apt_detection_agent.environment.windows import verify_timing_evidence
from apt_detection_agent.utils.configuration import WINDOW_NS
from apt_detection_agent.utils.storage import atomic_json, digest, file_hash
from apt_detection_agent.utils.configuration import load_yaml, project_paths, resolve_root_paths
from apt_detection_agent.learning.reward import training_signals
import torch
from apt_detection_agent.detectors.service import load_public_registry
from apt_detection_agent.detectors.service import FrozenDetectorRegistry, load_backends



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
    parser = argparse.ArgumentParser(
        description="Evaluate system performance, investigation outcomes and detection delays"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    atomic_json(args.output, build_report(json.loads(args.config.read_text())))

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

def mean_std(values):
    valid = [value for value in values if value is not None]
    return {
        "mean": mean(valid) if valid else None,
        "std": pstdev(valid) if valid else None,
        "n_valid": len(valid),
        "n_unavailable": len(values) - len(valid),
    }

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



def hardware_inventory():
    result = {
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
    }
    for name, path in {
        "cpu_quota": "/sys/fs/cgroup/cpu.max",
        "memory_limit": "/sys/fs/cgroup/memory.max",
    }.items():
        result[name] = Path(path).read_text().strip() if Path(path).is_file() else None
    for package in ("torch", "torch-geometric", "numpy", "scipy"):
        try:
            result[package] = package_version(package)
        except PackageNotFoundError:
            result[package] = None
    if result["torch"]:

        result["cuda_runtime"] = torch.version.cuda
        result["gpus"] = [
            {
                "name": torch.cuda.get_device_name(i),
                "memory_bytes": torch.cuda.get_device_properties(i).total_memory,
            }
            for i in range(torch.cuda.device_count())
        ]
    return result

def measurement_templates(cfg, partition):
    """Private Train preparation does not imply an admitted public Registry."""

    if "preparation_config" in cfg:
        if partition not in TRAIN:
            raise PermissionError("private preparation measurement is Train-only")
        path = cfg["preparation_config"]
        if file_hash(path) != cfg["preparation_config_hash"]:
            raise ValueError("preparation configuration changed")
        preparation = load_config(path)
        selected = [
            s
            for s in preparation.detectors
            if s.enabled and partition in s.supported_partitions
        ]
        if not selected:
            raise ValueError("no detector supports the measurement partition")
        return {s.template_id: s.public_metadata() for s in selected}
    return load_public_registry(cfg["detector_registry"], cfg["detector_registry_hash"])

def measure_main(argv=None):
    # 只有冷推理测量需要 core 模型依赖。

    parser = argparse.ArgumentParser(
        description="Evaluate system performance, investigation outcomes and detection delays"
    )
    parser.add_argument("--hardware", action="store_true")
    parser.add_argument("--config", type=Path)
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    if args.hardware:
        print(json.dumps(hardware_inventory(), indent=2))
        return
    if not args.config:
        parser.error("--config required")

    cfg = (
        resolve_root_paths(json.loads(args.config.read_text()))
        if args.config.suffix.lower() == ".json"
        else load_yaml(args.config)
    )
    partition = cfg["partition"]
    if cfg["hardware_profile"] != hardware_inventory():
        raise ValueError("hardware/runtime differs from frozen measurement profile")
    output_root = Path(cfg.get("result_root", project_paths()["result_root"])).resolve()
    output = Path(cfg["output"]).resolve()
    if output_root not in output.parents:
        raise ValueError("timing output must be below result_root")
    templates = measurement_templates(cfg, partition)
    artifacts = {
        key: load_deployment(path)[0] for key, path in cfg["deployments"].items()
    }
    # 本命令同时验证冷推理与离线评分一致性；运行资源没有可供比较的缓存评分。
    if any(a.get("artifact_kind") == "runtime_resources" for a in artifacts.values()):
        raise ValueError(
            "cold/cache validation requires a separate preparation with offline_scoring=true"
        )
    selected = {
        key
        for key, meta in templates.items()
        if partition in meta.get("supported_partitions", [partition])
    }
    if set(artifacts) != selected or any(
        a.get("production_data") is not True for a in artifacts.values()
    ):
        raise ValueError(
            "time every admitted real detector, without dropping slow ones"
        )

    calendar = SourceCalendar.for_partition(partition)
    bounds = list(calendar.intervals)
    windows = [list(window) for window in calendar.windows(bounds[0][0], bounds[-1][1])]
    db = cfg.get("database", {})
    adapter = DatasetAdapter(
        partition,
        bounds,
        db.get("relations") or cfg.get("relations"),
        db.get("snapshot_id") or cfg.get("snapshot_id"),
    )
    try:
        manager = FrozenDetectorRegistry(
            partition,
            artifacts,
            templates,
            profile="cold_integrated",
            hardware_profile=cfg["hardware_profile"],
            concurrency_profile=cfg["concurrency_profile"],
            qualification_mode=True,
            backends=load_backends(
                {k: v["runtime_backend"] for k, v in artifacts.items()}, adapter
            ),
        )
        result = collect(
            manager, adapter, windows, output, **cfg.get("measurement", {})
        )
        print(json.dumps(result))
        if not result["execution_checks_passed"]:
            raise SystemExit(2)
    finally:
        adapter.close()

def comparison_summary(
    actual, expected, atol=1e-8, rtol=1e-5, threshold=None, calibration=None
):
    """PyTorch allclose defaults/formula; cached values are the reference.

    https://docs.pytorch.org/docs/2.8/generated/torch.allclose.html
    Identity fields and strict score > threshold decisions remain exact.
    Nonfinite scores are invalid even when both executions produce them.
    ECDF is a step function, so validate each percentile from its own score
    against the same frozen calibration rather than tolerancing CDF jumps.
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ecdf.html
    """

    # 'percentile'}})。
    def key(row):
        return digest(
            {k: v for k, v in row.items() if k not in {"score", "percentile"}}
        )

    left, right = sorted(compact_score_rows(actual), key=key), sorted(
        compact_score_rows(expected), key=key
    )
    identity = len(left) == len(right) and all(
        key(a) == key(b) for a, b in zip(left, right)
    )
    result = {
        "passed": False,
        "identity_equal": identity,
        "numeric_equal": False,
        "percentiles_valid": None,
        "percentile_changed_rows": None,
        "alarm_decisions_equal": None,
        "max_absolute_error": {"score": None, "percentile": None},
    }
    if not identity:
        return result
    finite = all(
        math.isfinite(row["score"])
        and (row["percentile"] is None or math.isfinite(row["percentile"]))
        for rows in (left, right)
        for row in rows
    )
    if not finite or any(
        (a["percentile"] is None) != (b["percentile"] is None)
        for a, b in zip(left, right)
    ):
        return result
    result["max_absolute_error"] = {
        k: max(
            (abs(a[k] - b[k]) for a, b in zip(left, right) if a[k] is not None),
            default=None if left and k == "percentile" else 0.0,
        )
        for k in ("score", "percentile")
    }
    fields = ("score", "percentile")
    if calibration is not None:
        distributions = (
            calibration.values() if isinstance(calibration, dict) else [calibration]
        )
        for values in distributions:
            if (
                not values
                or any(not math.isfinite(v) for v in values)
                or values != sorted(values)
            ):
                raise ValueError("finite sorted nonempty calibration required")
        fields = ("score",)
        result["percentiles_valid"] = all(
            row["percentile"] is None
            or row["percentile"] == bisect_right(values, row["score"]) / len(values)
            for rows in (left, right)
            for row in rows
            for values in [
                (
                    []
                    if row["percentile"] is None
                    else (
                        calibration[row["node_type"]]
                        if isinstance(calibration, dict)
                        else calibration
                    )
                )
            ]
        )
    if left and all(row["percentile"] is None for row in left):
        result["percentiles_valid"] = None
    result["percentile_changed_rows"] = sum(
        a["percentile"] != b["percentile"] for a, b in zip(left, right)
    )
    result["numeric_equal"] = all(
        a[k] is None or abs(a[k] - b[k]) <= atol + rtol * abs(b[k])
        for a, b in zip(left, right)
        for k in fields
    )
    if threshold is not None:
        if not all(
            math.isfinite(v)
            for v in (
                threshold.values() if isinstance(threshold, dict) else [threshold]
            )
        ):
            raise ValueError("nonfinite alarm threshold")
        result["alarm_decisions_equal"] = all(
            score_is_anomalous(a, threshold) == score_is_anomalous(b, threshold)
            for a, b in zip(left, right)
        )
    result["passed"] = (
        result["numeric_equal"]
        and result["alarm_decisions_equal"] is not False
        and result["percentiles_valid"] is not False
    )
    return result

def collect(
    manager,
    adapter,
    windows,
    output,
    atol=1e-8,
    rtol=1e-5,
    page_size=10000,
    stop_on_mismatch=False,
):

    if manager.profile != "cold_integrated" or not manager.qualification_mode:
        raise ValueError("cold preparation registry required")
    if (
        not windows
        or windows != sorted(windows)
        or len({tuple(w) for w in windows}) != len(windows)
        or any(s % WINDOW_NS or e - s != WINDOW_NS for s, e in windows)
        or page_size < 1
        or any(not math.isfinite(v) or v < 0 for v in (atol, rtol))
    ):
        raise ValueError("invalid full-window measurement configuration")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manager.reset()
    report = {
        "profile": "cold_integrated",
        "cold_start": True,
        "complete": False,
        "production_data": adapter.production,
        "partition": manager.partition,
        "hardware_profile": manager.hardware_profile,
        "concurrency_profile": manager.concurrency_profile,
        "artifact_hashes": manager.artifact_hashes,
        "expected_windows": windows,
        "windows": [],
        "equivalence_tolerance": {"absolute": atol, "relative": rtol},
        "equivalence_rule": {
            "formula": "abs(cold-cached) <= absolute + relative*abs(cached)",
            "reference": "https://docs.pytorch.org/docs/2.8/generated/torch.allclose.html",
            "alarm_decisions": "native selection or strict scalar cutoff decisions must agree",
            "percentiles": "exact ECDF reconstruction using shared frozen calibration when available; otherwise numeric comparison",
            "percentile_reference": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ecdf.html",
        },
        "equivalence": [],
    }
    atomic_json(output / "progress.json", report)
    try:
        # 遍历完整公开窗口，比较冷推理输出与可见缓存评分。
        for start, end in windows:
            phase = {"window_start_ns": start, "window_end_ns": end}
            atomic_json(
                output / "current-phase.json", {**phase, "phase": "source_read"}
            )
            source_started = time.perf_counter()
            edges, after = [], None
            while True:
                page = adapter.scan(start, end, after=after, limit=page_size)
                if any(not start <= e.event_ns < end for e in page):
                    raise ValueError("source page crosses window")
                if (
                    any((e.event_ns, e.edge_id) <= after for e in page)
                    if after
                    else False
                ):
                    raise ValueError("nonadvancing source page")
                edges.extend(page)
                if len(page) < page_size:
                    break
                after = (page[-1].event_ns, page[-1].edge_id)
            source_read_ms = (time.perf_counter() - source_started) * 1000
            before = {key: len(rows) for key, rows in manager.rows.items()}
            atomic_json(
                output / "current-phase.json",
                {**phase, "phase": "cold_execution", "edge_count": len(edges)},
            )
            row = manager.advance_window(start, end, edges)
            row["source_read_ms"] = source_read_ms
            row["all_detectors_ms"] += source_read_ms
            checks = {}
            mismatch = {}
            mismatch_inputs = {}
            for key, artifact in manager.artifacts.items():
                atomic_json(
                    output / "current-phase.json",
                    {**phase, "phase": "cache_comparison", "detector": key},
                )
                actual = manager.rows[key][before[key] :]
                expected = [
                    r
                    for r in iter_visible_rows(artifact, end)
                    if start < score_release_end(r) <= end
                ]
                calibration = getattr(
                    getattr(manager, "backends", {}).get(key), "calibration", None
                )
                if (
                    isinstance(calibration, dict)
                    and "sorted_benign_scores" in calibration
                ):
                    calibration = calibration["sorted_benign_scores"]
                checks[key] = {
                    **comparison_summary(
                        actual, expected, atol, rtol, artifact["threshold"], calibration
                    ),
                    "cold_rows": len(actual),
                    "cached_rows": len(expected),
                    "cold_hash": digest(list(compact_score_rows(actual))),
                    "cached_hash": digest(list(compact_score_rows(expected))),
                }
                if not checks[key]["passed"]:
                    mismatch[key] = {
                        "cold": list(compact_score_rows(actual, mismatch_inputs)),
                        "cached": list(compact_score_rows(expected, mismatch_inputs)),
                    }
            # Preserve the first example of each failure class. A harmless
            # numeric difference must not hide a later structural/decision bug.
            failures = (
                ("identity", "identity_equal"),
                ("alarm", "alarm_decisions_equal"),
                ("percentile", "percentiles_valid"),
                ("numeric", "numeric_equal"),
            )
            categories = {
                next(name for name, field in failures if check[field] is False)
                for check in checks.values()
                if not check["passed"]
            }
            pending = [
                category
                for category in sorted(categories)
                if not (output / f"first-{category}-mismatch.json").exists()
            ]
            if pending:
                # Multiple categories in one window share one payload; the
                # remaining files point to it instead of copying large inputs.
                diagnostic = f"first-{pending[0]}-mismatch.json"
                atomic_json(
                    output / diagnostic,
                    {
                        "window_start_ns": start,
                        "window_end_ns": end,
                        "tolerance": {"absolute": atol, "relative": rtol},
                        "detectors": mismatch,
                        "scorer_inputs": mismatch_inputs,
                    },
                )
                for category in pending[1:]:
                    atomic_json(
                        output / f"first-{category}-mismatch.json",
                        {"diagnostic_file": diagnostic},
                    )
            report["windows"].append(row)
            report["equivalence"].append(
                {"window_start_ns": start, "detectors": checks}
            )
            atomic_json(output / "progress.json", report)
            atomic_json(
                output / "current-phase.json", {**phase, "phase": "window_complete"}
            )
            if mismatch and stop_on_mismatch:
                raise ValueError(
                    "cold/cache mismatch; first divergent rows per failure class saved"
                )
    except BaseException as exc:
        atomic_json(
            output / "failure.json",
            {
                "error_type": type(exc).__name__,
                "completed_windows": len(report["windows"]),
                "complete": False,
            },
        )
        raise
    report["complete"] = True
    report["report_hash"] = digest(report)
    atomic_json(output / "timing-evidence.json", report)
    equivalence = all(
        item["passed"]
        for row in report["equivalence"]
        for item in row["detectors"].values()
    )
    try:
        summary = verify_timing_evidence(
            report,
            manager.partition,
            manager.artifact_hashes,
            manager.hardware_profile,
            manager.concurrency_profile,
            require_production=adapter.production,
        )
        timing_passed = True
    except ValueError:
        summary, timing_passed = {}, False
    result = {
        "complete": True,
        "timing_passed": timing_passed,
        "equivalence_passed": equivalence,
        "production_data": adapter.production,
        "admitted": False,
        "execution_checks_passed": bool(
            adapter.production and timing_passed and equivalence
        ),
        "timing_report_hash": report["report_hash"],
        "summary": summary,
    }
    atomic_json(output / "metrics.json", result)
    return result
