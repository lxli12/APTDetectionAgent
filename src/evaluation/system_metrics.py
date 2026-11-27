"""运行用量、资源、耗时和实时性测量。"""

# 模块关系：独立评价链路：读取已保存运行及必要标签 → 对齐评价范围 → 计算指标并写出报告；本模块的标签与结果不得回流调查上下文。

from __future__ import annotations

from bisect import bisect_right
from importlib.metadata import PackageNotFoundError, version as package_version
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import argparse
import json
import math
import os
import platform
import time


from config import load_config
from detectors.inference import score_is_anomalous
from detectors.artifacts import (
    compact_score_rows,
    iter_visible_rows,
    load_deployment,
    score_release_end,
)
from env.tools.server import verify_public_receipt
from evaluation.detection_metrics import ratio
from preprocessing.datasets import DatasetAdapter, SourceCalendar, source_TRAIN as TRAIN
from runtime_metrics import WINDOW_NS, verify_timing_evidence
from storage import atomic_json, digest, file_hash, load_yaml, project_paths, resolve_root_paths


# 用途：对有效数值样本汇总分布统计，不把缺失值伪造成零。
# 输入：values：待转换、校验或计算的输入值。
# 返回：字典（min, median, p90, max）。
def distribution(values):
    values = sorted(values)
    if not values:
        return {"min": None, "median": None, "p90": None, "max": None}
    return {
        "min": values[0],
        "median": median(values),
        "p90": values[ceil(0.9 * len(values)) - 1],
        "max": values[-1],
    }


# 用途：从资源测量记录汇总实际用量与峰值。
# 输入：usage：模型或工具实际返回的用量统计。
# 返回：(cost, efficiency)。
def summarize_usage(usage):
    """Consume runner counters and raw latency samples, without inventing data.

    Durations are seconds, sizes bytes. input_tokens is TOTAL input, including
    cached_input_tokens; cache hits must not be added twice. active_seconds
    includes all frozen detector phases and LLM/tool/DB/harness/retries for
    cold_integrated; warm_cached omits precomputation and is an extension only.
    Offline fit/calibration and replay waits are excluded in either profile.
    """
    count_keys = (
        "policy_decisions",
        "tool_calls_attempted",
        "tool_calls_successful",
        "tool_calls_failed_or_invalid",
        "analytical_tool_calls",
        "detector_tool_calls",
        "provenance_tool_calls",
        "memory_retrieval_calls",
        "memory_write_operations",
        "control_actions",
        "unique_nodes_retrieved",
        "unique_edges_retrieved",
        "tool_output_bytes",
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
    )
    cost = {key: usage.get(key) for key in count_keys}
    for key, value in cost.items():
        if value is not None and (not isinstance(value, int) or value < 0):
            raise ValueError(f"{key} must be a nonnegative integer or unavailable")

    analytical = [
        cost[k]
        for k in (
            "detector_tool_calls",
            "provenance_tool_calls",
        )
    ]
    if all(value is not None for value in analytical):
        expected = sum(analytical)
        if (
            cost["analytical_tool_calls"] is not None
            and cost["analytical_tool_calls"] != expected
        ):
            raise ValueError("analytical calls must equal detector + provenance")
        cost["analytical_tool_calls"] = expected

    # 用途：仅在测量值可用时计算效率比例。
    # 输入：numerator：比率的分子与分母。
    #       denominator：比率的分子与分母。
    # 返回：ratio(a, b) if a is not None and b is not None else None。
    def measured_ratio(numerator, denominator):
        a, b = usage.get(numerator), usage.get(denominator)
        return ratio(a, b) if a is not None and b is not None else None

    cost["tool_error_rate"] = measured_ratio(
        "tool_calls_failed_or_invalid", "tool_calls_attempted"
    )
    cost["empty_result_rate"] = measured_ratio(
        "successful_empty_query_calls", "successful_query_calls"
    )
    cost["node_retrieval_ratio"] = measured_ratio(
        "unique_nodes_retrieved", "released_unique_nodes"
    )
    cost["edge_retrieval_ratio"] = measured_ratio(
        "unique_edges_retrieved", "released_unique_edges"
    )
    if (
        cost["input_tokens"] is not None
        and cost["cached_input_tokens"] is not None
        and cost["cached_input_tokens"] > cost["input_tokens"]
    ):
        raise ValueError("cached tokens are a subset of total input tokens")
    cost["api_cost_usd"] = usage.get("api_cost_usd")
    cost["gpu_seconds"] = usage.get("gpu_seconds")
    cost["budget_exhaustion"] = {
        key: usage.get("budget_exhaustion", {}).get(key)
        for key in ("decision", "tool", "token", "evidence")
    }
    profile = usage.get("execution_profile")
    if profile is not None and profile not in {"cold_integrated", "warm_cached"}:
        raise ValueError("unknown streaming execution profile")
    if profile is not None:
        if usage.get("warm_cached") is not (profile == "warm_cached"):
            raise ValueError("execution profile and warm_cached flag disagree")
        if not usage.get("hardware_profile") or not usage.get("concurrency_profile"):
            raise ValueError(
                "streaming efficiency requires frozen hardware/concurrency"
            )
    efficiency = {
        "execution_profile": profile,
        "warm_cached": usage.get("warm_cached"),
        "hardware_profile": usage.get("hardware_profile"),
        "concurrency_profile": usage.get("concurrency_profile"),
        "agent_window_seconds": 900,
        "efficiency_table": (
            "agent_train_diagnostic"
            if usage.get("training_diagnostic")
            else (
                "main"
                if profile == "cold_integrated"
                else "extension" if profile == "warm_cached" else None
            )
        ),
        "detector_window_timings": usage.get("detector_window_timings"),
    }

    for prefix, key in [
        ("window_latency", "window_latency_seconds"),
        ("decision_latency", "decision_latency_seconds"),
    ]:
        samples = usage.get(key, [])
        if any(
            not isinstance(value, (int, float)) or not isfinite(value) or value < 0
            for value in samples
        ):
            raise ValueError("latency must be finite and nonnegative")
        efficiency.update(
            {
                f"{prefix}_{name}_seconds": value
                for name, value in distribution(samples).items()
            }
        )
    efficiency["effective_edges_per_second"] = measured_ratio(
        "released_unique_edges", "active_seconds"
    )
    efficiency["real_time_factor"] = measured_ratio(
        "active_seconds", "replayed_span_seconds"
    )
    for key in (
        "end_to_end_wall_seconds",
        "cpu_utilization_mean",
        "cpu_utilization_p90",
        "peak_cpu_rss_bytes",
        "peak_gpu_allocated_bytes",
        "peak_gpu_reserved_bytes",
    ):
        efficiency[key] = usage.get(key)
    # 锁步事件时钟 TTD 与实际计算耗时分开；已有数据库读取不是日志导入建图。
    efficiency["measurement_scope"] = usage.get("measurement_scope")
    efficiency["raw_log_to_graph_seconds"] = None
    efficiency["raw_log_to_graph_status"] = "preexisting_database_not_measured"
    efficiency["replay_mode"] = "lockstep_event_time"
    efficiency["asynchronous_end_to_end_delay_seconds"] = None
    phases = {}

    # 用途：把实际测量样本加入聚合记录。
    # 输入：name：当前对象、资源或字段的名称。
    #       samples：待处理训练样本或统计测量值集合。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def add_samples(name, samples):
        if any(
            not isinstance(v, (int, float)) or not isfinite(v) or v < 0 for v in samples
        ):
            raise ValueError("phase durations must be finite and nonnegative")
        phases[name] = {
            "count": len(samples),
            "total_seconds": sum(samples) if samples else None,
            **distribution(samples),
        }

    for name in ("context_seconds", "policy_seconds"):
        add_samples(name.removesuffix("_seconds"), usage.get(name, []))
    windows = usage.get("detector_window_timings") or []
    for field in ("source_read_ms", "all_detectors_ms"):
        add_samples(
            field.removesuffix("_ms"), [w[field] / 1000 for w in windows if field in w]
        )
    detector_ids = sorted({d["detector_id"] for w in windows for d in w["detectors"]})
    for detector in detector_ids:
        for field in (
            "feature_update_ms",
            "inference_ms",
            "state_update_ms",
            "materialization_ms",
            "total_ms",
        ):
            add_samples(
                detector + "." + field.removesuffix("_ms"),
                [
                    d[field] / 1000
                    for w in windows
                    for d in w["detectors"]
                    if d["detector_id"] == detector and field in d
                ],
            )
    for tool in sorted({t["tool"] for t in usage.get("tool_timings", [])}):
        add_samples(
            "tool." + tool,
            [t["seconds"] for t in usage["tool_timings"] if t["tool"] == tool],
        )
    measurements = [d for w in windows for d in w["detectors"]]
    efficiency["detector_peak_gpu_allocated_bytes"] = max(
        (
            d["peak_gpu_allocated_bytes"]
            for d in measurements
            if d.get("peak_gpu_allocated_bytes") is not None
        ),
        default=None,
    )
    efficiency["detector_peak_gpu_reserved_bytes"] = max(
        (
            d["peak_gpu_reserved_bytes"]
            for d in measurements
            if d.get("peak_gpu_reserved_bytes") is not None
        ),
        default=None,
    )
    efficiency["detector_peak_cpu_rss_bytes"] = max(
        (
            d["peak_cpu_rss_bytes"]
            for d in measurements
            if d.get("peak_cpu_rss_bytes") is not None
        ),
        default=None,
    )
    efficiency["phase_seconds"] = phases
    efficiency["phase_accounting"] = (
        "nested timings; do not sum phases as end-to-end wall time"
    )
    return cost, efficiency


# 用途：采集本机可用硬件标识，供耗时测量身份核对。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：result。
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
        import torch

        result["cuda_runtime"] = torch.version.cuda
        result["gpus"] = [
            {
                "name": torch.cuda.get_device_name(i),
                "memory_bytes": torch.cuda.get_device_properties(i).total_memory,
            }
            for i in range(torch.cuda.device_count())
        ]
    return result


# 用途：生成待测量的检测器与执行配置集合。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       partition：数据分区标识；不能与其他分区的资源混用。
# 返回：按推导式整理的映射；或 load_public_registry(cfg['detector_registry'],
# cfg['detector_registry_hash'])。
def measurement_templates(cfg, partition):
    """Private Train preparation does not imply an admitted public Registry."""
    from detectors.service import load_public_registry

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


# 用途：解析测量命令并执行所选配置的资源／耗时采集。
# 输入：argv：CLI 参数序列；None 时由 argparse 读取进程参数；默认 None。
# 返回：None。
def measure_main(argv=None):
    # 只有冷推理测量需要 core 模型依赖。
    from detectors.service import FrozenDetectorRegistry, load_backends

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
    if partition not in TRAIN:

        verify_public_receipt(cfg["public_freeze_receipt"], cfg["frozen_config_hash"])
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
        a.get("production_data") is not True
        for a in artifacts.values()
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


# 用途：将相同测量口径的运行结果对齐比较。
# 输入：actual：实际计算值与用于核验的参考值。
#       expected：实际计算值与用于核验的参考值。
#       atol：数值核验的绝对和相对误差容限；默认 1e-08。
#       rtol：数值核验的绝对和相对误差容限；默认 1e-05。
#       threshold：方法规定的异常阈值或分组阈值集合；默认 None。
#       calibration：由验证划分产生的分数分布和阈值；默认 None。
# 返回：result。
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

    # 用途：生成评分行的确定性身份键。
    # 输入：row：当前处理的一条记录或序列元素。
    # 返回：digest({k: v for (k, v) in row.items() if k not in {'score',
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


# 用途：收集当前测量阶段的结果并保留原始样本。
# 输入：manager：检测器管理器或运行协调对象。
#       adapter：受数据时间边界约束的源事件适配器。
#       windows：按时间排列的窗口输入序列。
#       output：本阶段的输出位置。
#       atol：数值核验的绝对和相对误差容限；默认 1e-08。
#       rtol：数值核验的绝对和相对误差容限；默认 1e-05。
#       page_size：底层分页容量或页起点；不是模型自由填写的控制字段；默认 10000。
#       stop_on_mismatch：出现数值不一致时是否立即停止；默认 False。
# 返回：result。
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
