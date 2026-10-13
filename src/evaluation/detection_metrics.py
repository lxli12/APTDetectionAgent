"""检测器效果、误报、排名与覆盖明细。"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time

import yaml

from config import CANDIDATE_METADATA, CORE
from evaluation.ground_truth import load_ground_truth
from evaluation.system_metrics import evaluation_scope, node_metrics
from preprocessing.datasets import date_bounds, public_dataset, source_TRAIN as TRAIN
from runtime_metrics import WINDOW_NS, verify_timing_evidence
from storage import (
    atomic_json,
    canonical,
    compact_score_rows,
    digest,
    file_hash,
    iter_visible_rows,
    score_release_end,
)

# 分别聚合分区指标与随机种子统计，避免混合预测集合。


# 计算数值序列的均值与总体标准差。


# 合并同一种子下各分区的评估计数与指标。


# 对固定实验网格中各随机种子的指标计算统计摘要。


# 生成候选检测器在训练分区上的私有准入证据。


def _row_digest_factory():
    """复用相邻行共享输入列表的 JSON 编码，保持原完整行 SHA-256 和排序不变。

    仅缓存最近一个列表，并保留其引用以避免对象 id 复用；不累积整个评分流。
    调用期间评分行只读。仍将列表的原始字节纳入每行哈希，不替换为列表哈希。
    """
    previous = None
    encoded = None

    def row_digest(row):
        nonlocal previous, encoded
        value = hashlib.sha256()
        value.update(b"{")
        for index, key in enumerate(sorted(row)):
            if index:
                value.update(b",")
            value.update(canonical(key).encode())
            value.update(b":")
            if key == "required_edge_ids":
                if row[key] is not previous:
                    previous = row[key]
                    encoded = canonical(previous).encode()
                value.update(encoded)
            else:
                value.update(canonical(row[key]).encode())
        value.update(b"}")
        return "sha256:" + value.hexdigest()

    return row_digest


# 按窗口和校准排名累计异常卡覆盖及调查成本。
def summarize_ranked_scores(artifacts, universe, attacks, *, include_curve=False):
    """Chronological windows, descending calibrated rank within each window.

    One score row is one potential AnomalyCard, as in FrozenDetectorRegistry.
    A card is indivisible: its UUID cost is measured after opening the whole card,
    never by ordering its nodes using labels. Repeated nodes count once. Points
    with the same UUID cost are retained because an additional card can still
    consume work. No-hit position is null, not an invented budget+1 penalty.
    """
    by_window = defaultdict(list)
    universe = set(universe)
    truth, scope = evaluation_scope(universe, attacks)
    for artifact in artifacts:
        if artifact["score_hash"] != digest(
            artifact.get("rows", artifact.get("shards"))
        ):
            raise ValueError("qualification score checksum mismatch")
        if not artifact.get("weights_hash") or not artifact.get("calibration_hash"):
            raise ValueError("qualification requires trained and calibrated artifacts")
        if not isfinite(artifact["threshold"]):
            raise ValueError("invalid calibrated threshold")
        for row in iter_visible_rows(artifact, 2**63 - 1):
            nodes = set(row["node_uuids"])
            event = row.get("score_event_time", row["event_ns"])
            event_max = row.get("event_time_max", event)
            if (
                not nodes
                or not nodes <= universe
                or not row["required_edge_ids"]
                or row["available_ns"] < event_max
                or event_max < event
                or not isfinite(row["score"])
                or not isfinite(row["percentile"])
                or not 0 <= row["percentile"] <= 1
            ):
                raise ValueError(
                    "candidate lacks source UUID/time/input lineage or finite scores"
                )
            if row["score"] <= artifact["threshold"]:
                continue
            release_end = score_release_end(row)
            by_window[release_end].append((artifact["template_id"], row))

    predicted, evidence_edges, hits = set(), set(), set()
    curve = [
        {
            "cards": 0,
            "unique_uuids": 0,
            "unique_edges": 0,
            "detected_campaigns": 0,
            "false_positive_nodes": 0,
        }
    ]
    first_hits = {}
    card_count = 0
    row_digest = _row_digest_factory()
    # 按窗口顺序累计完整异常卡带来的覆盖与节点成本。
    for window, rows in sorted(by_window.items()):
        # Fixed content tie-break is independent of GT and consumes no seed.
        for template, row in sorted(
            rows,
            key=lambda value: (-value[1]["percentile"], value[0], row_digest(value[1])),
        ):
            card_count += 1
            predicted.update(row["node_uuids"])
            evidence_edges.update(row.get("edge_ids", []))
            new_hits = {
                key for key, nodes in attacks.items() if nodes & predicted
            } - hits
            point = {
                "cards": card_count,
                "unique_uuids": len(predicted),
                "unique_edges": len(evidence_edges),
                "detected_campaigns": len(hits | new_hits),
                "false_positive_nodes": len(predicted - truth),
                "window_end_ns": window,
            }
            for key in sorted(new_hits):
                first_hits[key] = {
                    "cards": point["cards"],
                    "unique_uuids": point["unique_uuids"],
                    "window_end_ns": window,
                }
            hits.update(new_hits)
            if include_curve:
                curve.append(point)
    return {
        "node_metrics": node_metrics(universe, truth, predicted),
        "evaluation_scope": scope,
        "campaign_hits": sorted(hits),
        "first_hit": {key: first_hits.get(key) for key in sorted(attacks)},
        "false_positive_nodes": sorted(predicted - truth),
        "candidate_count": card_count,
        **({"curve": curve} if include_curve else {}),
        "ranking": "chronological_window_then_percentile_then_template_and_content_hash",
        "selection": "strict_score_above_benign_calibrated_threshold_no_truncation",
    }


# 成对比较候选结果并输出描述性差异。
def compare_results(candidate, core, seeds):
    """Paired descriptive evidence; A/B admission is deliberately not inferred."""
    evidence = []
    for partition in sorted(TRAIN):
        for seed in map(str, seeds):
            run, baseline = candidate[partition][seed], core[partition][seed]
            errors, base_errors = set(run["false_positive_nodes"]), set(
                baseline["false_positive_nodes"]
            )
            union = errors | base_errors
            evidence.append(
                {
                    "partition": partition,
                    "seed": seed,
                    "additional_campaigns": sorted(
                        set(run["campaign_hits"]) - set(baseline["campaign_hits"])
                    ),
                    "missing_core_campaigns": sorted(
                        set(baseline["campaign_hits"]) - set(run["campaign_hits"])
                    ),
                    "error_jaccard": (
                        len(errors & base_errors) / len(union) if union else None
                    ),
                    "candidate_cards": run["candidate_count"],
                    "core_cards": baseline["candidate_count"],
                }
            )
    return {
        "status": "evidence_only_awaiting_admission_decision",
        "paired_results": evidence,
    }


# 执行候选评分覆盖与成本评估并汇总证据。
def run_qualification(config):
    if "budget" in config or set(config["protocol"]) != {"seeds"}:
        raise ValueError(
            "qualification reports use no fixed budget or automatic admission thresholds"
        )
    seeds = config["protocol"]["seeds"]
    if seeds != [12, 42, 3407, 2026, 2027]:
        raise ValueError("qualification requires the five user-confirmed seeds")
    if set(config["partitions"]) != set(TRAIN):
        raise ValueError(
            "qualification report requires all eight Agent-Train partitions"
        )
    manifest = json.loads(Path(config["expected_manifest"]).read_text())
    core, candidates, identities = {}, defaultdict(dict), []
    # 遍历分区与种子读取冻结评分并生成私有资格报告。
    for partition, item in config["partitions"].items():
        if set(item["seeds"]) != set(map(str, seeds)):
            raise ValueError("paired fixed seeds missing")
        resource = item["universe"]
        if file_hash(resource["path"]) != resource["hash"]:
            raise ValueError("source universe changed")
        universe = json.loads(Path(resource["path"]).read_text())
        attacks, _ = load_ground_truth(config["upstream"], partition, manifest)
        core[partition] = {}
        for seed, paths in item["seeds"].items():
            artifacts = {}
            for template, resource in paths.items():
                if template not in {*CORE, *CANDIDATE_METADATA}:
                    raise ValueError("unknown candidate/core template")
                if file_hash(resource["path"]) != resource["hash"]:
                    raise ValueError("qualification artifact changed")
                artifact = json.loads(Path(resource["path"]).read_text())
                if (
                    artifact["partition"],
                    artifact["template_id"],
                    str(artifact["seed"]),
                ) != (partition, template, seed):
                    raise ValueError("qualification artifact identity mismatch")
                artifacts[template] = artifact
                identities.append(
                    {
                        "partition": partition,
                        "seed": seed,
                        "template": template,
                        "hash": resource["hash"],
                    }
                )
            if not CORE.keys() <= artifacts.keys():
                raise ValueError(
                    "both core scorers are required for paired qualification"
                )
            core[partition][seed] = summarize_ranked_scores(
                [artifacts[key] for key in sorted(CORE)], universe, attacks
            )
            for template in CANDIDATE_METADATA:
                if template in artifacts:
                    candidates[template].setdefault(partition, {})[seed] = (
                        summarize_ranked_scores(
                            [artifacts[template]], universe, attacks
                        )
                    )
    reports = {}
    for template in CANDIDATE_METADATA:
        results = candidates.get(template, {})
        if set(results) != set(TRAIN) or any(
            set(values) != set(map(str, seeds)) for values in results.values()
        ):
            reports[template] = {
                "status": "incomplete",
                "reason": "missing paired real scorer artifacts",
            }
        else:
            reports[template] = compare_results(results, core, seeds)
    return {
        "protocol_hash": digest(config["protocol"]),
        "seeds": seeds,
        "split_role": "agent_train",
        "status": "evidence_only_awaiting_admission_decision",
        "reports": reports,
        "artifacts": identities,
        "paired_core_results": core,
        "paired_candidate_results": dict(candidates),
        "timing": "Use measured cold-execution reports; ranking evaluation does not measure inference latency.",
    }


# 解析资格评估参数并保存私有报告。
def qualification_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--private-report", type=Path, required=True)
    args = parser.parse_args(argv)
    atomic_json(
        args.private_report, run_qualification(json.loads(args.config.read_text()))
    )
    args.private_report.chmod(0o600)


# 测量完整公开事件窗口的冷推理耗时并核对缓存评分一致性。


# 采集用于计时证据绑定的硬件信息。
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
            result[package] = version(package)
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


# 按身份字段、浮点容差和阈值决策比较两组评分。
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

    # 生成评分行的确定性身份键。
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
        math.isfinite(row[k])
        for rows in (left, right)
        for row in rows
        for k in ("score", "percentile")
    )
    if not finite:
        return result
    result["max_absolute_error"] = {
        k: max((abs(a[k] - b[k]) for a, b in zip(left, right)), default=0.0)
        for k in ("score", "percentile")
    }
    fields = ("score", "percentile")
    if calibration is not None:
        if (
            not calibration
            or any(not math.isfinite(v) for v in calibration)
            or any(a > b for a, b in zip(calibration, calibration[1:]))
        ):
            raise ValueError("finite sorted nonempty calibration required")
        fields = ("score",)
        result["percentiles_valid"] = all(
            row["percentile"]
            == bisect_right(calibration, row["score"]) / len(calibration)
            for rows in (left, right)
            for row in rows
        )
    result["percentile_changed_rows"] = sum(
        a["percentile"] != b["percentile"] for a, b in zip(left, right)
    )
    result["numeric_equal"] = all(
        abs(a[k] - b[k]) <= atol + rtol * abs(b[k])
        for a, b in zip(left, right)
        for k in fields
    )
    if threshold is not None:
        if not math.isfinite(threshold):
            raise ValueError("nonfinite alarm threshold")
        result["alarm_decisions_equal"] = all(
            (a["score"] > threshold) == (b["score"] > threshold)
            for a, b in zip(left, right)
        )
    result["passed"] = (
        result["numeric_equal"]
        and result["alarm_decisions_equal"] is not False
        and result["percentiles_valid"] is not False
    )
    return result


# 判断两组评分是否满足等价性要求。
def rows_equivalent(actual, expected, atol, rtol):
    return comparison_summary(actual, expected, atol, rtol)["passed"]


# 遍历公开窗口收集冷推理耗时与缓存对照证据。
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
    from storage import iter_visible_rows, score_release_end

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
        "schema_version": 1,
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
            "alarm_decisions": "strict score > threshold must agree",
            "percentiles": "exact ECDF reconstruction using shared frozen calibration when available; otherwise numeric comparison",
            "percentile_reference": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ecdf.html",
        },
        "equivalence": [],
        "row_hash_encoding": "shared_input_references_v1",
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
                if isinstance(calibration, dict):
                    calibration = calibration.get("sorted_benign_scores")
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
                        "row_encoding": "shared_input_references_v1",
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


# 获取私有准备阶段需要测量的检测器描述。
def measurement_templates(cfg, partition):
    """Private Train preparation does not imply an admitted public Registry."""
    from storage import file_hash
    from config import load_config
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
        if not selected or any(cfg["seed"] not in s.seeds for s in selected):
            raise ValueError("measurement seed is outside preparation matrix")
        return {s.template_id: s.public_metadata() for s in selected}
    return load_public_registry(cfg["detector_registry"], cfg["detector_registry_hash"])


# 解析测量参数并保存真实窗口执行证据。
def measure_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    if args.hardware:
        print(json.dumps(hardware_inventory(), indent=2))
        return
    if not args.config:
        parser.error("--config required")
    from preprocessing.datasets import DatasetAdapter
    from detectors.service import FrozenDetectorRegistry
    from detectors.service import load_backends
    from storage import load_deployment

    cfg = (
        json.loads(args.config.read_text())
        if args.config.suffix.lower() == ".json"
        else yaml.safe_load(args.config.read_text())
    )
    partition = cfg["partition"]
    if partition not in TRAIN:
        from env.tool_server import verify_public_receipt

        verify_public_receipt(cfg["public_freeze_receipt"], cfg["frozen_config_hash"])
    if cfg["hardware_profile"] != hardware_inventory():
        raise ValueError("hardware/runtime differs from frozen measurement profile")
    root, output = Path(cfg["data_root"]).resolve(), Path(cfg["output"]).resolve()
    if root not in output.parents:
        raise ValueError("timing output must be on data_root")
    templates = measurement_templates(cfg, partition)
    artifacts = {
        key: load_deployment(path)[0] for key, path in cfg["deployments"].items()
    }
    selected = {
        key
        for key, meta in templates.items()
        if partition in meta.get("supported_partitions", [partition])
    }
    if set(artifacts) != selected or any(
        a.get("production_data") is not True
        or ("preparation_config" in cfg and a["seed"] != cfg["seed"])
        for a in artifacts.values()
    ):
        raise ValueError(
            "time every admitted real detector, without dropping slow ones"
        )
    dates = sorted(public_dataset(partition)["test_dates"])
    bounds = [date_bounds(d) for d in dates]
    windows = [
        [s, s + WINDOW_NS]
        for start, end in bounds
        for s in range(start, end, WINDOW_NS)
    ]
    db = cfg["database"]
    adapter = DatasetAdapter(
        os.environ[db["dsn_env"]],
        partition,
        bounds,
        db["relations"],
        db["snapshot_id"],
        db["dump_hash"],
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


if __name__ == "__main__":

    if sys.argv[1:2] == ["qualify"]:
        qualification_main(sys.argv[2:])
    elif sys.argv[1:2] == ["measure"]:
        measure_main(sys.argv[2:])
    else:
        raise SystemExit("usage: detection_metrics {qualify,measure} [arguments]")
