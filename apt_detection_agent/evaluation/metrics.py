"""计算节点检测、案件与告警、时效及证据指标，组织 detector 评估。"""

from __future__ import annotations
from collections import defaultdict
from math import isfinite
from apt_detection_agent.utils.configuration import WINDOW_NS
from statistics import mean, median
from math import ceil
from bisect import bisect_right
import numpy as np
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, matthews_corrcoef
from pathlib import Path
from threading import Lock
import argparse
import csv
import hashlib
import json
import sys
import time
from apt_detection_agent.utils.artifacts import refresh_result_index, update_run
from apt_detection_agent.detectors.configuration import CANDIDATE_METADATA, CORE
from apt_detection_agent.detectors.inference import score_is_anomalous
from apt_detection_agent.detectors.artifacts import iter_visible_rows, load_deployment, read_score_stream, score_release_end
from apt_detection_agent.evaluation.labels import load_ground_truth
from apt_detection_agent.preprocessing.dataset import source_TRAIN as TRAIN
from apt_detection_agent.utils.runtime import log_tqdm
from apt_detection_agent.utils.storage import atomic_json, canonical, digest, file_hash
from apt_detection_agent.utils.configuration import project_paths, resolve_root_paths
import os



def maximum_weight_matching(weights):
    """用 SciPy 求矩形权重矩阵的最大权匹配；空输入返回空匹配。"""
    if not weights or not weights[0]:
        return []
    matrix = np.asarray(weights, dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("assignment weights must be a finite matrix")
    rows, columns = linear_sum_assignment(matrix, maximize=True)
    return list(zip(rows.tolist(), columns.tolist()))


def graph_matching(predictions, attacks):
    """Maximum cardinality first, intersection size only as a secondary score."""
    intersections = [[len(p & g) for g in attacks] for p in predictions]
    # One additional positive match must dominate every possible overlap sum.
    dominance = 1 + sum(max(row, default=0) for row in intersections)
    weights = [
        [dominance + overlap if overlap else 0 for overlap in row]
        for row in intersections
    ]
    return [(i, j) for i, j in maximum_weight_matching(weights) if intersections[i][j]]

def _record(value):
    return (
        value.model_dump(mode="json") if hasattr(value, "model_dump") else dict(value)
    )

def _alerts(values):
    alerts = [_record(value) for value in values]
    ids = [a["alert_id"] for a in alerts]
    if len(ids) != len(set(ids)):
        raise ValueError("final alert IDs must be unique")
    return sorted(
        (a for a in alerts if a["status"] == "active"), key=lambda a: a["alert_id"]
    )

def _history_by_lineage(history):
    grouped = defaultdict(list)
    for value in history:
        record = _record(value)
        if record.get("valid") is False:
            raise ValueError("illegal alert history cannot be scored")
        grouped[record["alert_id"]].append(record)
    # 逐条告警继承链检查版本与生命周期顺序。
    for versions in grouped.values():
        versions.sort(key=lambda a: a["version"])
        if [v["version"] for v in versions] != list(range(1, len(versions) + 1)):
            raise ValueError("alert history must contain every version exactly once")
        previous = None
        retracted = False
        for version in versions:
            timestamp = version["updated_at"]
            if not isinstance(timestamp, int) or not isinstance(
                version["emitted_at"], int
            ):
                raise ValueError("alert times must be integer nanoseconds")
            if (
                version["emitted_at"] > timestamp
                or previous is not None
                and timestamp < previous
            ):
                raise ValueError("alert history times are inconsistent")
            if version["status"] not in {"active", "retracted"}:
                raise ValueError("unsupported alert status")
            if retracted:
                raise ValueError(
                    "re-emission after retraction requires a new alert lineage"
                )
            if version["emitted_at"] != versions[0]["emitted_at"]:
                raise ValueError("emitted_at must be stable within a lineage")
            retracted = version["status"] == "retracted"
            previous = timestamp
    return grouped

def time_to_detection(attacks, active_alerts, history, attack_starts):
    """Earliest start of a continuously valid final hit, not stale past hits."""
    grouped = _history_by_lineage(history)
    rows = []
    active_ids = {a["alert_id"] for a in active_alerts}
    expected_active = {
        key for key, values in grouped.items() if values[-1]["status"] == "active"
    }
    if active_ids != expected_active:
        raise ValueError("final active alerts differ from the complete alert history")
    for alert in active_alerts:
        final = grouped[alert["alert_id"]][-1]
        if (
            set(final["predicted_malicious_nodes"])
            != set(alert["predicted_malicious_nodes"])
            or final["version"] != alert["version"]
        ):
            raise ValueError("final alert does not match its latest history version")
    # 分别计算每个真实攻击的持续命中起点与延迟。
    for attack_id, nodes in sorted(attacks.items()):
        if attack_id not in attack_starts or not isinstance(
            attack_starts[attack_id], int
        ):
            raise ValueError(
                "every attack requires its official start in integer nanoseconds"
            )
        candidates = []
        for alert in active_alerts:
            if not set(alert["predicted_malicious_nodes"]) & nodes:
                continue
            versions = grouped[alert["alert_id"]]
            # A node-set update which removes the hit invalidates the earlier
            # detection, even if the same lineage acquires a hit again later.
            suffix = len(versions) - 1
            while suffix > 0 and (
                versions[suffix - 1]["status"] == "active"
                and set(versions[suffix - 1]["predicted_malicious_nodes"]) & nodes
            ):
                suffix -= 1
            first = versions[suffix]
            candidates.append(
                (first["updated_at"], alert["alert_id"], first["version"])
            )
        if candidates:
            timestamp, lineage, version = min(candidates)
            rows.append(
                {
                    "attack_id": attack_id,
                    "detected": True,
                    "alert_id": lineage,
                    "alert_version": version,
                    "first_valid_emitted_at_ns": timestamp,
                    "official_attack_start_ns": attack_starts[attack_id],
                    "ttd_seconds": (timestamp - attack_starts[attack_id]) / 1e9,
                }
            )
        else:
            rows.append(
                {
                    "attack_id": attack_id,
                    "detected": False,
                    "alert_id": None,
                    "alert_version": None,
                    "first_valid_emitted_at_ns": None,
                    "official_attack_start_ns": attack_starts[attack_id],
                    "ttd_seconds": None,
                }
            )
    timings = distribution([row["ttd_seconds"] for row in rows if row["detected"]])
    summary = {"ttd_" + name + "_seconds": value for name, value in timings.items()}
    summary["detected_attacks_with_ttd"] = sum(row["detected"] for row in rows)
    summary["missed_attacks"] = len(rows) - summary["detected_attacks_with_ttd"]
    return summary, rows

def _evidence_size(alert):
    nodes = set(alert.get("predicted_malicious_nodes", ())) | set(
        alert.get("anchor_nodes", ())
    )
    edges = set()
    for value in alert.get("evidence_edges", ()):
        edge = _record(value)
        edges.add(edge["edge_id"])
        nodes.update((edge["src_uuid"], edge["dst_uuid"]))
    return nodes, edges

def evaluate_run(
    universe, attacks, final_alerts, alert_history, attack_starts, usage=None
):
    """Score one partition and one seed. Inputs never reach Agent observations.

    attacks maps stable campaign IDs to node sets; attack_starts maps the same
    IDs to pinned official nanosecond starts. A complete alert history is
    required for TTD; detector-only predictions use evaluate_node_submission.
    """
    attacks = {key: set(nodes) for key, nodes in attacks.items()}
    if any(not nodes for nodes in attacks.values()):
        raise ValueError("empty ground-truth attack")

    for value in alert_history:
        record = _record(value)
        if any(record[key] % WINDOW_NS for key in ("emitted_at", "updated_at")):
            raise ValueError(
                "alert timestamps must use released UTC quarter-hour boundaries"
            )
    active = _alerts(final_alerts)
    universe = set(universe)
    truth, scope = evaluation_scope(universe, attacks)
    predictions = [set(a["predicted_malicious_nodes"]) for a in active]
    prediction = set().union(*predictions) if predictions else set()
    node = node_metrics(universe, truth, prediction)
    attack_rows = [
        {
            "attack_id": key,
            "detected": bool(prediction & nodes),
            "node_coverage": len(prediction & nodes) / len(nodes),
        }
        for key, nodes in sorted(attacks.items())
    ]
    detected = sum(row["detected"] for row in attack_rows)
    attack = {
        "detected": detected,
        "total": len(attacks),
        "recall": ratio(detected, len(attacks)),
        "macro_node_coverage": ratio(
            sum(row["node_coverage"] for row in attack_rows), len(attacks)
        ),
    }
    attack_ids = sorted(attacks)
    matches = graph_matching(predictions, [attacks[key] for key in attack_ids])
    tp, fp, fn = len(matches), len(active) - len(matches), len(attacks) - len(matches)
    burdens = [_evidence_size(a) for a in active]
    node_burden = distribution([len(n) for n, _ in burdens])
    edge_burden = distribution([len(e) for _, e in burdens])
    graph = {
        "agtp": tp,
        "agfp": fp,
        "agfn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "active_alerts": len(active),
        "false_active_alerts": fp,
        "evidence_nodes_per_alert_median": node_burden["median"],
        "evidence_nodes_per_alert_p90": node_burden["p90"],
        "evidence_edges_per_alert_median": edge_burden["median"],
        "evidence_edges_per_alert_p90": edge_burden["p90"],
        "total_unique_evidence_nodes": (
            len(set().union(*(n for n, _ in burdens))) if burdens else 0
        ),
        "total_unique_evidence_edges": (
            len(set().union(*(e for _, e in burdens))) if burdens else 0
        ),
    }
    streaming, ttd_rows = time_to_detection(
        attacks, active, alert_history, attack_starts
    )
    history = [_record(a) for a in alert_history]
    diagnostics = {
        "alert_updates": sum(
            a["status"] == "active" and a["version"] > 1 for a in history
        ),
        "alert_retractions": sum(a["status"] == "retracted" for a in history),
    }
    result = {
        "evaluation_scope": scope,
        "node": node,
        "attack": attack,
        "alert_graph": graph,
        "streaming": streaming,
        "per_attack": attack_rows,
        "per_attack_ttd": ttd_rows,
        "alert_graph_matching": [
            {"alert_id": active[i]["alert_id"], "attack_id": attack_ids[j]}
            for i, j in matches
        ],
        "diagnostics": diagnostics,
    }

    cost, efficiency = summarize_usage(usage or {})
    result["agent_cost"] = cost
    result["streaming"].update(efficiency)
    result["streaming"]["ttd_clock"] = "event_time_window_end_exclusive"
    result["streaming"]["ttd_release_interval_seconds"] = 900
    result["metric_availability"] = {
        "status": "not_defined_by_node_ground_truth",
        "complete_chain_delay_seconds": None,
        "edge_attack_classification": "not_scored_without_edge_labels",
    }
    return result

def evaluate_node_submission(universe, attacks, predicted_nodes):
    """Baseline adapter without invented alert groups, continuous scores or TTD."""
    attacks = {key: set(value) for key, value in attacks.items()}
    if any(not value for value in attacks.values()):
        raise ValueError("empty ground-truth attack")
    predicted = set(predicted_nodes)
    universe = set(universe)
    truth, scope = evaluation_scope(universe, attacks)
    node = node_metrics(universe, truth, predicted)
    rows = [
        {
            "attack_id": key,
            "detected": bool(value & predicted),
            "node_coverage": len(value & predicted) / len(value),
        }
        for key, value in sorted(attacks.items())
    ]
    detected = sum(row["detected"] for row in rows)
    return {
        "evaluation_scope": scope,
        "node": node,
        "attack": {
            "detected": detected,
            "total": len(rows),
            "recall": ratio(detected, len(rows)),
            "macro_node_coverage": ratio(
                sum(row["node_coverage"] for row in rows), len(rows)
            ),
        },
        "per_attack": rows,
    }

def ratio(numerator, denominator):
    return numerator / denominator if denominator else None

def confusion_metrics(tp, fp, tn, fn):
    if any(not isinstance(n, int) or n < 0 for n in (tp, fp, tn, fn)):
        raise ValueError("confusion counts must be nonnegative integers")
    if tp + fp + tn + fn == 0:
        return {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            **dict.fromkeys(("precision", "recall", "f1", "accuracy", "mcc")),
        }
    truth, prediction, weights = [0, 0, 1, 1], [0, 1, 0, 1], [tn, fp, fn, tp]
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, prediction, average="binary", sample_weight=weights, zero_division=0
    )
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy_score(truth, prediction, sample_weight=weights)),
        "mcc": float(matthews_corrcoef(truth, prediction, sample_weight=weights)),
    }

def node_metrics(universe, truth, prediction):
    universe, truth, prediction = set(universe), set(truth), set(prediction)
    if not truth <= universe or not prediction <= universe:
        raise ValueError(
            "submission or ground truth contains a node outside the test universe"
        )
    return confusion_metrics(
        len(prediction & truth),
        len(prediction - truth),
        len(universe - (prediction | truth)),
        len(truth - prediction),
    )

def evaluation_scope(universe, attacks):
    """Fixed graph population shared by Agent and baselines, independent of scores.

    References PIDSMaker node_evaluation.py at the pinned source commit: labels
    are assigned within the evaluated population. Unlike a method-specific score
    population, this project freezes one complete graph population for all methods.
    Original campaign sets remain intact for campaign-level reporting.
    """

    universe = set(universe)
    original = (
        set().union(*(set(nodes) for nodes in attacks.values())) if attacks else set()
    )
    truth = original & universe
    return truth, {
        "policy": "fixed_graph_population",
        "universe_hash": digest(sorted(universe)),
        "source_nodes": len(universe),
        "original_gt_nodes": len(original),
        "evaluated_gt_nodes": len(truth),
        "excluded_gt_nodes": len(original - universe),
    }

def _row_digest_factory():
    """逐窗口共享只读输入编码，保留原始完整行哈希；可供多个线程使用。"""
    inputs = {}
    lock = Lock()

    def row_digest(row):
        required = row["required_edge_ids"]
        with lock:
            identity = id(required)
            if identity not in inputs:
                inputs[identity] = (required, canonical(required).encode())
            encoded = inputs[identity][1]
        value = hashlib.sha256()
        value.update(b"{")
        for index, key in enumerate(sorted(row)):
            if index:
                value.update(b",")
            value.update(canonical(key).encode())
            value.update(b":")
            value.update(
                encoded if key == "required_edge_ids" else canonical(row[key]).encode()
            )
        value.update(b"}")
        return "sha256:" + value.hexdigest()

    return row_digest

def _rank_window(rows, executor):
    row_digest = _row_digest_factory()
    hashes = {
        id(row): value
        for (_, row), value in zip(
            rows, executor.map(row_digest, (row for _, row in rows))
        )
    }
    return sorted(
        rows,
        key=lambda value: (
            -(
                value[1]["percentile"]
                if value[1]["percentile"] is not None
                else value[1]["score"]
            ),
            value[0],
            hashes[id(value[1])],
        ),
    )

def summarize_ranked_scores(
    artifacts, universe, attacks, *, include_curve=False, workers=1
):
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
        if artifact.get("artifact_kind") == "runtime_resources":
            raise ValueError(
                "offline evaluation requires a separate preparation with offline_scoring=true"
            )
        if artifact["score_hash"] != digest(
            artifact.get("rows", artifact.get("shards"))
        ):
            raise ValueError("qualification score checksum mismatch")
        if not artifact.get("weights_hash") or not artifact.get("calibration_hash"):
            raise ValueError("qualification requires trained and calibrated artifacts")
        thresholds = artifact["threshold"]
        if not all(
            isfinite(value)
            for value in (
                thresholds.values() if isinstance(thresholds, dict) else [thresholds]
            )
        ):
            raise ValueError("invalid calibrated threshold")
        total = (
            len(artifact["rows"])
            if "rows" in artifact
            else sum(shard["count"] for shard in artifact["shards"])
        )
        for row in log_tqdm(
            iter_visible_rows(artifact, 2**63 - 1),
            f"Evaluating {artifact['template_id']} scores",
            total=total,
            unit="row",
        ):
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
                or row["percentile"] is not None
                and (not isfinite(row["percentile"]) or not 0 <= row["percentile"] <= 1)
            ):
                raise ValueError(
                    "candidate lacks source UUID/time/input lineage or finite scores"
                )
            if row["percentile"] is None and len(artifacts) > 1:
                raise ValueError(
                    "Cross-method ranking requires comparable calibration; native subgraphs have no group-score ECDF"
                )
            if not score_is_anomalous(row, thresholds):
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
    false_positive_count = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for window, rows in sorted(by_window.items()):
            # 保留原来的内容哈希排序，只并行计算共享输入的完整行哈希。
            for template, row in _rank_window(rows, executor):
                card_count += 1
                new_nodes = set(row["node_uuids"]) - predicted
                false_positive_count += sum(node not in truth for node in new_nodes)
                predicted.update(new_nodes)
                evidence_edges.update(row.get("edge_ids", []))
                new_hits = {
                    key for key, nodes in attacks.items() if nodes & predicted
                } - hits
                point = {
                    "cards": card_count,
                    "unique_uuids": len(predicted),
                    "unique_edges": len(evidence_edges),
                    "detected_campaigns": len(hits | new_hits),
                    "false_positive_nodes": false_positive_count,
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
        "selection": "method_native_selection_or_benign_threshold_no_truncation",
        "ranking": "Chronological windows; benign ECDF where defined, otherwise within-method native score; content-hash ties.",
    }

def compare_results(candidate, core):
    """Paired descriptive evidence; A/B admission is deliberately not inferred."""
    evidence = []
    for partition in sorted(TRAIN):
        run, baseline = candidate[partition], core[partition]
        errors, base_errors = set(run["false_positive_nodes"]), set(
            baseline["false_positive_nodes"]
        )
        union = errors | base_errors
        evidence.append(
            {
                "partition": partition,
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

def run_qualification(config):
    if set(config["partitions"]) != set(TRAIN):
        raise ValueError(
            "qualification report requires all eight Agent-Train partitions"
        )
    manifest = json.loads(Path(config["expected_manifest"]).read_text())
    core, candidates, identities = {}, defaultdict(dict), []
    # 遍历分区读取冻结评分并生成私有资格报告。
    for partition, item in config["partitions"].items():
        resource = item["universe"]
        if file_hash(resource["path"]) != resource["hash"]:
            raise ValueError("source universe changed")
        universe = json.loads(Path(resource["path"]).read_text())
        attacks, _ = load_ground_truth(config["upstream"], partition, manifest)
        core[partition] = {}
        paths = item["detectors"]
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
            ) != (partition, template):
                raise ValueError("qualification artifact identity mismatch")
            artifacts[template] = artifact
            identities.append(
                {
                    "partition": partition,
                    "template": template,
                    "hash": resource["hash"],
                }
            )
        if not CORE.keys() <= artifacts.keys():
            raise ValueError("both core scorers are required for paired qualification")
        core[partition] = summarize_ranked_scores(
            [artifacts[key] for key in sorted(CORE)], universe, attacks
        )
        for template in CANDIDATE_METADATA:
            if template in artifacts:
                candidates[template][partition] = summarize_ranked_scores(
                    [artifacts[template]], universe, attacks
                )
    reports = {}
    for template in CANDIDATE_METADATA:
        results = candidates.get(template, {})
        if set(results) != set(TRAIN):
            reports[template] = {
                "status": "incomplete",
                "reason": "missing paired real scorer artifacts",
            }
        else:
            reports[template] = compare_results(results, core)
    return {
        "split_role": "agent_train",
        "status": "evidence_only_awaiting_admission_decision",
        "reports": reports,
        "artifacts": identities,
        "paired_core_results": core,
        "paired_candidate_results": dict(candidates),
        "timing": "Use measured cold-execution reports; ranking evaluation does not measure inference latency.",
    }

def qualification_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate detector outputs against private ground truth"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--private-report", type=Path, required=True)
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    atomic_json(
        args.private_report, run_qualification(json.loads(args.config.read_text()))
    )
    args.private_report.chmod(0o600)

def write_effectiveness(out, result):
    """小型指标与逐点明细分开保存；单事件阶跃图无额外信息，不再绘制。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        k: v for k, v in result.items() if k not in ("curve", "false_positive_nodes")
    }
    summary["details"] = {"false_positive_nodes": "false-positive-nodes.csv"}
    with (out / "false-positive-nodes.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["node_uuid"])
        writer.writerows((node,) for node in result["false_positive_nodes"])
    atomic_json(out / "metrics.json", summary, indent=2)
    return summary

def evaluate_prepared(base, runs, *, workers=1):
    evaluation_paths = project_paths(base)["data"]
    source = evaluation_paths["metadata"]
    manifest_path = source / "source_manifest.json"
    source_manifest = json.loads(manifest_path.read_text())
    for run in runs:
        artifact, manifest = load_deployment(run / "run.json")
        partition = artifact["partition"]
        ref_path = evaluation_paths["evaluation_universes"] / (partition + ".json")
        ref = json.loads(ref_path.read_text())
        if file_hash(ref["path"]) != ref["hash"]:
            raise ValueError("evaluation universe changed")
        universe = json.loads(Path(ref["path"]).read_text())
        attacks, _ = load_ground_truth(source, partition, source_manifest)
        out = run / "evaluation"
        target = out / "metrics.json"
        if target.exists():
            raise FileExistsError(target)
        start = time.perf_counter()
        result = summarize_ranked_scores([artifact], universe, attacks, workers=workers)
        if artifact.get("stages"):
            stages = {"native_subgraphs": result["node_metrics"]}
            for name, path in artifact["stages"].items():
                stage = summarize_ranked_scores(
                    [read_score_stream(path)], universe, attacks, workers=workers
                )
                write_effectiveness(out / "stages" / name, stage)
                stages[name] = stage["node_metrics"]
            result["stages"] = stages
        write_effectiveness(out, result)
        update_run(
            run,
            evaluation={
                "effectiveness": "complete",
                "partition": partition,
                "method": artifact["template_id"],
                "deployment_hash": manifest["deployment_hash"],
                "universe_hash": ref["hash"],
                "labels_hash": file_hash(manifest_path),
                "report_generation_seconds": time.perf_counter() - start,
                "workers": workers,
                "implementation_hash": file_hash(__file__),
            },
        )
        refresh_result_index(run.parents[4])
        print(
            json.dumps(
                {
                    "run": str(run),
                    "metrics": {
                        k: v
                        for k, v in result.items()
                        if k not in ("curve", "false_positive_nodes")
                    },
                }
            ),
            flush=True,
        )

def detector_evaluation_main(argv=None):
    # 评价进程独立加载私有标签，不与策略进程共享输入。

    parser = argparse.ArgumentParser(description="Evaluate prepared detector scores")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "1"))
    )
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    if args.workers < 1:
        parser.error("--workers must be positive")
    return evaluate_prepared(args.base, args.runs, workers=args.workers)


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
