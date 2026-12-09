"""计算节点检测、案件与告警、时效及证据指标，组织 detector 评估。"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from threading import Lock

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, matthews_corrcoef, precision_recall_fscore_support

from apt_detection_agent.detectors.artifacts import iter_visible_rows, score_release_end
from apt_detection_agent.detectors.inference import score_is_anomalous
from apt_detection_agent.utils.configuration import WINDOW_NS
from apt_detection_agent.utils.runtime import log_tqdm
from apt_detection_agent.utils.storage import atomic_json, canonical, digest, utc_time

EFFECTIVENESS_DETAILS = {
    "positive_nodes": "true-positive-nodes.csv",
    "false_positive_nodes": "false-positive-nodes.csv",
    "false_negative_nodes": "false-negative-nodes.csv",
}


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
    """优先最大化命中攻击数，再以节点交集数量打破平局。"""
    intersections = [[len(p & g) for g in attacks] for p in predictions]
    # 多命中一个攻击的权重必须超过全部节点重叠得分。
    dominance = 1 + sum(max(row, default=0) for row in intersections)
    weights = [[dominance + overlap if overlap else 0 for overlap in row] for row in intersections]
    return [(i, j) for i, j in maximum_weight_matching(weights) if intersections[i][j]]


def _record(value):
    """将领域记录转为独立评估字典。"""
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else dict(value)


def _alerts(values):
    """检查最终告警编号唯一性并提取有预测节点的活动告警。"""
    alerts = [_record(value) for value in values]
    ids = [a["alert_id"] for a in alerts]
    if len(ids) != len(set(ids)):
        raise ValueError("final alert IDs must be unique")
    return sorted(
        (a for a in alerts if a["status"] == "active" and a["predicted_malicious_nodes"]), key=lambda a: a["alert_id"]
    )


def _history_by_lineage(history):
    """按告警编号验证完整版本序列、时间和撤回生命周期。"""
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
            if not isinstance(timestamp, int) or not isinstance(version["emitted_at"], int):
                raise ValueError("alert times must be integer nanoseconds")
            if version["emitted_at"] > timestamp or previous is not None and timestamp < previous:
                raise ValueError("alert history times are inconsistent")
            if version["status"] not in {"active", "retracted"}:
                raise ValueError("unsupported alert status")
            if retracted:
                raise ValueError("re-emission after retraction requires a new alert lineage")
            if version["emitted_at"] != versions[0]["emitted_at"]:
                raise ValueError("emitted_at must be stable within a lineage")
            retracted = version["status"] == "retracted"
            previous = timestamp
    return grouped


def time_to_detection(attacks, active_alerts, history, attack_starts, campaign_ends=None, *, agent_windows=None):
    """按已指定的工作时钟计算 Agent 首次正确检出，其他系统沿用自身事件时间协议。"""
    grouped = _history_by_lineage(history)
    rows = []
    active_ids = {a["alert_id"] for a in active_alerts}
    expected_active = {
        key for key, values in grouped.items() if values[-1]["status"] == "active" and values[-1]["predicted_malicious_nodes"]
    }
    if active_ids != expected_active:
        raise ValueError("final active alerts differ from the complete alert history")
    for alert in active_alerts:
        final = grouped[alert["alert_id"]][-1]
        if set(final["predicted_malicious_nodes"]) != set(alert["predicted_malicious_nodes"]) or final["version"] != alert["version"]:
            raise ValueError("final alert does not match its latest history version")
    if agent_windows is not None:
        return agent_time_to_detection(attacks, history, attack_starts, campaign_ends or {}, agent_windows)
    versions_in_order = [version for lineage in grouped.values() for version in lineage]
    # 同时保留最终持续命中和全历史首次检出两个口径。
    for campaign_id, nodes in sorted(attacks.items()):
        if campaign_id not in attack_starts or not isinstance(attack_starts[campaign_id], int):
            raise ValueError("every attack requires its official start in integer nanoseconds")
        start = attack_starts[campaign_id]
        correct = list(evidence_supported_alerts(versions_in_order, nodes, start, (campaign_ends or {}).get(campaign_id)))
        qualified = {(alert["alert_id"], alert["version"]) for alert in correct}
        candidates = []
        for alert in active_alerts:
            if not set(alert["predicted_malicious_nodes"]) & nodes:
                continue
            versions = grouped[alert["alert_id"]]

            suffix = len(versions) - 1
            while suffix > 0 and (
                versions[suffix - 1]["status"] == "active" and set(versions[suffix - 1]["predicted_malicious_nodes"]) & nodes
            ):
                suffix -= 1
            for version in versions[suffix:]:
                if (version["alert_id"], version["version"]) in qualified:
                    candidates.append((version["updated_at"], alert["alert_id"], version["version"]))
                    break
        if candidates:
            timestamp, lineage, version = min(candidates)
            rows.append(
                {
                    "campaign_id": campaign_id,
                    "detected": True,
                    "basis": "temporal_node_overlap_not_campaign_identity",
                    "alert_id": lineage,
                    "alert_version": version,
                    "first_valid_emitted_at_ns": timestamp,
                    "official_attack_start_ns": attack_starts[campaign_id],
                    "ttd_seconds": (timestamp - attack_starts[campaign_id]) / 1e9,
                }
            )
        else:
            rows.append(
                {
                    "campaign_id": campaign_id,
                    "detected": False,
                    "status": (
                        "indeterminate" if any(set(a["predicted_malicious_nodes"]) & nodes for a in active_alerts) else "not_detected"
                    ),
                    "alert_id": None,
                    "alert_version": None,
                    "first_valid_emitted_at_ns": None,
                    "official_attack_start_ns": attack_starts[campaign_id],
                    "ttd_seconds": None,
                }
            )
        rows[-1]["event_time_detection"] = event_time_detection(correct, start)
    timings = distribution([row["ttd_seconds"] for row in rows if row["detected"]])
    summary = {"ttd_" + name + "_seconds": value for name, value in timings.items()}
    summary["detected_attacks_with_ttd"] = sum(row["detected"] for row in rows)
    summary["missed_attacks"] = sum(row.get("status") == "not_detected" for row in rows)
    summary["indeterminate_campaigns"] = sum(row.get("status") == "indeterminate" for row in rows)
    return summary, rows


def alert_publications(windows):
    """从已有窗口计时索引正式发布版本，不读取或重建运行时记录。"""
    return {
        (publication["alert_id"], publication["version"]): publication
        for window in windows.values() for publication in window.get("alert_publications", [])
    }


def agent_time_to_detection(attacks, history, attack_starts, campaign_ends, windows):
    """从攻击起始窗开放时的累计调查时钟，计算全部历史版本中的首次正确输出。"""
    history = [_record(value) for value in history]
    publications = alert_publications(windows)
    clock_recorded = any("agent_elapsed_start_seconds" in window for window in windows.values())
    rows = []
    for campaign, nodes in sorted(attacks.items()):
        start, end = attack_starts[campaign], campaign_ends.get(campaign)
        origin = next((window for window in windows.values() if window["window_start_ns"] <= start < window["window_end_ns"]), None)
        correct = list(evidence_supported_alerts(history, nodes, start, end))
        published = (alert for alert in correct if (alert["alert_id"], alert["version"]) in publications)
        hit = (min(published, key=lambda alert: publications[(alert["alert_id"], alert["version"])]["agent_elapsed_seconds"], default=None)
               if clock_recorded else next(iter(correct), None))
        publication = publications.get((hit["alert_id"], hit["version"])) if hit else None
        elapsed = origin.get("agent_elapsed_start_seconds") if origin else None
        measured = publication is not None and elapsed is not None
        rows.append({
            "campaign_id": campaign, "detected": hit is not None,
            "status": "detected" if measured else "timing_unavailable" if hit else "not_detected",
            "basis": "first_historical_node_overlap_with_attack_time_evidence",
            "event_time_detection": event_time_detection(correct, start),
            "official_attack_start_ns": start, "official_attack_start_utc": utc_time(start),
            "official_attack_end_ns": end, "official_attack_end_utc": utc_time(end) if end is not None else None,
            "origin_window_index": origin["window_id"] if origin else None,
            "origin_window_opened_at_utc": origin.get("opened_at_utc") if origin else None,
            "agent_elapsed_start_seconds": elapsed,
            "alert_id": hit["alert_id"] if hit else None, "alert_version": hit["version"] if hit else None,
            "first_correct_published_at_utc": publication["published_at_utc"] if publication else None,
            "agent_elapsed_at_detection_seconds": publication["agent_elapsed_seconds"] if publication else None,
            "agent_investigation_ttd_seconds": publication["agent_elapsed_seconds"] - elapsed if measured else None,
        })
    samples = [row["agent_investigation_ttd_seconds"] for row in rows if row["agent_investigation_ttd_seconds"] is not None]
    summary = {"agent_investigation_ttd_" + name + "_seconds": value for name, value in distribution(samples).items()}
    summary.update(
        ttd_clock="agent_investigation_active_time", ttd_origin="official_attack_start_window_opened",
        ttd_endpoint="first_correct_alert_version_durably_published", detected_attacks_with_ttd=len(samples),
        missed_attacks=sum(not row["detected"] for row in rows),
        attacks_with_unavailable_timing=sum(row["status"] == "timing_unavailable" for row in rows),
    )
    return summary, rows


def evidence_supported_alerts(history, nodes, start, end):
    """依次选出由攻击期事件支撑的活动版本，允许攻击结束后回溯报告。"""
    for alert in history:
        if alert["status"] != "active" or alert["updated_at"] < start:
            continue
        matched = nodes.intersection(alert["predicted_malicious_nodes"])
        if matched and any(
            edge["event_ns"] >= start and (end is None or edge["event_ns"] < end)
            and (edge["src_uuid"] in matched or edge["dst_uuid"] in matched)
            for edge in alert.get("evidence_edges", [])
        ):
            yield alert


def event_time_detection(correct, start):
    """取首次合格版本的可见窗口末端，用数据集时间计算回放发现延迟。"""
    hit = min(correct, key=lambda alert: (alert["updated_at"], alert["alert_id"], alert["version"]), default=None)
    return {
        "alert_id": hit["alert_id"] if hit else None,
        "alert_version": hit["version"] if hit else None,
        "official_attack_start_ns": start,
        "window_end_ns": hit["updated_at"] if hit else None,
        "ttd_seconds": (hit["updated_at"] - start) / 1e9 if hit else None,
    }


def _evidence_size(alert):
    """统计告警所含去重节点及证据边。"""
    nodes = set(alert.get("predicted_malicious_nodes", ())) | set(alert.get("anchor_nodes", ()))
    edges = set()
    for value in alert.get("evidence_edges", ()):
        edge = _record(value)
        edges.add(edge["edge_id"])
        nodes.update((edge["src_uuid"], edge["dst_uuid"]))
    return nodes, edges


def evaluate_run(universe, attacks, final_alerts, alert_history, attack_starts, usage=None, campaign_ends=None, *, effectiveness_only=False, agent_windows=None, positives=None):
    """在固定节点总体上计算节点、攻击、告警图及检测延迟，标签不进入 Agent。"""
    attacks = {key: set(nodes) for key, nodes in attacks.items()}
    if any(not nodes for nodes in attacks.values()):
        raise ValueError("empty ground-truth attack")

    for value in alert_history:
        record = _record(value)
        if any(record[key] % WINDOW_NS for key in ("emitted_at", "updated_at")):
            raise ValueError("alert timestamps must use released UTC quarter-hour boundaries")
    active = _alerts(final_alerts)
    universe = set(universe)
    truth, scope = evaluation_scope(universe, attacks)
    predictions = [set(a["predicted_malicious_nodes"]) for a in active]
    prediction = set().union(*predictions) if predictions else set()
    node = node_metrics(universe, truth, prediction)
    attack_rows = [
        {"campaign_id": key, "detected": bool(prediction & nodes), "node_coverage": len(prediction & nodes) / len(nodes)}
        for key, nodes in sorted(attacks.items())
    ]
    detected = sum(row["detected"] for row in attack_rows)
    attack = {
        "detected": detected,
        "total": len(attacks),
        "recall": ratio(detected, len(attacks)),
        "macro_node_coverage": ratio(sum(row["node_coverage"] for row in attack_rows), len(attacks)),
    }
    campaign_ids = sorted(attacks)
    matches = graph_matching(predictions, [attacks[key] for key in campaign_ids])
    graph = alert_graph_metrics(active, attacks, matches)
    if effectiveness_only and agent_windows is None:
        agent_windows = {}
    streaming, ttd_rows = time_to_detection(attacks, active, alert_history, attack_starts, campaign_ends, agent_windows=agent_windows)
    event_delays = [row["event_time_detection"]["ttd_seconds"] for row in ttd_rows]
    measured_delays = [delay for delay in event_delays if delay is not None]
    streaming["event_time_detection"] = {
        "detected_campaigns": len(measured_delays), "total_campaigns": len(event_delays),
        "ttd_seconds": distribution(measured_delays),
    }
    history = [_record(a) for a in alert_history]
    diagnostics = {
        "alert_updates": sum(a["status"] == "active" and a["version"] > 1 for a in history),
        "alert_retractions": sum(a["status"] == "retracted" for a in history),
    }
    result = {
        "evaluation_scope": scope,
        "prediction_policy": "final_active_alert_node_union",
        "campaign_metric_basis": "node_overlap_not_attack_identity",
        "node": node,
        "attack": attack,
        "alert_graph": graph,
        "streaming": streaming,
        "per_attack": attack_rows,
        "per_attack_ttd": ttd_rows,
        "alert_graph_matching": [{"alert_id": active[i]["alert_id"], "campaign_id": campaign_ids[j]} for i, j in matches],
        "diagnostics": diagnostics,
    }

    if positives is not None:
        if agent_windows is None or campaign_ends is None:
            raise ValueError("online node metrics require replayed windows and campaign ends")
        online_attacks = {key: nodes & universe for key, nodes in attacks.items() if nodes & universe}
        result["online_node"] = online_node_metrics(
            online_attacks, attack_starts, campaign_ends, alert_history, agent_windows, positives, node["fp"]
        )

    if agent_windows is not None:
        result["node_comparison"] = build_node_comparison(universe, truth, history, prediction, node, agent_windows)

    if effectiveness_only:
        return result

    cost, efficiency = summarize_usage(usage or {})
    result["agent_cost"] = cost
    result["streaming"].update(efficiency)
    if agent_windows is None:
        result["streaming"].update(ttd_clock="event_time_window_end_exclusive", ttd_release_interval_seconds=900)
    result["metric_availability"] = {
        "status": "not_defined_by_node_ground_truth",
        "complete_chain_delay_seconds": None,
        "edge_attack_classification": "not_scored_without_edge_labels",
    }
    return result


def online_node_metrics(attacks, starts, ends, history, windows, positives, entity_fp):
    """按node_tw窗口归属计算在线节点指标；FP沿用实体级判定，不可检出正样本单列诊断。"""
    rows = sorted((int(value["window_start_ns"]), int(value["window_end_ns"])) for value in windows.values())
    if not rows:
        raise ValueError("online metrics require replayed windows")
    grouped = defaultdict(list)
    for value in history:
        record = _record(value)
        grouped[record["alert_id"]].append(record)
    for versions in grouped.values():
        versions.sort(key=lambda alert: alert["version"])
    pointers = dict.fromkeys(grouped, 0)
    claims = []
    # 逐窗口推进各告警的最新可见版本，得到窗口结束时的提交状态。
    for _, window_end in rows:
        state = set()
        for alert_id, versions in grouped.items():
            index = pointers[alert_id]
            while index + 1 < len(versions) and versions[index + 1]["updated_at"] <= window_end:
                index += 1
            pointers[alert_id] = index
            version = versions[index]
            if version["status"] == "active" and version["updated_at"] <= window_end:
                state.update(version["predicted_malicious_nodes"])
        claims.append(state)

    tp_nodes, fn_nodes, late, undetectable, ttd, per_campaign = [], [], [], [], [], []
    non_positive_claims = {}
    for campaign, nodes in sorted(attacks.items()):
        entry = positives["campaigns"].get(campaign)
        if entry is None:
            raise ValueError("online metrics require positive windows for every campaign")
        hits, campaign_fn, campaign_undetectable, persistent = {}, [], 0, 0
        for node in sorted(nodes):
            positive = set(entry["positive"].get(node, ()))
            if not positive:
                campaign_undetectable += 1
                undetectable.append(
                    {
                        "campaign_id": campaign,
                        "node_uuid": node,
                        "reason": "outside_replay" if node in entry["outside_replay"] else "no_visible_event",
                    }
                )
                continue
            hit = next(
                (window_end for (window_start, window_end), state in zip(rows, claims) if window_start in positive and node in state),
                None,
            )
            if hit is None:
                campaign_fn.append(node)
                fn_nodes.append(node)
                if any(node in state for state in claims):
                    late.append(node)
            else:
                hits[node] = hit
                tp_nodes.append(node)
                ttd.append((hit - starts[campaign]) / 1e9)
            persistent += sum(
                node in state for (window_start, _), state in zip(rows, claims) if window_start not in positive
            )
        per_campaign.append(
            {
                "campaign_id": campaign,
                "detected": bool(hits),
                "tp_nodes": len(hits),
                "fn_nodes": len(campaign_fn),
                "undetectable_nodes": campaign_undetectable,
                "first_positive_hit_window_end_ns": min(hits.values()) if hits else None,
                "online_ttd_seconds": (min(hits.values()) - starts[campaign]) / 1e9 if hits else None,
            }
        )
        non_positive_claims[campaign] = persistent

    tp, fn = len(tp_nodes), len(fn_nodes)
    return {
        "policy": "node_tw_window_attribution_with_entity_level_fp",
        "positive_definition": (
            "GT node with a visible event inside the official attack interval, attributed to its containing replayed 900s window"
        ),
        "tp": tp,
        "fn": fn,
        "fp": entity_fp,
        "undetectable": len(undetectable),
        "precision": ratio(tp, tp + entity_fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + entity_fp + fn),
        "node_ttd_seconds": distribution(ttd),
        "late_correct_claims": sorted(late),
        "undetectable_nodes": undetectable,
        "non_positive_claim_windows": dict(sorted(non_positive_claims.items())),
        "per_campaign": per_campaign,
    }


def build_node_comparison(universe, truth, history, final_prediction, final_metrics, windows):
    """离线比较各告警首次发布与最终有效节点，复用主评估真值及最终指标。"""
    publications = alert_publications(windows)
    grouped = defaultdict(list)
    for alert in history:
        grouped[alert["alert_id"]].append(alert)
    first_prediction, alerts = set(), []
    for alert_id, versions in grouped.items():
        published = [row for row in versions if (alert_id, row["version"]) in publications]
        first, final = (published[0] if published else versions[0]), versions[-1]
        if first["status"] == "active":
            first_prediction.update(first["predicted_malicious_nodes"])
        row = {"alert_id": alert_id, "case_id": final["case_id"]}
        for name, version in (("first_publication", first), ("final_version", final)):
            publication = publications.get((alert_id, version["version"]))
            row[name] = {
                "version": version["version"], "status": version["status"],
                "visible_until_utc": utc_time(version["updated_at"]),
                "published_at_utc": publication["published_at_utc"] if publication else None,
                "agent_elapsed_seconds": publication["agent_elapsed_seconds"] if publication else None,
                "timing_status": "recorded" if publication else "timing_unavailable",
            }
        row["first_publication"]["selection_basis"] = "published_version" if published else "first_archived_version_timing_unavailable"
        row["first_publication"]["included_in_first_union"] = first["status"] == "active"
        row["final_version"]["included_in_final_union"] = final["status"] == "active"
        alerts.append(row)
    comparison = {
        "first_correct_detection": {"file": "per_attack.json", "field": "<campaign_id>.first_detection"},
        "time_semantics": {
            "published_at_utc": "actual_execution_utc_after_durable_output",
            "visible_until_utc": "dataset_event_time_boundary_not_execution_time",
            "agent_elapsed_seconds": "cumulative_agent_work_excluding_preparation_and_between_window_waits",
            "final_version": "latest_agent_submission_not_an_extra_confirmation_or_attack_end",
            "missing_timing": "null_without_event_time_fallback",
        },
        "alerts": alerts,
    }
    for name, predicted, metrics in (
        ("first_publication", first_prediction, node_metrics(universe, truth, first_prediction)),
        ("final_active", final_prediction, final_metrics),
    ):
        comparison[name] = {
            "predicted_nodes": sorted(predicted),
            "tp_nodes": sorted(predicted & truth), "fp_nodes": sorted(predicted - truth), "fn_nodes": sorted(truth - predicted),
            "metrics": {key: metrics[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1")},
        }
    return comparison


def alert_graph_metrics(active, attacks, matches):
    """共享告警集合匹配后的计数与证据规模计算，不引入时间或新的业务检查。"""
    tp, fp, fn = len(matches), len(active) - len(matches), len(attacks) - len(matches)
    burdens = [_evidence_size(a) for a in active]
    node_burden = distribution([len(n) for n, _ in burdens])
    edge_burden = distribution([len(e) for _, e in burdens])
    return {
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
        "total_unique_evidence_nodes": (len(set().union(*(n for n, _ in burdens))) if burdens else 0),
        "total_unique_evidence_edges": (len(set().union(*(e for _, e in burdens))) if burdens else 0),
    }


def evaluate_node_submission(universe, attacks, predicted_nodes):
    """评估 detector 的节点预测，不推造告警分组或检测延迟。"""
    attacks = {key: set(value) for key, value in attacks.items()}
    if any(not value for value in attacks.values()):
        raise ValueError("empty ground-truth attack")
    predicted = set(predicted_nodes)
    universe = set(universe)
    truth, scope = evaluation_scope(universe, attacks)
    node = node_metrics(universe, truth, predicted)
    rows = [
        {"campaign_id": key, "detected": bool(value & predicted), "node_coverage": len(value & predicted) / len(value)}
        for key, value in sorted(attacks.items())
    ]
    detected = sum(row["detected"] for row in rows)
    return {
        "evaluation_scope": scope,
        "campaign_metric_basis": "node_overlap_not_attack_identity",
        "node": node,
        "attack": {
            "detected": detected,
            "total": len(rows),
            "recall": ratio(detected, len(rows)),
            "macro_node_coverage": ratio(sum(row["node_coverage"] for row in rows), len(rows)),
        },
        "per_attack": rows,
    }


def ratio(numerator, denominator):
    """计算比值，分母为零时返回不可用。"""
    return numerator / denominator if denominator else None


def confusion_metrics(tp, fp, tn, fn):
    """用标准指标库从混淆计数计算节点指标。"""
    if any(not isinstance(n, int) or n < 0 for n in (tp, fp, tn, fn)):
        raise ValueError("confusion counts must be nonnegative integers")
    if tp + fp + tn + fn == 0:
        return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, **dict.fromkeys(("precision", "recall", "f1", "accuracy", "mcc"))}
    truth, prediction, weights = [0, 0, 1, 1], [0, 1, 0, 1], [tn, fp, fn, tp]
    precision, recall, f1, _ = precision_recall_fscore_support(truth, prediction, average="binary", sample_weight=weights, zero_division=0)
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
    """检查预测所属总体并计算节点混淆计数。"""
    universe, truth, prediction = set(universe), set(truth), set(prediction)
    if not truth <= universe or not prediction <= universe:
        raise ValueError("submission or ground truth contains a node outside the test universe")
    return confusion_metrics(
        len(prediction & truth), len(prediction - truth), len(universe - (prediction | truth)), len(truth - prediction)
    )


def evaluation_scope(universe, attacks):
    """固定完整图节点总体；图外真实标签单独报告，攻击集合保持原样。"""

    universe = set(universe)
    original = set().union(*(set(nodes) for nodes in attacks.values())) if attacks else set()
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
        """复用共享输入编码，计算完整评分行的稳定摘要。"""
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
            value.update(encoded if key == "required_edge_ids" else canonical(row[key]).encode())
        value.update(b"}")
        return "sha256:" + value.hexdigest()

    return row_digest


def _rank_window(rows, executor):
    """按分位数或本方法原生分数排序，以内容摘要稳定处理并列项。"""
    row_digest = _row_digest_factory()
    hashes = {id(row): value for (_, row), value in zip(rows, executor.map(row_digest, (row for _, row in rows)))}
    return sorted(
        rows,
        key=lambda value: (
            -(value[1]["percentile"] if value[1]["percentile"] is not None else value[1]["score"]),
            value[0],
            hashes[id(value[1])],
        ),
    )


def summarize_ranked_scores(artifacts, universe, attacks, *, include_curve=False, workers=1, attack_starts=None):
    """按窗口排序完整异常卡，统计节点成本及首个攻击命中；不借助标签拆分卡片。"""
    by_window = defaultdict(list)
    universe = set(universe)
    truth, scope = evaluation_scope(universe, attacks)
    for artifact in artifacts:
        if artifact.get("artifact_kind") == "runtime_resources":
            raise ValueError("evaluate saved scores from the standalone window inference command")
        thresholds = artifact["threshold"]
        if not all(isfinite(value) for value in (thresholds.values() if isinstance(thresholds, dict) else [thresholds])):
            raise ValueError("invalid calibrated threshold")
        total = len(artifact["rows"]) if "rows" in artifact else sum(shard["count"] for shard in artifact["shards"])
        for row in log_tqdm(
            iter_visible_rows(artifact, 2**63 - 1), f"Evaluating {artifact['template_id']} scores", total=total, unit="row"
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
                raise ValueError("candidate lacks source UUID/time/input lineage or finite scores")
            if row["percentile"] is None and len(artifacts) > 1:
                raise ValueError("Cross-method ranking requires comparable calibration; native subgraphs have no group-score ECDF")
            if not score_is_anomalous(row, thresholds):
                continue
            release_end = score_release_end(row)
            by_window[release_end].append((artifact["template_id"], row))

    predicted, evidence_edges, hits = set(), set(), set()
    curve = [{"cards": 0, "unique_uuids": 0, "unique_edges": 0, "detected_campaigns": 0, "false_positive_nodes": 0}]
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
                    key
                    for key, nodes in attacks.items()
                    if nodes & set(row["node_uuids"]) and (attack_starts is None or window >= attack_starts[key])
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
                    first_hits[key] = {"cards": point["cards"], "unique_uuids": point["unique_uuids"], "window_end_ns": window}
                hits.update(new_hits)
                if include_curve:
                    curve.append(point)
    effectiveness = evaluate_node_submission(universe, attacks, predicted)
    return {
        "node_metrics": effectiveness["node"],
        "attack": effectiveness["attack"],
        "per_attack": effectiveness["per_attack"],
        "evaluation_scope": scope,
        "campaign_metric_basis": "node_overlap_not_attack_identity",
        "campaign_hits": sorted(hits),
        "first_hit": {key: first_hits.get(key) for key in sorted(attacks)},
        "positive_nodes": sorted(predicted & truth),
        "false_positive_nodes": sorted(predicted - truth),
        "false_negative_nodes": sorted(truth - predicted),
        "candidate_count": card_count,
        **({"curve": curve} if include_curve else {}),
        "selection": "method_native_selection_or_benign_threshold_no_truncation",
        "ranking": "Chronological windows; benign ECDF where defined, otherwise within-method native score; content-hash ties.",
    }


def write_effectiveness(out, result):
    """指标与 TP、FP、FN 节点明细分开保存；positive 文件仅指 TP。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    details = EFFECTIVENESS_DETAILS
    summary = {k: v for k, v in result.items() if k != "curve" and k not in details}
    summary["details"] = details
    for key, filename in details.items():
        with (out / filename).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["node_uuid"])
            writer.writerows((node,) for node in result[key])
    atomic_json(out / "metrics.json", summary, indent=2)
    return summary


def distribution(values):
    """计算实测样本的最小值、中位数、九十分位数及最大值。"""
    values = sorted(values)
    if not values:
        return {"min": None, "median": None, "p90": None, "max": None}
    return {"min": values[0], "median": median(values), "p90": values[ceil(0.9 * len(values)) - 1], "max": values[-1]}


def summarize_usage(usage):
    """汇总实际用量和嵌套耗时；缓存 token 已计入总输入，不重复累加。"""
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

    analytical = [cost[k] for k in ("detector_tool_calls", "provenance_tool_calls")]
    if all(value is not None for value in analytical):
        expected = sum(analytical)
        if cost["analytical_tool_calls"] is not None and cost["analytical_tool_calls"] != expected:
            raise ValueError("analytical calls must equal detector + provenance")
        cost["analytical_tool_calls"] = expected

    def measured_ratio(numerator, denominator):
        """仅在分子和分母均有实测值时计算比率。"""
        a, b = usage.get(numerator), usage.get(denominator)
        return ratio(a, b) if a is not None and b is not None else None

    cost["tool_error_rate"] = measured_ratio("tool_calls_failed_or_invalid", "tool_calls_attempted")
    cost["empty_result_rate"] = measured_ratio("successful_empty_query_calls", "successful_query_calls")
    cost["node_retrieval_ratio"] = measured_ratio("unique_nodes_retrieved", "released_unique_nodes")
    cost["edge_retrieval_ratio"] = measured_ratio("unique_edges_retrieved", "released_unique_edges")
    if cost["input_tokens"] is not None and cost["cached_input_tokens"] is not None and cost["cached_input_tokens"] > cost["input_tokens"]:
        raise ValueError("cached tokens are a subset of total input tokens")
    cost["api_cost_usd"] = usage.get("api_cost_usd")
    cost["gpu_seconds"] = usage.get("gpu_seconds")
    cost["budget_exhaustion"] = {key: usage.get("budget_exhaustion", {}).get(key) for key in ("token",)}
    profile = usage.get("execution_profile")
    if profile is not None and profile not in {"cold_integrated", "warm_cached"}:
        raise ValueError("unknown streaming execution profile")
    if profile is not None:
        if usage.get("warm_cached") is not (profile == "warm_cached"):
            raise ValueError("execution profile and warm_cached flag disagree")
        if not usage.get("hardware_profile") or not usage.get("concurrency_profile"):
            raise ValueError("streaming efficiency requires frozen hardware/concurrency")
    efficiency = {
        "execution_profile": profile,
        "warm_cached": usage.get("warm_cached"),
        "hardware_profile": usage.get("hardware_profile"),
        "concurrency_profile": usage.get("concurrency_profile"),
        "agent_window_seconds": 900,
        "efficiency_table": ("main" if profile == "cold_integrated" else "extension" if profile == "warm_cached" else None),
        "detector_window_timings": usage.get("detector_window_timings"),
    }

    for prefix, key in [("window_latency", "window_latency_seconds"), ("decision_latency", "decision_latency_seconds")]:
        samples = usage.get(key, [])
        if any(not isinstance(value, (int, float)) or not isfinite(value) or value < 0 for value in samples):
            raise ValueError("latency must be finite and nonnegative")
        efficiency.update({f"{prefix}_{name}_seconds": value for name, value in distribution(samples).items()})
    efficiency["effective_edges_per_second"] = measured_ratio("released_unique_edges", "active_seconds")
    efficiency["real_time_factor"] = measured_ratio("active_seconds", "replayed_span_seconds")
    for key in (
        "end_to_end_wall_seconds",
        "cpu_utilization_mean",
        "cpu_utilization_p90",
        "peak_cpu_rss_bytes",
        "peak_gpu_allocated_bytes",
        "peak_gpu_reserved_bytes",
    ):
        efficiency[key] = usage.get(key)
    # 事件时间的检测延迟与实际耗时分开；读取已有 Parquet 不等于原始日志建图。
    efficiency["measurement_scope"] = usage.get("measurement_scope")
    efficiency["raw_log_to_graph_seconds"] = None
    efficiency["raw_log_to_graph_status"] = "preexisting_parquet_not_measured"
    efficiency["replay_mode"] = "lockstep_event_time"
    efficiency["asynchronous_end_to_end_delay_seconds"] = None
    phases = {}

    def add_samples(name, samples):
        """验证阶段耗时并汇总样本数量、总量及分布。"""
        if any(not isinstance(v, (int, float)) or not isfinite(v) or v < 0 for v in samples):
            raise ValueError("phase durations must be finite and nonnegative")
        phases[name] = {"count": len(samples), "total_seconds": sum(samples) if samples else None, **distribution(samples)}

    for name in ("context_seconds", "policy_seconds"):
        add_samples(name.removesuffix("_seconds"), usage.get(name, []))
    windows = usage.get("detector_window_timings") or []
    for field in ("source_read_ms", "all_detectors_ms"):
        add_samples(field.removesuffix("_ms"), [w[field] / 1000 for w in windows if field in w])
    detector_ids = sorted({d["detector_id"] for w in windows for d in w["detectors"]})
    for detector in detector_ids:
        for field in ("feature_update_ms", "inference_ms", "state_update_ms", "materialization_ms", "total_ms"):
            add_samples(
                detector + "." + field.removesuffix("_ms"),
                [d[field] / 1000 for w in windows for d in w["detectors"] if d["detector_id"] == detector and field in d],
            )
    for tool in sorted({t["tool"] for t in usage.get("tool_timings", [])}):
        add_samples("tool." + tool, [t["seconds"] for t in usage["tool_timings"] if t["tool"] == tool])
    measurements = [d for w in windows for d in w["detectors"]]
    efficiency["detector_peak_gpu_allocated_bytes"] = max(
        (d["peak_gpu_allocated_bytes"] for d in measurements if d.get("peak_gpu_allocated_bytes") is not None), default=None
    )
    efficiency["detector_peak_gpu_reserved_bytes"] = max(
        (d["peak_gpu_reserved_bytes"] for d in measurements if d.get("peak_gpu_reserved_bytes") is not None), default=None
    )
    efficiency["detector_peak_cpu_rss_bytes"] = max(
        (d["peak_cpu_rss_bytes"] for d in measurements if d.get("peak_cpu_rss_bytes") is not None), default=None
    )
    efficiency["phase_seconds"] = phases
    efficiency["phase_accounting"] = "nested timings; do not sum phases as end-to-end wall time"
    cost["summary_calls"] = usage.get("summary_calls")
    cost["summary_failures"] = usage.get("summary_failures")
    cost["summary_usage"] = usage.get("summary_usage")
    cost["compaction_effects"] = usage.get("compaction_effects", [])
    return cost, efficiency
