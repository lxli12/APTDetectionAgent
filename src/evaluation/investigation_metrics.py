"""调查告警匹配、证据和发现时间评价。"""

# 模块关系：独立评价链路：读取已保存运行及必要标签 → 对齐评价范围 → 计算指标并写出报告；本模块的标签与结果不得回流调查上下文。

from __future__ import annotations

from collections import defaultdict
from math import isfinite

from env.schemas import AGENT_WINDOW_NS
from evaluation.detection_metrics import evaluation_scope, node_metrics, ratio
from evaluation.system_metrics import distribution, summarize_usage


# 用途：求预测攻击与真实攻击之间的最大权重一对一匹配。
# 输入：weights：预测攻击与真实攻击的二维匹配权重矩阵；元素越大越优先匹配。
# 返回：[]；或 sorted(((column, row) if transpose else (row, column) for (row, column) in
# pairs))。
def maximum_weight_matching(weights):
    """Return (row, column) assignments maximizing total weight.

    Rectangular Hungarian algorithm, O(min(n,m)^2 * max(n,m)). Empty/zero
    weights are supported; callers decide whether zero-weight edges are valid.
    Input order is the deterministic tie-break; no random seed is consumed.
    """
    if not weights or not weights[0]:
        return []
    original_rows, original_columns = len(weights), len(weights[0])
    if any(len(row) != original_columns for row in weights):
        raise ValueError("ragged assignment matrix")
    if any(not isfinite(value) for row in weights for value in row):
        raise ValueError("assignment weights must be finite")
    transpose = original_rows > original_columns
    matrix = [list(row) for row in zip(*weights)] if transpose else weights
    n, m = len(matrix), len(matrix[0])
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    owner, previous = [0] * (m + 1), [0] * (m + 1)
    # 逐行寻找增广路径以扩展最大权重匹配。
    for i in range(1, n + 1):
        owner[0] = i
        column = 0
        minimum, used = [float("inf")] * (m + 1), [False] * (m + 1)
        while True:
            used[column] = True
            row = owner[column]
            delta, next_column = float("inf"), 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                reduced = -matrix[row - 1][j - 1] - u[row] - v[j]
                if reduced < minimum[j]:
                    minimum[j], previous[j] = reduced, column
                if minimum[j] < delta:
                    delta, next_column = minimum[j], j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            column = next_column
            if owner[column] == 0:
                break
        while column:
            predecessor = previous[column]
            owner[column] = owner[predecessor]
            column = predecessor
    pairs = [(owner[j] - 1, j - 1) for j in range(1, m + 1) if owner[j]]
    return sorted(
        (column, row) if transpose else (row, column) for row, column in pairs
    )


# 用途：计算攻击节点集合的匹配权重并执行一对一配对。
# 输入：predictions：模型给出的预测值或预测节点集合。
#       attacks：独立评价的真实标签／攻击集合，禁止进入 Agent 输入。
# 返回：按推导式筛选／映射后的列表。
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


# 用途：从原始记录中提取本计算需要的状态或审计字段。
# 输入：value：待转换、校验或计算的输入值。
# 返回：value.model_dump(mode='json') if hasattr(value, 'model_dump') else dict(value)。
def _record(value):
    return (
        value.model_dump(mode="json") if hasattr(value, "model_dump") else dict(value)
    )


# 用途：提取评价需要的有效告警记录，保持告警身份与版本。
# 输入：values：待转换、校验或计算的输入值。
# 返回：sorted((a for a in alerts if a['status'] == 'active'), key=lambda a:
# a['alert_id'])。
def _alerts(values):
    alerts = [_record(value) for value in values]
    ids = [a["alert_id"] for a in alerts]
    if len(ids) != len(set(ids)):
        raise ValueError("final alert IDs must be unique")
    return sorted(
        (a for a in alerts if a["status"] == "active"), key=lambda a: a["alert_id"]
    )


# 用途：按告警来源链整理历史版本，供首次发现与后续扩展评价。
# 输入：history：按时间排序的动作或告警历史。
# 返回：grouped。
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


# 用途：根据真实攻击起点与有效告警时间计算发现延迟。
# 输入：attacks：独立评价的真实标签／攻击集合，禁止进入 Agent 输入。
#       active_alerts：当前有效或最终提交的告警集合。
#       history：按时间排序的动作或告警历史。
#       attack_starts：各攻击的真实开始时间，仅评价时使用。
# 返回：(summary, rows)。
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


# 用途：统计告警引用的实际证据规模。
# 输入：alert：一条告警及其证据支持节点。
# 返回：(nodes, edges)。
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


# 用途：根据运行轨迹与独立真实标签计算调查质量指标。
# 输入：universe：评价使用的节点全集或各分区全集。
#       attacks：独立评价的真实标签／攻击集合，禁止进入 Agent 输入。
#       final_alerts：当前有效或最终提交的告警集合。
#       alert_history：所有告警版本的历史。
#       attack_starts：各攻击的真实开始时间，仅评价时使用。
#       usage：模型或工具实际返回的用量统计；默认 None。
# 返回：result。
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
        if any(record[key] % AGENT_WINDOW_NS for key in ("emitted_at", "updated_at")):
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


# 用途：计算最终提交恶意节点集合的精确率、召回率及匹配结果。
# 输入：universe：评价使用的节点全集或各分区全集。
#       attacks：独立评价的真实标签／攻击集合，禁止进入 Agent 输入。
#       predicted_nodes：模型提交的恶意节点集合或按攻击分组的集合。
# 返回：字典（evaluation_scope, node, attack, per_attack）。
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
