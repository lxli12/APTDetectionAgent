"""将系统 baseline 明确的恶意判断转换为统一告警版本与原始证据。"""

from copy import deepcopy


def offline_alerts(submissions, evidence):
    """批量读取最终证据，只保留事后结论，不创造告警发布时间。"""
    edges = evidence.evidence_edges([edge for row in submissions for edge in row["evidence_edges"]])
    return {row["alert_id"]: {**row, "status": "active", "evidence_edges": [edges[edge_id] for edge_id in row["evidence_edges"]]}
            for row in submissions}


def update_alerts(previous, submissions, evidence, end_ns, sequence, history):
    """将作者最终判断投影为完整告警版本，撤回后再次发布建立新继承链。"""
    edge_ids = [edge for row in submissions for edge in row["evidence_edges"]]
    edges = evidence.evidence_edges(edge_ids)
    current = {}
    for row in submissions:
        key = row["alert_id"]
        old = previous.get(key)
        record = {"alert_id": old["alert_id"] if old else f"win-{sequence}:{key}", "version": old["version"] + 1 if old else 1,
                  "status": "active", "emitted_at": old["emitted_at"] if old else end_ns, "updated_at": end_ns,
                  "predicted_malicious_nodes": row["predicted_malicious_nodes"],
                  "evidence_edges": [edges[edge_id] for edge_id in row["evidence_edges"]], "conclusion": row["conclusion"]}
        current[key] = record
        history.append(deepcopy(record))
    for key in previous.keys() - current.keys():
        history.append({**deepcopy(previous[key]), "status": "retracted", "version": previous[key]["version"] + 1, "updated_at": end_ns})
    return current
