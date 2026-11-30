"""读取已发布 detector 结果。"""

from .feedback import ContractError
from .interface import result_page

from apt_detection_agent.preprocessing.events import event_view
from apt_detection_agent.utils.storage import digest


def query_detector(env, call, call_id):
    """分页筛选已发布异常卡，附带当前检测器完成状态。"""
    a = dict(call.arguments)
    visible = env.query_visible
    tr = a["time_range"]
    offset = env._page_token(a)
    identity = "detector-query:" + digest(
        {k: v for k, v in a.items() if k != "page_token"}
    )
    saved = env.page_queries.get(identity)
    if saved is None:
        if a.get("node_uuids"):
            scores = env.detectors.entity_scores(
                a["detector_id"], tr["start"], tr["end"], visible, a["node_uuids"]
            )
            if a.get("entity_types"):
                scores = [
                    row
                    for row in scores
                    if any(
                        env.adapter.node_attributes(n).node_type in a["entity_types"]
                        for n in set(row["node_uuids"]) & set(a["node_uuids"])
                    )
                ]
            saved = {"scores": scores}
        else:
            saved = {}
        env.page_queries[identity] = saved
    if "scores" in saved:
        rows = saved["scores"]
        selected_scores = rows[offset : offset + a["anomaly_cards_per_page"]]
        return (
            {
                "scores": selected_scores,
                "score_status": "available" if rows else "no_score_in_published_range",
            },
            result_page(env, a, len(rows), offset, len(selected_scores), "scores"),
            [],
            [],
        )
    selected, total = env.detectors.query(
        a["detector_id"],
        tr["start"],
        tr["end"],
        visible,
        call_id,
        limit=a["anomaly_cards_per_page"],
        offset=offset,
        include_total=True,
        entity_types=a.get("entity_types"),
        node_type=lambda n: env.adapter.node_attributes(n).node_type,
    )
    page = result_page(env, a, total, offset, len(selected), "anomaly_cards")
    selected = [env.anomalies.get(c.record_id, c) for c in selected]
    views = []
    for card in selected:
        view = anomaly_view(
            env,
            card.model_dump(),
            0,
            env.task.tool_limits["read_records"]["record_members_per_page"],
        )
        views.append(view)
    processing = (
        env.detector_window_timings[-1].get("processing", {}).get(a["detector_id"], {})
    )
    return (
        {
            "records": views,
            "processing": processing,
        },
        page,
        [],
        selected,
    )


def anomaly_view(env, raw, offset, limit):
    """先分页原始事件，再补充孤立实体，保留当前页事件端点。"""
    if type(offset) is not int or type(limit) is not int or offset < 0 or limit < 1:
        raise ContractError("invalid_card_page")
    visible = env.query_visible
    if raw["edge_ids"]:
        cache = env.page_queries.setdefault(
            "anomaly-members:" + digest([raw["record_id"], visible.event_ns]), {}
        )
        if "events" not in cache:
            members = env.adapter.read_edges(raw["edge_ids"], visible)
            cache["events"] = [event_view(event) for event in members]
            cache["endpoints"] = sorted(
                {node for event in members for node in (event.src_uuid, event.dst_uuid)}
            )
        edges = cache["events"][offset : offset + limit]
        nodes = sorted(
            {node for edge in edges for node in (edge["src_uuid"], edge["dst_uuid"])}
        )
        endpoints = set(cache["endpoints"])
        isolated = [n for n in raw["node_uuids"] if n not in endpoints]
        start = max(0, offset - len(raw["edge_ids"]))
        if len(edges) < limit:
            nodes = sorted(
                set(nodes) | set(isolated[start : start + limit - len(edges)])
            )
        total = len(raw["edge_ids"]) + len(isolated)
    else:
        edges = []
        nodes = raw["node_uuids"][offset : offset + limit]
        total = len(raw["node_uuids"])
    next_offset = offset + limit if offset + limit < total else None
    return {
        **{
            k: v
            for k, v in raw.items()
            if k not in {"raw_refs", "query_id", "artifact_hash", "query_hash"}
        },
        "node_uuids": nodes,
        "edge_ids": [e["event_id"] for e in edges],
        "entities": [env.adapter.node(n, visible).model_dump() for n in nodes],
        **({"events": edges} if edges else {}),
        "page": {
            "query_id": digest([raw["record_id"], "members"]),
            "offset": offset,
            "limit": limit,
            "unit": "events_then_isolated_entities" if raw["edge_ids"] else "entities",
            "total": total,
            "start": offset + 1 if offset < total else 0,
            "end": min(offset + limit, total),
            "next_offset": next_offset,
            "next_page_token": (
                env._page_token(
                    {"record_ids": [raw["record_id"]]}, next_offset, "read_records"
                )
                if next_offset is not None
                else None
            ),
        },
    }
