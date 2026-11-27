"""对照冻结的正常活动参考。"""

import copy

from .feedback import ContractError
from .graph import evidence_result
from .interface import query_state, result_page

from apt_detection_agent.detectors.inference import compare_reference


def compare_normal_profile(env, call, call_id):
    """按稳定分页累计当前活动，与冻结正常参考比较；重读同页不重复累加。"""
    a = dict(call.arguments)
    visible = env.query_visible
    node = env.adapter.node(a["node_uuid"], visible)
    tr = a["time_range"]
    start, end = tr["start"], tr["end"]
    limit = a["profile_event_read_limit"]
    offset = env._page_token(a)
    saved = query_state(env, a)
    if "total" not in saved:
        saved["total"] = env.adapter.count_events(
            visible, start, end, {node.node_uuid}, "forward"
        )
        saved["aggregates"] = {
            "0": {
                "count": 0,
                "destinations": [],
                "rarity_sum": 0.0,
                "novel_count": 0,
                "after": None,
            }
        }
    if str(offset) not in saved["aggregates"]:
        raise ContractError("invalid_page_token")
    prior = saved["aggregates"][str(offset)]
    rows = env.adapter.query(
        visible,
        start,
        end,
        {node.node_uuid},
        "forward",
        after=tuple(prior["after"]) if prior["after"] else None,
        limit=limit,
    )
    # 从当前页起点的累计状态派生；重复同一页不会再次累加。
    aggregate = copy.deepcopy(prior)
    profile = env.profiles.get("profile", {})
    normal_total = max(1, profile.get("total", 0))
    aggregate["count"] += len(rows)
    aggregate["destinations"] = sorted(
        set(prior["destinations"]) | {e.dst_uuid for e in rows}
    )
    aggregate["rarity_sum"] += sum(
        1 - profile.get("relation_counts", {}).get(e.relation, 0) / normal_total
        for e in rows
    )
    aggregate["novel_count"] += sum(
        e.dst_uuid not in profile.get("destination_counts", {}) for e in rows
    )
    if rows:
        aggregate["after"] = [rows[-1].event_ns, rows[-1].edge_id]
    count = aggregate["count"]
    saved["aggregates"][str(offset + len(rows))] = aggregate
    page = result_page(env, a, saved["total"], offset, len(rows), "events")
    interval = env.profiles.get("interval_ns", env.task.interval_ns)
    coverage = {
        "start_ns": start,
        "end_ns": end,
        "direction": "outgoing",
        "reference_interval_ns": interval,
        "processed_events": count,
        "total_events": saved["total"],
        "truncated": page["truncated"],
        "partial_window": end - start != interval,
    }
    measured = {
        "event_count": count,
        "fanout": len(aggregate["destinations"]),
        "rarity": aggregate["rarity_sum"] / count if count and profile else None,
        "destination_novelty": (
            aggregate["novel_count"] / count if count and profile else None
        ),
    }
    payload = {
        **compare_reference(
            rows, env.profiles, a["feature_set"], coverage, measured=measured
        ),
        "node_uuids": sorted({node.node_uuid} | {e.dst_uuid for e in rows}),
        "edge_ids": [e.edge_id for e in rows],
    }
    return evidence_result(env, call, call_id, payload, page, rows)
