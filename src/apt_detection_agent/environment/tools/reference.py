"""对整个可见查询范围一次统计，并对照冻结的正常活动参考。"""

from .graph import evidence_result
from .interface import query_state

from apt_detection_agent.detectors.inference import compare_reference


def compare_normal_profile(env, call, call_id):
    """复用完整出向统计，时间范围或参考不足时仍明确报告不可比较。"""
    a = dict(call.arguments)
    node = env.adapter.node(a["node_uuid"], env.query_visible)
    tr = a["time_range"]
    saved = query_state(env, a)
    if "profile" not in saved:
        saved["profile"] = env.adapter.outgoing_profile(env.query_visible, tr, node.node_uuid)
    aggregate = saved["profile"]
    count = sum(aggregate["relation_counts"].values())
    profile = env.profiles.get("profile", {})
    normal_total = max(1, profile.get("total", 0))
    measured = {
        "event_count": count,
        "fanout": len(aggregate["destination_counts"]),
        "rarity": sum(n * (1 - profile.get("relation_counts", {}).get(r, 0) / normal_total) for r, n in aggregate["relation_counts"].items()) / count if count and profile else None,
        "destination_novelty": sum(n for peer, n in aggregate["destination_counts"].items() if peer not in profile.get("destination_counts", {})) / count if count and profile else None,
    }
    interval = env.profiles.get("interval_ns", env.task.interval_ns)
    coverage = {
        "start_ns": tr["start"],
        "end_ns": tr["end"],
        "direction": "outgoing",
        "reference_interval_ns": interval,
        "processed_events": count,
        "total_events": count,
        "truncated": False,
        "partial_window": tr["end"] - tr["start"] != interval,
    }
    payload = {
        **compare_reference([], env.profiles, a["feature_set"], coverage, measured=measured),
        "entities": [node.model_dump()],
        "node_uuids": [node.node_uuid],
        "edge_ids": [],
    }
    page = {"next_page_token": None, "truncated": False}
    times = [] if aggregate["first_seen"] is None else [aggregate["first_seen"], aggregate["last_seen"]]
    return evidence_result(env, call, call_id, payload, page, [], event_times=times)
