"""具体工具执行器；查询使用 Environment 注入的已释放数据与服务。"""


import base64
import copy
import json

from apt_detection_agent.detectors.inference import compare_reference
from apt_detection_agent.environment.schemas import EvidenceCard, evidence_view, event_view
from apt_detection_agent.environment.tools.feedback import ContractError, PublicValidationError
from storage import digest


def query_state(env, arguments):
    token = env._page_token(arguments, 0)
    return env.page_queries[json.loads(base64.urlsafe_b64decode(token))["identity"]]


def result_page(env, arguments, total, offset, count, unit):
    end = offset + count
    identity = json.loads(base64.urlsafe_b64decode(env._page_token(arguments, offset)))[
        "identity"
    ]
    return {
        "query_id": identity,
        "unit": unit,
        "total": total,
        "start": offset + 1 if count else 0,
        "end": end,
        "next_page_token": env._page_token(arguments, end) if end < total else None,
        "truncated": end < total,
    }


def advance_time(env, call, call_id):
    page = {"next_page_token": None, "truncated": False}
    env.pending_advance = True
    return (
        {
            "window": env.manifest,
            "advance_pending": True,
            "detector_processing": (
                env.detector_window_timings[-1].get("processing", {})
                if env.manifest
                else {}
            ),
        },
        page,
        [],
        [],
    )


def read_records(env, call, call_id):
    a = dict(call.arguments)
    offset = env._page_token(a)
    limit = env.task.tool_limits["read_records"]["record_members_per_page"]
    cards = []
    more = False
    for key in a["record_ids"]:
        card = env.evidence.get(key) or env.anomalies.get(key)
        if card is None:
            raise PublicValidationError(
                "unknown_retrieval_record: use existing record IDs and the returned page token"
            )
        raw = card.model_dump()
        if raw["kind"] == "evidence" and offset:
            observation = raw["observation"]
            members = observation.get(
                "neighbors",
                observation.get("events") or observation.get("entities", []),
            )
            if offset >= len(members):
                continue
        view = (
            anomaly_view(env, raw, offset, limit)
            if raw["kind"] == "anomaly"
            else evidence_view(raw, offset, limit)
        )
        if offset and not view.get("node_uuids") and not view.get("edge_ids"):
            continue
        more |= view.get("page", {}).get("next_offset") is not None
        cards.append(view)
    return (
        {"records": cards},
        {
            "next_page_token": env._page_token(a, offset + limit) if more else None,
            "truncated": more,
        },
        [],
        [],
    )


def read_memory(env, call, call_id):
    if env.memory_reader is None:
        raise PublicValidationError(
            "memory_reader_unavailable: use existing record IDs and the returned page token"
        )
    payload = env.memory_reader(call.arguments)
    token = payload.pop("next_page_token", None)
    page = payload.pop("page", {})
    return payload, {**page, "next_page_token": token, "truncated": bool(token)}, [], []


def memory_receipt(env, call, call_id):
    # Agent负责事务；工具进程只记录同名操作的预算和回执。
    return (
        {
            "operation": call.arguments["operation"],
            "case_id": call.arguments.get("case_id"),
        },
        {"next_page_token": None, "truncated": False},
        [],
        [],
    )


def query_detector(env, call, call_id):
    a = dict(call.arguments)
    visible = env.query_visible
    page = {"next_page_token": None, "truncated": False}
    tr = a["time_range"]
    offset = env._page_token(a)
    cards, total = env.detectors.query(
        a["detector_id"],
        tr["start"],
        tr["end"],
        visible,
        call_id,
        limit=(
            None if a.get("entity_types") else offset + a["anomaly_cards_per_page"] + 1
        ),
        include_total=True,
    )
    if a.get("entity_types"):
        cards = [
            c
            for c in cards
            if any(
                env.adapter.node(n, visible).node_type in a["entity_types"]
                for n in c.node_uuids
            )
        ]
        total = len(cards)
    selected = cards[offset : offset + a["anomaly_cards_per_page"]]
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
    if type(offset) is not int or type(limit) is not int or offset < 0 or limit < 1:
        raise ContractError("invalid_card_page")
    visible = env.query_visible
    if raw["edge_ids"]:
        edges = [
            event_view(env.adapter.edge(e, visible))
            for e in raw["edge_ids"][offset : offset + limit]
        ]
        nodes = sorted({n for e in edges for n in (e["src_uuid"], e["dst_uuid"])})
        # 孤立成员接在事件后分页；不截掉本页事件端点。
        endpoints = set()
        for key in raw["edge_ids"]:
            event = env.adapter.edge(key, visible)
            endpoints.update((event.src_uuid, event.dst_uuid))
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


def compare_normal_profile(env, call, call_id):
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
    return _evidence_result(env, call, call_id, payload, page, rows)


def search_observed_entities(env, call, call_id):
    a = dict(call.arguments)
    visible = env.query_visible
    page = {"next_page_token": None, "truncated": False}
    tr = a["time_range"]
    saved = query_state(env, a)
    if "entity_ids" not in saved:
        saved["entity_ids"] = []
        for uuid in sorted(env.observed_nodes):
            node = env.adapter.node(uuid, visible)
            if str(node.attributes.get(a["attribute_name"])) == a[
                "attribute_value"
            ] and env.adapter.query(visible, tr["start"], tr["end"], {uuid}, limit=1):
                saved["entity_ids"].append(uuid)
    offset = env._page_token(a)
    ids = saved["entity_ids"][offset : offset + a["matched_entities_per_page"]]
    nodes = [env.adapter.node(uuid, visible) for uuid in ids]
    page = result_page(env, a, len(saved["entity_ids"]), offset, len(nodes), "entities")
    rows = []
    payload = {
        "entities": [n.model_dump() for n in nodes],
        "node_uuids": [n.node_uuid for n in nodes],
        "edge_ids": [],
    }

    return _evidence_result(env, call, call_id, payload, page, rows)


def query_graph(env, call, call_id):
    a = dict(call.arguments)
    name = call.tool_name
    visible = env.query_visible
    page = {"next_page_token": None, "truncated": False}
    operation = a.get("operation")
    if operation == "entities":
        node = env.adapter.node(a["node_uuid"], visible)
        return _evidence_result(
            env,
            call,
            call_id,
            {
                "entities": [node.model_dump()],
                "node_uuids": [node.node_uuid],
                "edge_ids": [],
            },
            page,
            [],
        )
    tr = a["time_range"]
    if name == "read_audit_events" and a.get("event_ids"):
        requested = a["event_ids"]
        offset = env._page_token(a)
        chosen = requested[offset : offset + a["audit_events_per_page"]]
        rows = [env.adapter.edge(key, visible) for key in chosen]
        page = result_page(env, a, len(requested), offset, len(chosen), "events")
        if any(e is None or not tr["start"] <= e.event_ns < tr["end"] for e in rows):
            raise ContractError("event_outside_visible_query_range")
        nodes = sorted({n for e in rows for n in (e.src_uuid, e.dst_uuid)})
        return _evidence_result(
            env,
            call,
            call_id,
            {
                "entities": [env.adapter.node(n, visible).model_dump() for n in nodes],
                "events": [event_view(e) for e in rows],
                "node_uuids": nodes,
                "edge_ids": [e.edge_id for e in rows],
            },
            page,
            rows,
        )
    if operation == "neighbors":
        saved = query_state(env, a)
        events_per_read = env.task.tool_execution.neighbor_query_events_per_read
        example_limit = env.task.tool_execution.neighbor_event_example_limit
        groups = {}
        after = None
        while "neighbor_groups" not in saved:
            batch = env.adapter.query(
                visible,
                tr["start"],
                tr["end"],
                {a["node_uuid"]},
                {"outgoing": "forward", "incoming": "backward"}.get(
                    a.get("direction"), "both"
                ),
                a.get("relation_types", ()),
                after,
                events_per_read,
            )
            if not batch:
                break
            for edge in batch:
                neighbor = (
                    edge.dst_uuid if edge.src_uuid == a["node_uuid"] else edge.src_uuid
                )
                group = groups.setdefault(
                    neighbor,
                    {
                        "entity": env.adapter.node(neighbor, visible).model_dump(),
                        "relations": {},
                        "first_seen": edge.event_ns,
                        "last_seen": edge.event_ns,
                        "events": [],
                    },
                )
                group["relations"][edge.relation] = (
                    group["relations"].get(edge.relation, 0) + 1
                )
                group["first_seen"] = min(group["first_seen"], edge.event_ns)
                group["last_seen"] = max(group["last_seen"], edge.event_ns)
                if len(group["events"]) < example_limit:
                    group["events"].append(edge)
            after = (batch[-1].event_ns, batch[-1].edge_id)
            if len(batch) < events_per_read:
                break
        if "neighbor_groups" not in saved:
            saved["neighbor_groups"] = {
                key: {**group, "events": [edge.edge_id for edge in group["events"]]}
                for key, group in groups.items()
            }
        else:
            groups = {
                key: {
                    **group,
                    "events": [
                        env.adapter.edge(eid, visible) for eid in group["events"]
                    ],
                }
                for key, group in saved["neighbor_groups"].items()
            }
        offset = env._page_token(a)
        keys = sorted(groups)[offset : offset + a["neighbors_per_page"]]
        more = offset + len(keys) < len(groups)
        page = {
            "unit": "neighbors",
            "total": len(groups),
            "start": offset + 1 if keys else 0,
            "end": offset + len(keys),
            "next_page_token": env._page_token(a, offset + len(keys)) if more else None,
            "truncated": more,
        }
        rows = [e for key in keys for e in groups[key]["events"]]
        neighbors = [
            {
                **{k: v for k, v in groups[key].items() if k != "events"},
                "event_ids": [e.edge_id for e in groups[key]["events"]],
            }
            for key in keys
        ]
        nodes = sorted(set(keys) | {a["node_uuid"]})
        return _evidence_result(
            env,
            call,
            call_id,
            {
                "neighbors": neighbors,
                "node_uuids": nodes,
                "edge_ids": [e.edge_id for e in rows],
                "entities": [env.adapter.node(n, visible).model_dump() for n in nodes],
                "events": [event_view(e) for e in rows],
                "query_range": tr,
            },
            page,
            rows,
        )
    offset = env._page_token(a)
    limit = (
        a["audit_events_per_page"]
        if name == "read_audit_events"
        else a["entity_events_per_page"]
    )
    node = a.get("node_uuid")
    filters = {
        "seeds": {node} if node else None,
        "direction": {"outgoing": "forward", "incoming": "backward"}.get(a.get("direction"), "both"),
        "relations": a.get("relation_types", ()),
        "node_types": a.get("node_types", ()),
    }
    for field in ("dst_addr", "exclude_dst_ports"):
        if field in a:
            filters[field] = a[field]
    saved = query_state(env, a)
    if "total" not in saved:
        saved["total"] = env.adapter.count_events(visible, tr["start"], tr["end"], **filters)
    after = None
    if offset:
        if not isinstance(offset, int):
            raise ContractError("invalid_page_token")
        key = (
            name,
            digest({k: v for k, v in a.items() if k != "page_token"}),
            env.query_sequence,
            offset,
        )
        if key not in env.page_keys:
            raise ContractError("invalid_page_token")
        after = env.page_keys[key]
    rows = env.adapter.query(
        visible, tr["start"], tr["end"], after=after, limit=limit, **filters
    )
    more = offset + min(len(rows), limit) < saved["total"]
    rows = rows[:limit]
    nodes = sorted(
        {n for e in rows for n in (e.src_uuid, e.dst_uuid)}
        | ({node} if node else set())
    )
    cursor_rows = rows
    if more:
        page = {"next_page_token": None, "truncated": True}
    if more and cursor_rows:
        next_offset = offset + len(cursor_rows)
        key = (
            name,
            digest({k: v for k, v in a.items() if k != "page_token"}),
            env.query_sequence,
            next_offset,
        )
        env.page_keys[key] = (
            cursor_rows[-1].event_ns,
            cursor_rows[-1].edge_id,
        )
        page = {"next_page_token": env._page_token(a, next_offset), "truncated": True}
    page = result_page(env, a, saved["total"], offset, len(rows), "events")
    node_views = [env.adapter.node(n, visible).model_dump() for n in nodes]
    payload = {
        "entities": node_views,
        "events": [event_view(e) for e in rows],
        "node_uuids": nodes,
        "edge_ids": [e.edge_id for e in rows],
    }

    return _evidence_result(env, call, call_id, payload, page, rows)


def _evidence_result(env, call, call_id, payload, page, rows):
    a = dict(call.arguments)
    name = call.tool_name
    visible = env.query_visible
    tr = a.get("time_range")
    if tr:
        skipped = env.replay.calendar.gaps(tr["start"], tr["end"])
        if skipped:
            page = {**page, "excluded_intervals": skipped}
    event_times = [e.event_ns for e in rows]
    body = {
        "visible_until_exclusive": visible.event_ns,
        "tool": name,
        "args": {k: v for k, v in a.items() if k != "page_token"},
        "payload": payload,
        "page": {"truncated": page["truncated"]},
    }
    card_id = "EV-" + digest(body)[7:27]
    card = env.evidence.get(card_id) or EvidenceCard(
        record_id=card_id,
        query_id="QRY-" + digest(body)[7:27],
        produced_by_call_id=call_id,
        event_time_min=min(event_times, default=None),
        event_time_max=max(event_times, default=None),
        visible_until_exclusive=visible.event_ns,
        source=name,
        node_uuids=payload["node_uuids"],
        edge_ids=payload["edge_ids"],
        observation=payload,
        raw_refs=payload["node_uuids"] + payload["edge_ids"],
        coverage=page,
        data_quality=(
            "comparison_incomplete"
            if name == "compare_normal_profile"
            and any(
                not row["comparison_complete"] for row in payload["reference"].values()
            )
            else (
                "source_selection_gap"
                if page.get("excluded_intervals")
                else "truncated" if page["truncated"] else "complete"
            )
        ),
    )
    return {"records": [card.model_dump()]}, page, [card], []


# 模型工具与实际执行入口使用同一名称。
DEFAULT_EXECUTORS = {
    "advance_time": advance_time,
    "query_detector": query_detector,
    "read_records": read_records,
    "read_memory": read_memory,
    "compare_normal_profile": compare_normal_profile,
    "search_observed_entities": search_observed_entities,
    "read_audit_events": query_graph,
    "query_entity_events": query_graph,
    "manage_case": memory_receipt,
    "update_investigation": memory_receipt,
    "manage_alert": memory_receipt,
}
