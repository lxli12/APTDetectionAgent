"""具体工具执行器；查询使用 Environment 注入的已释放数据与服务。"""

from detectors.inference import compare_reference
from env.schemas import EvidenceCard, evidence_view
from env.tools.feedback import ContractError, PublicValidationError
from storage import digest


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


def query_knowledge(env, call, call_id):
    a = dict(call.arguments)
    name = call.tool_name
    if env.knowledge_service is None:
        raise FileNotFoundError("frozen knowledge service unavailable")
    if (
        name == "search_attack_knowledge"
        and not set(a.get("evidence_refs", [])) <= env.evidence.keys()
    ):
        raise ContractError("unknown_knowledge_evidence_basis")
    response = env.knowledge_service.execute(name, a, call_id)
    return (
        {
            "knowledge_cards": response["knowledge_cards"],
            "relations": response.get("relations", []),
            "relations_truncated": response.get("relations_truncated", False),
        },
        response["page"],
        [],
        [],
    )


def fetch_knowledge(env, call, call_id):
    a = dict(call.arguments)
    page = {"next_page_token": None, "truncated": False}
    return (
        {
            "knowledge_cards": [
                env.knowledge[k].model_dump() for k in a["knowledge_ids"]
            ]
        },
        page,
        [],
        [],
    )


def read_records(env, call, call_id):
    a = dict(call.arguments)
    offset = env._page_token(a)
    limit = env.task.tool_limits["read_records"]["limit"]
    cards = []
    more = False
    for key in a["record_ids"]:
        card = env.evidence.get(key) or env.anomalies.get(key)
        if card is None:
            raise PublicValidationError(
                "unknown_retrieval_record: use existing record IDs and the returned page token"
            )
        raw = card.model_dump()
        if "evidence_id" in raw and offset:
            observation = raw["observation"]
            members = observation.get(
                "neighbors", observation.get("edges") or observation.get("nodes", [])
            )
            if offset >= len(members):
                continue
        view = (
            anomaly_view(env, raw, offset, limit)
            if "anomaly_id" in raw
            else evidence_view(raw, offset, limit)
        )
        if offset and not view.get("node_uuids") and not view.get("edge_ids"):
            continue
        more |= view.get("page", {}).get("next_offset") is not None
        cards.append(view)
    return (
        {"cards": cards},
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
    return payload, {"next_page_token": token, "truncated": bool(token)}, [], []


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
    visible = env.replay.visible
    page = {"next_page_token": None, "truncated": False}
    tr = a["time_range"]
    offset = env._page_token(a)
    cards = env.detectors.query(
        a["detector_id"],
        tr["start"],
        tr["end"],
        visible,
        call_id,
        limit=None if a.get("entity_types") else offset + a["top_k"] + 1,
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
    selected = cards[offset : offset + a["top_k"]]
    if offset + len(selected) < len(cards):
        page = {
            "next_page_token": env._page_token(a, offset + len(selected)),
            "truncated": True,
        }
    selected = [env.anomalies.get(c.anomaly_id, c) for c in selected]
    views = []
    for card in selected:
        view = anomaly_view(
            env, card.model_dump(), 0, env.task.tool_limits["read_records"]["limit"]
        )
        views.append(view)
    processing = (
        env.detector_window_timings[-1].get("processing", {}).get(a["detector_id"], {})
    )
    return (
        {
            "anomalies": views,
            "processing": processing,
        },
        page,
        [],
        selected,
    )


def anomaly_view(env, raw, offset, limit):
    if type(offset) is not int or type(limit) is not int or offset < 0 or limit < 1:
        raise ContractError("invalid_card_page")
    visible = env.replay.visible
    if raw["edge_ids"]:
        edges = [
            env.adapter.edge(e, visible).model_dump()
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
        "edge_ids": [e["edge_id"] for e in edges],
        "entities": [env.adapter.node(n, visible).model_dump() for n in nodes],
        **({"events": edges} if edges else {}),
        "page": {
            "offset": offset,
            "limit": limit,
            "unit": "events_then_isolated_entities" if raw["edge_ids"] else "entities",
            "next_offset": next_offset,
            "next_page_token": (
                env._page_token({"record_ids": [raw["anomaly_id"]]}, next_offset)
                if next_offset is not None
                else None
            ),
        },
    }


def compare_normal_profile(env, call, call_id):
    a = dict(call.arguments)
    name = call.tool_name
    visible = env.replay.visible
    page = {"next_page_token": None, "truncated": False}

    node = env.adapter.node(a["node_uuid"], visible)
    interval = env.profiles.get("interval_ns", env.task.interval_ns)
    end = a.get("time_range", {}).get("end", visible.event_ns)
    start = a.get("time_range", {}).get("start", max(env.task.start_ns, end - interval))
    limit = a.get("limit", env.task.tool_limits[name]["limit"])
    found = env.adapter.query(
        visible,
        start,
        end,
        {node.node_uuid},
        direction="forward",
        limit=limit + 1,
    )
    rows = found[:limit]
    truncated = len(found) > limit
    if truncated:
        page = {"next_page_token": None, "truncated": True}
    coverage = {
        "start_ns": start,
        "end_ns": end,
        "direction": "outgoing",
        "current_sampling": "trailing interval visible prefix",
        "reference_sampling": "fixed interval active entity windows",
        "reference_interval_ns": interval,
        "returned_edges": len(rows),
        "edge_limit": limit,
        "truncated": truncated,
        "partial_window": end - start < interval,
    }
    payload = {
        **compare_reference(rows, env.profiles, a["feature_set"], coverage),
        "node_uuids": sorted({node.node_uuid} | {e.dst_uuid for e in rows}),
        "edge_ids": [e.edge_id for e in rows],
        "observed_event_count": len(rows),
    }

    return _evidence_result(env, call, call_id, payload, page, rows)


def search_observed_entities(env, call, call_id):
    a = dict(call.arguments)
    visible = env.replay.visible
    page = {"next_page_token": None, "truncated": False}
    tr = a["time_range"]
    nodes = []
    for uuid in sorted(env.observed_nodes):
        node = env.adapter.node(uuid, visible)
        if str(node.attributes.get(a["attribute_name"])) == a[
            "attribute_value"
        ] and env.adapter.query(visible, tr["start"], tr["end"], {uuid}, limit=1):
            nodes.append(node)
    offset = env._page_token(a)
    more = offset + a["limit"] < len(nodes)
    nodes = nodes[offset : offset + a["limit"]]
    if more:
        page = {
            "next_page_token": env._page_token(a, offset + len(nodes)),
            "truncated": True,
        }
    rows = []
    payload = {
        "nodes": [n.model_dump() for n in nodes],
        "node_uuids": [n.node_uuid for n in nodes],
        "edge_ids": [],
    }

    return _evidence_result(env, call, call_id, payload, page, rows)


def query_graph(env, call, call_id):
    a = dict(call.arguments)
    name = call.tool_name
    visible = env.replay.visible
    page = {"next_page_token": None, "truncated": False}
    operation = a.get("operation")
    if operation == "entities":
        node = env.adapter.node(a["node_uuid"], visible)
        return _evidence_result(
            env,
            call,
            call_id,
            {
                "nodes": [node.model_dump()],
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
        chosen = requested[offset : offset + a["sample_size"]]
        rows = [env.adapter.edge(key, visible) for key in chosen]
        if offset + len(chosen) < len(requested):
            page = {
                "next_page_token": env._page_token(a, offset + len(chosen)),
                "truncated": True,
            }
        if any(e is None or not tr["start"] <= e.event_ns < tr["end"] for e in rows):
            raise ContractError("event_outside_visible_query_range")
        nodes = sorted({n for e in rows for n in (e.src_uuid, e.dst_uuid)})
        return _evidence_result(
            env,
            call,
            call_id,
            {
                "nodes": [env.adapter.node(n, visible).model_dump() for n in nodes],
                "edges": [e.model_dump() for e in rows],
                "node_uuids": nodes,
                "edge_ids": [e.edge_id for e in rows],
            },
            page,
            rows,
        )
    if operation == "neighbors":
        events_per_read = env.task.tool_execution.neighbor_query_events_per_read
        example_limit = env.task.tool_execution.neighbor_event_example_limit
        groups = {}
        after = None
        while True:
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
        offset = env._page_token(a)
        keys = sorted(groups)[offset : offset + a["limit"]]
        more = offset + len(keys) < len(groups)
        page = {
            "unit": "neighbors",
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
                "nodes": [env.adapter.node(n, visible).model_dump() for n in nodes],
                "edges": [e.model_dump() for e in rows],
                "query_range": tr,
            },
            page,
            rows,
        )
    offset = env._page_token(a)
    limit = a["sample_size"] if name == "read_audit_events" else a["limit"]
    seed = a.get("node_uuid")
    after = None
    if offset:
        if not isinstance(offset, int):
            raise ContractError("invalid_page_token")
        key = (
            name,
            digest({k: v for k, v in a.items() if k != "page_token"}),
            env.replay.sequence,
            offset,
        )
        if key not in env.page_keys:
            raise ContractError("invalid_page_token")
        after = env.page_keys[key]
    rows = []
    scan_after = after
    while len(rows) <= limit:
        batch = env.adapter.query(
            visible,
            tr["start"],
            tr["end"],
            {seed} if seed else None,
            {"outgoing": "forward", "incoming": "backward"}.get(
                a.get("direction"), "both"
            ),
            a.get("relation_types", ()),
            scan_after,
            limit + 1,
        )
        if not batch:
            break
        rows.extend(
            e
            for e in batch
            if not a.get("node_types")
            or any(
                env.adapter.node(n, visible).node_type in a["node_types"]
                for n in (e.src_uuid, e.dst_uuid)
            )
        )
        scan_after = (batch[-1].event_ns, batch[-1].edge_id)
        if len(batch) < limit + 1:
            break
    more = len(rows) > limit
    rows = rows[:limit]
    nodes = sorted(
        {n for e in rows for n in (e.src_uuid, e.dst_uuid)}
        | ({seed} if seed else set())
    )
    cursor_rows = rows
    if more:
        page = {"next_page_token": None, "truncated": True}
    if more and cursor_rows:
        next_offset = offset + len(cursor_rows)
        key = (
            name,
            digest({k: v for k, v in a.items() if k != "page_token"}),
            env.replay.sequence,
            next_offset,
        )
        env.page_keys[key] = (
            cursor_rows[-1].event_ns,
            cursor_rows[-1].edge_id,
        )
        page = {"next_page_token": env._page_token(a, next_offset), "truncated": True}
    node_views = [env.adapter.node(n, visible).model_dump() for n in nodes]
    payload = {
        "nodes": node_views,
        "edges": [e.model_dump() for e in rows],
        "node_uuids": nodes,
        "edge_ids": [e.edge_id for e in rows],
    }

    return _evidence_result(env, call, call_id, payload, page, rows)


def _evidence_result(env, call, call_id, payload, page, rows):
    a = dict(call.arguments)
    name = call.tool_name
    visible = env.replay.visible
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
        evidence_id=card_id,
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
    return {"evidence": [card.model_dump()]}, page, [card], []


# 知识实现留存，运行入口不注册。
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
