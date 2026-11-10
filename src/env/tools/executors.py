"""具体工具执行器；查询使用 Environment 注入的已释放数据与服务。"""

from detectors.inference import compare_reference
from env.schemas import EvidenceCard, card_view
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


def fetch_records(env, call, call_id):
    a = dict(call.arguments)
    offset = env._cursor(a)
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
        total = (
            max(len(raw.get("node_uuids", [])), len(raw.get("edge_ids", [])))
            if "anomaly_id" in raw
            else len(raw.get("observation", {}).get("edges", []))
        )
        if offset and offset >= total:
            continue
        view = card_view(raw, offset, limit)
        if "anomaly_id" in raw:
            view["entities"] = [
                env.adapter.node(n, env.replay.visible).model_dump()
                for n in view.get("node_uuids", [])
            ]
            view["events"] = [
                env.adapter.edge(e, env.replay.visible).model_dump()
                for e in view.get("edge_ids", [])
            ]
        more |= view.get("page", {}).get("next_offset") is not None
        cards.append(view)
    return (
        {"cards": cards},
        {
            "next_page_token": env._cursor(a, offset + limit) if more else None,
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
    return (
        env.memory_reader(call.arguments),
        {"next_page_token": None, "truncated": False},
        [],
        [],
    )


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
    offset = env._cursor(a)
    cards = env.detectors.query(
        a["detector_id"],
        tr["start"],
        tr["end"],
        visible,
        None,
        call_id,
        target_refs=a.get("target_refs"),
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
    if a.get("target_refs"):
        cards = [c for c in cards if set(c.node_uuids) & set(a["target_refs"])]
    selected = cards[offset : offset + a["top_k"]]
    if offset + len(selected) < len(cards):
        page = {
            "next_page_token": env._cursor(a, offset + len(selected)),
            "truncated": True,
        }
    selected = [env.anomalies.get(c.anomaly_id, c) for c in selected]
    views = []
    for card in selected:
        view = card_view(
            card.model_dump(), limit=env.task.tool_limits["read_records"]["limit"]
        )
        view["entities"] = [
            env.adapter.node(n, visible).model_dump()
            for n in view.get("node_uuids", [])
        ]
        if view.get("page", {}).get("next_offset") is not None:
            view["page"]["next_page_token"] = env._cursor(
                {"record_ids": [card.anomaly_id]}, view["page"]["next_offset"]
            )
        view["events"] = [
            env.adapter.edge(e, visible).model_dump() for e in view.get("edge_ids", [])
        ]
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


def search_entities(env, call, call_id):
    a = dict(call.arguments)
    visible = env.replay.visible
    page = {"next_page_token": None, "truncated": False}
    tr = a["time_range"]
    nodes = []
    for uuid in sorted(set(a.get("target_refs", env.observed_nodes))):
        node = env.adapter.node(uuid, visible)
        if str(node.attributes.get(a["attribute_name"])) == a[
            "attribute_value"
        ] and env.adapter.query(visible, tr["start"], tr["end"], {uuid}, limit=1):
            nodes.append(node)
    offset = env._cursor(a)
    more = offset + a["limit"] < len(nodes)
    nodes = nodes[offset : offset + a["limit"]]
    if more:
        page = {
            "next_page_token": env._cursor(a, offset + len(nodes)),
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
        offset = env._cursor(a)
        chosen = requested[offset : offset + a["sample_size"]]
        rows = [env.adapter.edge(key, visible) for key in chosen]
        if offset + len(chosen) < len(requested):
            page = {
                "next_page_token": env._cursor(a, offset + len(chosen)),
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
    offset = env._cursor(a)
    limit = a.get(
        "edge_limit",
        a.get(
            "limit",
            a.get("sample_size", env.task.tool_limits[name].get("limit")),
        ),
    )
    seed = a.get("seed_uuid", a.get("node_uuid"))
    after = None
    if offset:
        if not isinstance(offset, int):
            raise ContractError("invalid_cursor")
        key = (
            name,
            digest({k: v for k, v in a.items() if k != "page_token"}),
            env.replay.sequence,
            offset,
        )
        if key not in env.page_keys:
            raise ContractError("unknown_cursor")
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
        page = {"next_page_token": env._cursor(a, next_offset), "truncated": True}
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
        basis_refs=call.basis_refs,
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
    "read_records": fetch_records,
    "read_memory": read_memory,
    "compare_normal_profile": compare_normal_profile,
    "search_observed_entities": search_entities,
    "read_audit_events": query_graph,
    "query_entity_events": query_graph,
    "manage_case": memory_receipt,
    "update_investigation": memory_receipt,
    "manage_alert": memory_receipt,
}
