"""具体工具执行器；查询使用 Environment 注入的已释放数据与服务。"""

from detectors.inference import compare_reference
from env.schemas import EvidenceCard, card_view
from env.tools.feedback import ContractError
from storage import digest


def advance_time(env, call, call_id):
    page = {"cursor": None, "truncated": False}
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


def describe_detector(env, call, call_id):
    a = call.arguments
    page = {"cursor": None, "truncated": False}
    return (
        {
            "capability": next(
                t
                for t in env.detectors.capabilities()
                if t["template_id"] == a["template_id"]
            )
        },
        page,
        [],
        [],
    )


def query_knowledge(env, call, call_id):
    a = call.arguments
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
    a = call.arguments
    page = {"cursor": None, "truncated": False}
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
    a = call.arguments
    name = call.tool_name
    page = {"cursor": None, "truncated": False}
    if name == "fetch_evidence":
        cards = [env.evidence[x] for x in a["evidence_ids"]]
    elif name == "fetch_anomalies":
        cards = [env.anomalies[x] for x in a["anomaly_ids"]]
    else:
        if env.memory_reader is None:
            raise ValueError("memory reader unavailable")
        return {"case": env.memory_reader(a["case_id"])}, page, [], []
    return (
        {
            "cards": [
                (
                    card_view(
                        c.model_dump(),
                        a.get("offset", 0),
                        a.get("limit", env.task.tool_limits[name]["limit"]),
                    )
                )
                for c in cards
            ],
        },
        page,
        [],
        [],
    )


def query_detector(env, call, call_id):
    a = call.arguments
    name = call.tool_name
    visible = env.replay.visible
    page = {"cursor": None, "truncated": False}
    if name == "scan_statistical_anomalies":
        if a["profile_id"] != "statistical_profile":
            raise ContractError("unknown_profile")
        a = {**a, "detector_id": "statistical_profile"}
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
            "cursor": env._cursor(a, offset + len(selected)),
            "truncated": True,
        }
    selected = [env.anomalies.get(c.anomaly_id, c) for c in selected]
    processing = (
        env.detector_window_timings[-1].get("processing", {}).get(a["detector_id"], {})
    )
    return (
        {
            "anomalies": [
                card_view(
                    c.model_dump(),
                    limit=env.task.tool_limits["fetch_anomalies"]["limit"],
                )
                for c in selected
            ],
            "processing": processing,
        },
        page,
        [],
        selected,
    )


def compare_normal_profile(env, call, call_id):
    a = call.arguments
    name = call.tool_name
    visible = env.replay.visible
    page = {"cursor": None, "truncated": False}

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
        page = {"cursor": None, "truncated": True}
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
    a = call.arguments
    visible = env.replay.visible
    page = {"cursor": None, "truncated": False}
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
            "cursor": env._cursor(a, offset + len(nodes)),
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
    a = call.arguments
    name = call.tool_name
    visible = env.replay.visible
    page = {"cursor": None, "truncated": False}
    tr = a["time_range"]
    if name == "inspect_entity":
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
    if name == "sample_background" and a.get("event_ids"):
        requested = a["event_ids"]
        if a.get("cursor") or a.get("node_types") or len(requested) > a["sample_size"]:
            raise ContractError("exact_event_lookup_parameters")
        rows = [env.adapter.edge(key, visible) for key in requested]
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
            digest({k: v for k, v in a.items() if k != "cursor"}),
            env.replay.sequence,
            offset,
        )
        if key not in env.page_keys:
            raise ContractError("unknown_cursor")
        after = env.page_keys[key]
    rows = env.adapter.query(
        visible,
        tr["start"],
        tr["end"],
        {seed} if seed else None,
        a.get("direction", "both"),
        a.get("relation_types", ()),
        after,
        limit + 1,
    )
    more = len(rows) > limit
    rows = rows[:limit]
    scanned_rows = rows
    if name == "sample_background" and a.get("node_types"):
        rows = [
            e
            for e in rows
            if any(
                env.adapter.node(n, visible).node_type in a["node_types"]
                for n in (e.src_uuid, e.dst_uuid)
            )
        ]
    nodes = sorted(
        {n for e in rows for n in (e.src_uuid, e.dst_uuid)}
        | ({seed} if seed else set())
    )
    if name == "trace_provenance" and len(nodes) > a["node_limit"]:
        kept = []
        seen = {seed}
        for e in rows:
            if len(seen | {e.src_uuid, e.dst_uuid}) > a["node_limit"]:
                more = True
                break
            kept.append(e)
            seen |= {e.src_uuid, e.dst_uuid}
        rows = kept
        nodes = sorted(seen)
    cursor_rows = scanned_rows if name == "sample_background" else rows
    if more:
        page = {"cursor": None, "truncated": True}
    if more and cursor_rows:
        next_offset = offset + len(cursor_rows)
        key = (
            name,
            digest({k: v for k, v in a.items() if k != "cursor"}),
            env.replay.sequence,
            next_offset,
        )
        env.page_keys[key] = (
            cursor_rows[-1].event_ns,
            cursor_rows[-1].edge_id,
        )
        page = {"cursor": env._cursor(a, next_offset), "truncated": True}
    node_views = [env.adapter.node(n, visible).model_dump() for n in nodes]
    if name == "get_entity_timeline":
        node_views = [
            {"node_uuid": n["node_uuid"], "node_type": n["node_type"]}
            for n in node_views
        ]
    payload = {
        "nodes": node_views,
        "edges": [e.model_dump() for e in rows],
        "node_uuids": nodes,
        "edge_ids": [e.edge_id for e in rows],
    }

    return _evidence_result(env, call, call_id, payload, page, rows)


def _evidence_result(env, call, call_id, payload, page, rows):
    a = call.arguments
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
        "args": {k: v for k, v in a.items() if k != "cursor"},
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


DEFAULT_EXECUTORS = {
    "advance_time": advance_time,
    "describe_detector": describe_detector,
    "search_attack_knowledge": query_knowledge,
    "get_attack_object": query_knowledge,
    "expand_attack_relations": query_knowledge,
    "fetch_knowledge": fetch_knowledge,
    "fetch_evidence": fetch_records,
    "fetch_anomalies": fetch_records,
    "fetch_case_digest": fetch_records,
    "query_detector": query_detector,
    "scan_statistical_anomalies": query_detector,
    "compare_normal_profile": compare_normal_profile,
    "search_observed_entities": search_entities,
    "sample_background": query_graph,
    "inspect_entity": query_graph,
    "get_entity_timeline": query_graph,
    "trace_provenance": query_graph,
}
