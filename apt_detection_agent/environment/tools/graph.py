"""检索已释放溯源图并形成证据记录。"""

from .feedback import ContractError
from .interface import query_state, result_page

from apt_detection_agent.agent.memory.records import EvidenceCard
from apt_detection_agent.preprocessing.events import Edge, event_view
from apt_detection_agent.utils.storage import digest


def search_observed_entities(env, call, call_id):
    """在已观察实体中匹配公开属性，并确认查询时段存在可见事件。"""
    a = dict(call.arguments)
    visible = env.query_visible
    tr = a["time_range"]
    saved = query_state(env, a)
    if "entity_ids" not in saved:
        candidates = {
            uuid
            for uuid in env.observed_nodes
            if str(
                env.adapter.node_attributes(uuid).attributes.get(a["attribute_name"])
            )
            == a["attribute_value"]
        }
        saved["entity_ids"] = (
            sorted(
                env.adapter.active_nodes(visible, tr["start"], tr["end"], candidates)
            )
            if candidates
            else []
        )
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

    return evidence_result(env, call, call_id, payload, page, rows)


def query_graph(env, call, call_id):
    """按公开操作分派实体读取、邻居汇总和事件分页。"""
    arguments = call.arguments
    if arguments.get("operation") == "entities":
        return entity_result(env, call, call_id)
    if call.tool_name == "read_audit_events" and arguments.get("event_ids"):
        return read_event_ids(env, call, call_id)
    if arguments.get("operation") == "neighbors":
        return query_neighbors(env, call, call_id)
    return query_event_page(env, call, call_id)


def entity_result(env, call, call_id):
    """读取指定可见实体并形成证据记录。"""
    a = dict(call.arguments)
    visible = env.query_visible
    page = {"next_page_token": None, "truncated": False}
    node = env.adapter.node(a["node_uuid"], visible)
    return evidence_result(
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


def read_event_ids(env, call, call_id):
    """按已知事件 ID 分页读取，核对事件属于请求时间范围。"""
    a = dict(call.arguments)
    visible = env.query_visible
    tr = a["time_range"]
    requested = a["event_ids"]
    offset = env._page_token(a)
    chosen = requested[offset : offset + a["audit_events_per_page"]]
    rows = env.adapter.read_edges(chosen, visible)
    page = result_page(env, a, len(requested), offset, len(chosen), "events")
    if any(e is None or not tr["start"] <= e.event_ns < tr["end"] for e in rows):
        raise ContractError("event_outside_visible_query_range")
    nodes = sorted({n for e in rows for n in (e.src_uuid, e.dst_uuid)})
    return evidence_result(
        env,
        call,
        call_id,
        {
            "entities": [env.adapter.node_attributes(n).model_dump() for n in nodes],
            "events": [event_view(e) for e in rows],
            "node_uuids": nodes,
            "edge_ids": [e.edge_id for e in rows],
        },
        page,
        rows,
    )


def query_neighbors(env, call, call_id):
    """完整汇总当前范围内邻居活动，分页只读取选中邻居的示例事件。"""
    a = dict(call.arguments)
    visible = env.query_visible
    tr = a["time_range"]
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
            if neighbor not in groups:
                groups[neighbor] = {
                    "entity": env.adapter.node_attributes(neighbor).model_dump(),
                    "relations": {},
                    "first_seen": edge.event_ns,
                    "last_seen": edge.event_ns,
                    "events": [],
                }
            group = groups[neighbor]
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
            key: {**group, "events": [edge.model_dump() for edge in group["events"]]}
            for key, group in groups.items()
        }
    offset = env._page_token(a)
    saved_groups = saved["neighbor_groups"]
    keys = sorted(saved_groups)[offset : offset + a["neighbors_per_page"]]
    groups = {
        key: {
            **saved_groups[key],
            "events": [
                Edge.model_construct(**edge) for edge in saved_groups[key]["events"]
            ],
        }
        for key in keys
    }
    page = result_page(env, a, len(saved_groups), offset, len(keys), "neighbors")
    rows = [e for key in keys for e in groups[key]["events"]]
    neighbors = [
        {
            **{k: v for k, v in groups[key].items() if k != "events"},
            "event_ids": [e.edge_id for e in groups[key]["events"]],
        }
        for key in keys
    ]
    nodes = sorted(set(keys) | {a["node_uuid"]})
    return evidence_result(
        env,
        call,
        call_id,
        {
            "neighbors": neighbors,
            "node_uuids": nodes,
            "edge_ids": [e.edge_id for e in rows],
            "entities": [env.adapter.node_attributes(n).model_dump() for n in nodes],
            "events": [event_view(e) for e in rows],
            "query_range": tr,
        },
        page,
        rows,
    )


def query_event_page(env, call, call_id):
    """使用稳定游标读取筛选后的事件页，并保存下一页边界。"""
    a = dict(call.arguments)
    visible = env.query_visible
    name = call.tool_name
    tr = a["time_range"]
    offset = env._page_token(a)
    limit = (
        a["audit_events_per_page"]
        if name == "read_audit_events"
        else a["entity_events_per_page"]
    )
    node = a.get("node_uuid")
    filters = {
        "seeds": {node} if node else None,
        "direction": {"outgoing": "forward", "incoming": "backward"}.get(
            a.get("direction"), "both"
        ),
        "relations": a.get("relation_types", ()),
        "node_types": a.get("node_types", ()),
    }
    for field in ("dst_addr", "exclude_dst_ports"):
        if field in a:
            filters[field] = a[field]
    saved = query_state(env, a)
    if "total" not in saved:
        saved["total"] = env.adapter.count_events(
            visible, tr["start"], tr["end"], **filters
        )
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
    if more and rows:
        next_offset = offset + len(rows)
        key = (
            name,
            digest({k: v for k, v in a.items() if k != "page_token"}),
            env.query_sequence,
            next_offset,
        )
        env.page_keys[key] = (
            rows[-1].event_ns,
            rows[-1].edge_id,
        )
    page = result_page(env, a, saved["total"], offset, len(rows), "events")
    node_views = [
        (
            env.adapter.node(n, visible).model_dump()
            if n == node
            else env.adapter.node_attributes(n).model_dump()
        )
        for n in nodes
    ]
    payload = {
        "entities": node_views,
        "events": [event_view(e) for e in rows],
        "node_uuids": nodes,
        "edge_ids": [e.edge_id for e in rows],
    }

    return evidence_result(env, call, call_id, payload, page, rows)


def evidence_result(env, call, call_id, payload, page, rows):
    """将原始观察、时间范围和覆盖缺口封装为内容稳定的证据卡。"""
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
    identity = digest(body)[7:27]
    card_id = "EV-" + identity
    card = env.evidence.get(card_id) or EvidenceCard(
        record_id=card_id,
        query_id="QRY-" + identity,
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
