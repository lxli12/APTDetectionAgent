"""检索已释放溯源图并形成证据记录。"""

from .feedback import ContractError
from .interface import parse_page_token, query_state, result_page
from apt_detection_agent.environment.windows import Visibility

from apt_detection_agent.agent.memory.records import EvidenceCard
from apt_detection_agent.preprocessing.events import Edge, event_view
from apt_detection_agent.utils.storage import canonical, digest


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
            if str(env.adapter.node_attributes(uuid).attributes.get(a["attribute_name"])) == a["attribute_value"]
        }
        saved["entity_ids"] = sorted(env.adapter.active_nodes(visible, tr["start"], tr["end"], candidates)) if candidates else []
    offset = env._page_token(a)
    ids = saved["entity_ids"][offset : offset + a["matched_entities_per_page"]]
    nodes = [env.adapter.node(uuid, visible) for uuid in ids]
    page = result_page(env, a, len(saved["entity_ids"]), offset, len(nodes), "entities")
    rows = []
    payload = {"entities": [n.model_dump() for n in nodes], "node_uuids": [n.node_uuid for n in nodes], "edge_ids": []}

    return evidence_result(env, call, call_id, payload, page, rows)


def query_graph(env, call, call_id):
    """按公开操作分派实体读取、邻居汇总和事件分页。"""
    arguments = call.arguments
    if arguments.get("operation") == "overview":
        return process_overview(env, call, call_id)
    if arguments.get("operation") == "entities":
        return entity_result(env, call, call_id)
    if call.tool_name == "read_audit_events" and arguments.get("event_ids"):
        return read_event_ids(env, call, call_id)
    if arguments.get("operation") == "neighbors":
        return query_neighbors(env, call, call_id)
    return query_event_page(env, call, call_id)


def process_overview(env, call, call_id):
    """冻结同范围的成员、代表事件和操作子组，首屏展示可下钻通信分布。"""
    args = call.arguments
    seed = args["node_uuid"]
    if env.adapter.node_attributes(seed).node_type != "subject":
        raise ContractError("INVALID_ARGUMENT: overview requires a subject node; Use \"overview\" with a process \"node_uuid\", or use \"neighbors\" or \"events\" for a file or netflow.")
    saved = query_state(env, {"operation": "overview", "node_uuid": seed, "time_range": args["time_range"]})
    if "overview" not in saved:
        groups = {"children": {}, "flows": {}, "files": {}}
        totals = {}
        common = None
        for uuid, kind, op, outgoing, count, first, last, edge in env.adapter.process_activity(env.query_visible, args["time_range"], seed):
            group = {"subject": "children", "netflow": "flows", "file": "files"}[kind]
            if group == "children" and not (outgoing and op == "EVENT_CLONE"):
                continue
            peer = "node:" + uuid
            if peer not in groups[group]:
                entity = env.adapter.node_attributes(peer).model_dump()
                groups[group][peer] = {"entity": entity, "operations": []}
                if group == "children":
                    common = entity["attributes"] if common is None else {k: v for k, v in common.items() if entity["attributes"].get(k) == v}
            member = groups[group][peer]
            stat = {"relation": op, "outgoing": outgoing, "count": count, "first_seen": first,
                    "last_seen": last, "event_id": edge}
            member["operations"].append(stat)
            totals[group] = totals.get(group, 0) + count
            if group == "files":
                key = "files/" + op
                subset = groups.setdefault(key, {})
                subset.setdefault(peer, {"entity": member["entity"], "operations": []})["operations"].append(stat)
                totals[key] = totals.get(key, 0) + count
        overview = {}
        for group, members in groups.items():
            ref = call_id + "/" + group
            env.overview_groups[ref] = {"members": list(members.values()), "node_uuid": seed, "time_range": args["time_range"],
                                        "visible_until": env.query_visible.event_ns, "sequence": env.query_sequence}
            overview[group] = {"result_ref": ref, "nodes": len(members), "events": totals.get(group, 0)}
        if "EVENT_CLONE" not in env.adapter.relations:
            overview["children"] = {"available": False, "reason": "No configured direct child relation for this source."}
        elif common:
            overview["children"]["common_attributes"] = common
        overview["flow_distribution"] = flow_distribution(env, call_id, overview["flows"]["result_ref"])
        saved["overview"] = overview
    overview = saved["overview"]
    payload, page, cards, anomalies = group_page(env, call, call_id, overview["flow_distribution"]["result_ref"])
    return {**payload, "overview": overview}, page, cards, anomalies


def flow_distribution(env, call_id, ref):
    """按原始地址和目的端口生成目录，每行仍指向完整原始流成员。"""
    source = env.overview_groups[ref]
    groups = {}
    fields = ("src_addr", "dst_addr", "dst_port")
    for member in source["members"]:
        network = {field: member["entity"]["attributes"].get(field) for field in fields}
        key = canonical(network)
        group = groups.setdefault(key, {"network": network, "members": [], "operations": {}})
        group["members"].append(member)
        for op in member["operations"]:
            operation = (op["relation"], op["outgoing"])
            stat = group["operations"].setdefault(operation, {"relation": op["relation"], "outgoing": op["outgoing"], "count": 0, "first_seen": op["first_seen"], "last_seen": op["last_seen"]})
            stat["count"] += op["count"]
            stat["first_seen"] = min(stat["first_seen"], op["first_seen"])
            stat["last_seen"] = max(stat["last_seen"], op["last_seen"])
    rows = []
    for index, key in enumerate(sorted(groups)):
        group = groups[key]
        member_ref = call_id + "/flow_members/" + str(index)
        env.overview_groups[member_ref] = {**source, "members": group["members"]}
        operations = [group["operations"][op] for op in sorted(group["operations"])]
        rows.append({
            "network": group["network"],
            "flow_count": len(group["members"]),
            "event_count": sum(op["count"] for op in operations),
            "first_seen": min(op["first_seen"] for op in operations),
            "last_seen": max(op["last_seen"] for op in operations),
            "operations": operations,
            "member_read": {"tool_name": "read_records", "arguments": {"result_ref": member_ref}},
        })
    directory_ref = call_id + "/flow_distribution"
    env.overview_groups[directory_ref] = {**source, "members": rows, "kind": "flow_distribution"}
    return {"result_ref": directory_ref, "group_by": list(fields), "groups": len(rows), "flows": len(source["members"]), "events": sum(row["event_count"] for row in rows)}


def group_page(env, call, call_id, ref, offset=0):
    """原文与筛选命中共用冻结列表；只把本页成员和代表事件生成证据。"""
    source = env.overview_groups[ref]
    members = source["members"]
    limit = env.task.tool_limits["read_records"]["record_members_per_page"]
    shown = members[offset:offset + limit]
    end = offset + len(shown)
    args = {"result_ref": ref}
    env.query_visible = Visibility(source["visible_until"])
    env.query_sequence = source["sequence"]
    token = env._page_token(args, offset, "read_records")
    page = {"query_id": parse_page_token(token)[0], "unit": "source_members", "next_page_token": None, "total": len(members), "start": offset + 1 if shown else 0,
            "end": end, "truncated": end < len(members), "result_ref": ref,
            "reread": {"tool_name": "read_records", "arguments": {"page_token": token}}}
    if page["truncated"]:
        cursor = env._page_token(args, end, "read_records")
        page.update(next_page_token=cursor, continuation_tool="read_records",
                    next_read={"tool_name": "read_records", "arguments": {"page_token": cursor}})
    if source.get("kind") == "flow_distribution":
        return {"records": [], "distribution": shown}, page, [], []
    if not shown:
        return {"records": []}, page, [], []
    root = env.adapter.node_attributes(source["node_uuid"]).model_dump()
    nodes = [root, *(m["entity"] for m in shown if m["entity"]["node_uuid"] != root["node_uuid"])]
    events = []
    neighbors = []
    for member in shown:
        peer = member["entity"]["node_uuid"]
        for op in member["operations"]:
            src, dst = (root["node_uuid"], peer) if op["outgoing"] else (peer, root["node_uuid"])
            events.append({"event_id": op["event_id"], "src_uuid": src, "dst_uuid": dst,
                           "relation": op["relation"], "event_ns": op["first_seen"]})
        neighbors.append({**member, "event_ids": [op["event_id"] for op in member["operations"]]})
    body = {"neighbors": neighbors, "entities": nodes, "events": events, "query_range": source["time_range"], "result_ref": ref,
            "node_uuids": [n["node_uuid"] for n in nodes], "edge_ids": [e["event_id"] for e in events]}
    origin = {"operation": "overview", "node_uuid": source["node_uuid"], "time_range": source["time_range"]}
    stable = call.model_copy(update={"tool_name": "query_entity_events", "arguments": origin})
    return evidence_result(env, stable, call_id, body, page, [], event_times=[e["event_ns"] for e in events])


def entity_result(env, call, call_id):
    """读取指定可见实体并形成证据记录。"""
    a = dict(call.arguments)
    visible = env.query_visible
    page = {"next_page_token": None, "truncated": False}
    node = env.adapter.node(a["node_uuid"], visible)
    return evidence_result(env, call, call_id, {"entities": [node.model_dump()], "node_uuids": [node.node_uuid], "edge_ids": []}, page, [])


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
    if "neighbor_groups" not in saved:
        example_limit = env.task.tool_execution.neighbor_event_example_limit
        groups = {}
        for neighbor, relation, count, first, last, examples in env.adapter.neighbor_activity(
            visible, tr["start"], tr["end"], a["node_uuid"],
            {"outgoing": "forward", "incoming": "backward"}.get(a.get("direction"), "both"),
            a.get("relation_types", ()), example_limit, peer_node_uuids=a.get("peer_node_uuids", ()),
        ):
            if neighbor not in groups:
                groups[neighbor] = {
                    "entity": env.adapter.node_attributes(neighbor).model_dump(),
                    "relations": {},
                    "first_seen": first,
                    "last_seen": last,
                    "events": [],
                }
            group = groups[neighbor]
            group["relations"][relation] = count
            group["first_seen"] = min(group["first_seen"], first)
            group["last_seen"] = max(group["last_seen"], last)
            group["events"].extend(examples)
        for group in groups.values():
            group["events"] = sorted(group["events"], key=lambda edge: (edge["event_ns"], edge["edge_id"]))[:example_limit]
        saved["neighbor_groups"] = groups
    offset = env._page_token(a)
    saved_groups = saved["neighbor_groups"]
    keys = sorted(saved_groups)[offset : offset + a["neighbors_per_page"]]
    groups = {key: {**saved_groups[key], "events": [Edge.model_construct(**edge) for edge in saved_groups[key]["events"]]} for key in keys}
    page = result_page(env, a, len(saved_groups), offset, len(keys), "neighbors")
    rows = [e for key in keys for e in groups[key]["events"]]
    neighbors = [
        {**{k: v for k, v in groups[key].items() if k != "events"}, "event_ids": [e.edge_id for e in groups[key]["events"]]} for key in keys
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
    limit = a["audit_events_per_page"] if name == "read_audit_events" else a["entity_events_per_page"]
    node = a.get("node_uuid")
    filters = {
        "seeds": {node} if node else None,
        "direction": {"outgoing": "forward", "incoming": "backward"}.get(a.get("direction"), "both"),
        "relations": a.get("relation_types", ()),
        "node_types": a.get("node_types", ()),
    }
    for field in ("dst_addr", "exclude_dst_ports", "peer_node_uuids"):
        if field in a:
            filters[field] = a[field]
    saved = query_state(env, a)
    if "total" not in saved:
        saved["total"] = env.adapter.count_events(visible, tr["start"], tr["end"], **filters)
    after = None
    if offset:
        if not isinstance(offset, int):
            raise ContractError("invalid_page_token")
        key = str(offset)
        if key not in saved.get("cursors", {}):
            raise ContractError("invalid_page_token")
        after = tuple(saved["cursors"][key])
    rows = env.adapter.query(visible, tr["start"], tr["end"], after=after, limit=limit, **filters)
    more = offset + min(len(rows), limit) < saved["total"]
    rows = rows[:limit]
    nodes = sorted({n for e in rows for n in (e.src_uuid, e.dst_uuid)} | ({node} if node else set()))
    if more and rows:
        next_offset = offset + len(rows)
        saved.setdefault("cursors", {})[str(next_offset)] = (rows[-1].event_ns, rows[-1].edge_id)
    page = result_page(env, a, saved["total"], offset, len(rows), "events")
    node_views = [(env.adapter.node(n, visible).model_dump() if n == node else env.adapter.node_attributes(n).model_dump()) for n in nodes]
    payload = {"entities": node_views, "events": [event_view(e) for e in rows], "node_uuids": nodes, "edge_ids": [e.edge_id for e in rows]}

    return evidence_result(env, call, call_id, payload, page, rows)


def evidence_result(env, call, call_id, payload, page, rows, event_times=None):
    """将原始观察、时间范围和覆盖缺口封装为内容稳定的证据卡。"""
    a = dict(call.arguments)
    name = call.tool_name
    visible = env.query_visible
    tr = a.get("time_range")
    if tr:
        skipped = env.replay.calendar.gaps(tr["start"], tr["end"])
        if skipped:
            page = {**page, "excluded_intervals": skipped}
    event_times = [e.event_ns for e in rows] if event_times is None else event_times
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
            if name == "compare_normal_profile" and any(not row["comparison_complete"] for row in payload["reference"].values())
            else ("source_selection_gap" if page.get("excluded_intervals") else "truncated" if page["truncated"] else "complete")
        ),
    )
    return {"records": [card.model_dump()]}, page, [card], []
