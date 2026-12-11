"""检索已释放溯源图并形成证据记录。"""

from apt_detection_agent.environment.tools.interface import detail_arguments
from .feedback import ContractError
from .interface import parse_page_token, query_state, result_page
from apt_detection_agent.environment.windows import Visibility

def _entity_type_mismatch_error(op: str, required: str, node_uuid: str, actual_type: str) -> ContractError:
    rec = {"subject": '"process_overview"', "file": '"file_lineage"', "netflow": '"flow_peers"'}.get(actual_type, '"timeline"')
    return ContractError(
        f'INVALID_ARGUMENT: {op} requires a {required}, but "{node_uuid}" has node_type="{actual_type}"; '
        f'Use {rec} (or "timeline") for this node instead.'
    )

from apt_detection_agent.agent.memory.records import EvidenceCard
from apt_detection_agent.preprocessing.events import event_view
from apt_detection_agent.utils.storage import canonical, digest


def query_graph(env, call, call_id):
    """按公开操作分派实体读取、邻居汇总和事件分页。"""
    arguments = call.arguments
    operation = arguments.get("operation")
    if operation == "process_overview":
        return process_overview(env, call, call_id)
    if operation == "file_lineage":
        return file_lineage(env, call, call_id)
    if operation == "flow_peers":
        return flow_peers(env, call, call_id)
    return query_event_page(env, call, call_id)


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


def process_overview(env, call, call_id):
    """冻结同范围的成员、代表事件和操作子组，首屏展示可下钻通信分布。"""
    args = call.arguments
    seed = args["node_uuid"]
    actual_type = env.adapter.node_attributes(seed).node_type
    if actual_type != "subject":
        raise _entity_type_mismatch_error("process_overview", "process (subject)", seed, actual_type)
    saved = query_state(env, {"operation": "process_overview", "node_uuid": seed, "time_range": args["time_range"]})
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
            overview[group] = {"result_ref": ref, "read": {"tool_name": "read_detail", "arguments": {"ref": {"kind": "group", "id": ref}}}, "nodes": len(members), "events": totals.get(group, 0)}
        if "EVENT_CLONE" not in env.adapter.relations:
            overview["children"] = {"available": False, "reason": "No configured direct child relation for this source."}
        elif common:
            overview["children"]["common_attributes"] = common
        overview["flow_distribution"] = flow_distribution(env, call_id, overview["flows"]["result_ref"])
        executed = groups.get("files/EVENT_EXECUTE", {})
        writer_interval = {"start": env.replay.history_start, "end": env.query_visible.event_ns}
        writer_rows = env.adapter.batch_activity(env.query_visible, writer_interval, {uuid: writer_interval["start"] for uuid in executed})
        writers = activity_members(env, writer_rows, peer_kind="subject", relation="EVENT_WRITE", outgoing=False) if executed else []
        overview["writers"] = freeze_group(env, call_id, "writers", seed, writer_interval, writers, "process_overview")
        overview["writer_lookup_range"] = writer_interval
        preview_limit = env.task.tool_limits["read_detail"]["record_members_per_page"]
        for key in ("files/EVENT_EXECUTE", "writers", "children"):
            entry = overview.get(key)
            if isinstance(entry, dict) and entry.get("nodes"):
                ref = entry.get("result_ref") or entry["read"]["arguments"]["ref"]["id"]
                entry["preview"] = member_preview(env.overview_groups[ref]["members"], preview_limit)
                env.observed_nodes.update(row["node_uuid"] for row in entry["preview"])
        saved["overview"] = overview
    overview = saved["overview"]
    ref = overview["flow_distribution"]["result_ref"]
    if "overview:" + ref in env.presented_pages:
        return {"records": []}, {"reused": True, "result_ref": ref, "overview_read": overview["flow_distribution"]["read"]}, [], []
    payload, page, cards, anomalies = group_page(env, call, call_id, ref)
    return {**payload, "overview": overview}, page, cards, anomalies


def file_lineage(env, call, call_id):
    """分别冻结文件写入者、执行者及执行后双向通信，避免事件组合膨胀。"""
    args = call.arguments
    seed, interval = args["node_uuid"], args["time_range"]
    actual_type = env.adapter.node_attributes(seed).node_type
    if actual_type != "file":
        raise _entity_type_mismatch_error("file_lineage", "file", seed, actual_type)
    saved = query_state(env, args)
    if "lineage" not in saved:
        rows = list(env.adapter.batch_activity(env.query_visible, interval, {seed: interval["start"]}))
        writers = activity_members(env, rows, peer_kind="subject", relation="EVENT_WRITE", outgoing=False)
        executors = activity_members(env, rows, peer_kind="subject", relation="EVENT_EXECUTE", outgoing=True)
        starts = {m["entity"]["node_uuid"]: min(op["first_seen"] for op in m["operations"]) for m in executors}
        flows = activity_members(env, env.adapter.batch_activity(env.query_visible, interval, starts), peer_kind="netflow") if starts else []
        groups = {"writers": freeze_group(env, call_id, "writers", seed, interval, writers, "file_lineage"),
                  "executors": freeze_group(env, call_id, "executors", seed, interval, executors, "file_lineage"),
                  "flows": freeze_group(env, call_id, "flows", seed, interval, flows, "file_lineage")}
        groups["flow_distribution"] = flow_distribution(env, call_id, call_id + "/flows")
        saved["lineage"] = {"query_range": interval, "communication_starts": starts, **groups}
    return {"records": [], "lineage": saved["lineage"]}, {"truncated": False, "next_page_token": None}, [], []


def flow_peers(env, call, call_id):
    """冻结指定流或地址端口集合的通信进程与双向原始关系。"""
    args, interval = call.arguments, call.arguments["time_range"]
    saved = query_state(env, args)
    if "peers" not in saved:
        if "node_uuid" in args:
            seeds = {args["node_uuid"]: interval["start"]}
            actual_type = env.adapter.node_attributes(args["node_uuid"]).node_type
            if actual_type != "netflow":
                raise _entity_type_mismatch_error("flow_peers", "netflow", args["node_uuid"], actual_type)
        else:
            seeds = {uuid: interval["start"] for uuid in env.adapter.endpoint_flows(
                env.query_visible, interval, args["dst_addr"], args["dst_port"])}
        members = activity_members(env, env.adapter.batch_activity(env.query_visible, interval, seeds), peer_kind="subject") if seeds else []
        saved["peers"] = (freeze_group(env, call_id, "peers", next(iter(seeds)), interval, members, "flow_peers")
                          if seeds else {"nodes": 0, "events": 0})
        if seeds and "node_uuid" not in args:
            env.overview_groups[call_id + "/peers"]["source_subject"] = f"{args['dst_addr']}:{args['dst_port']}"
    return {"records": [], "peers": saved["peers"], "query_range": interval}, {"truncated": False, "next_page_token": None}, [], []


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
    identity = parse_page_token(env._page_token(a, 0))[0]
    saved = env.page_queries[identity]
    if name == "query_entity_events" and "total" in saved:
        end = min(offset + limit, saved["total"])
        displayed = env.presented_pages.get(identity)
        # 只复用覆盖完整的页；预算裁剪后的部分交付仍可按原查询读取。
        if displayed is not None and (saved["total"] == 0 or any(first <= offset + 1 and last >= end for first, last in displayed)):
            page = {"reused": True, "query_id": identity, "unit": "events", "start": offset + 1 if end > offset else 0, "end": end, "total": saved["total"], "truncated": end < saved["total"]}
            if page["truncated"]:
                token = env._page_token(a, end)
                page["next_page_token"] = token
                page["next_read"] = {"tool_name": name, "arguments": {"page_token": token}}
            return {"records": []}, page, [], []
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
            "member_read": {"tool_name": "read_detail", "arguments": detail_arguments({"result_ref": member_ref})},
        })
    directory_ref = call_id + "/flow_distribution"
    env.overview_groups[directory_ref] = {**source, "members": rows, "kind": "flow_distribution"}
    return {"result_ref": directory_ref, "read": {"tool_name": "read_detail", "arguments": {"ref": {"kind": "group", "id": directory_ref}}}, "group_by": list(fields), "groups": len(rows), "flows": len(source["members"]), "events": sum(row["event_count"] for row in rows)}


def group_page(env, call, call_id, ref, offset=0):
    """原文与筛选命中共用冻结列表；只把本页成员和代表事件生成证据。"""
    source = env.overview_groups[ref]
    members = source["members"]
    limit = env.task.tool_limits["read_detail"]["record_members_per_page"]
    shown = members[offset:offset + limit]
    end = offset + len(shown)
    args = {"result_ref": ref}
    env.query_visible = Visibility(source["visible_until"])
    env.query_sequence = source["sequence"]
    token = env._page_token(args, offset, "read_detail")
    source["page_query_id"] = parse_page_token(token)[0]
    page = {"query_id": source["page_query_id"], "unit": "source_members", "next_page_token": None, "total": len(members), "start": offset + 1 if shown else 0,
            "end": end, "truncated": end < len(members), "result_ref": ref, "source_subject": source.get("source_subject", source["node_uuid"]),
            "reread": {"tool_name": "read_detail", "arguments": detail_arguments({"page_token": token})}}
    if page["truncated"]:
        cursor = env._page_token(args, end, "read_detail")
        page.update(next_page_token=cursor, continuation_tool="read_detail",
                    next_read={"tool_name": "read_detail", "arguments": detail_arguments({"page_token": cursor})})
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
            src, dst = ((op["src_uuid"], op["dst_uuid"]) if "src_uuid" in op else ((root["node_uuid"], peer) if op["outgoing"] else (peer, root["node_uuid"])))
            events.append({"event_id": op["event_id"], "src_uuid": src, "dst_uuid": dst,
                           "relation": op["relation"], "event_ns": op["first_seen"]})
        neighbors.append({**member, "event_ids": [op["event_id"] for op in member["operations"]]})
    nodes = [env.adapter.node_attributes(uuid).model_dump() for uuid in dict.fromkeys([n["node_uuid"] for n in nodes] + [uuid for event in events for uuid in (event["src_uuid"], event["dst_uuid"])])]
    body = {"neighbors": neighbors, "entities": nodes, "events": events, "query_range": source["time_range"], "result_ref": ref,
            "node_uuids": [n["node_uuid"] for n in nodes], "edge_ids": [e["event_id"] for e in events]}
    origin = {"operation": source.get("operation", "process_overview"), "node_uuid": source["node_uuid"], "time_range": source["time_range"]}
    stable = call.model_copy(update={"tool_name": "query_entity_events", "arguments": origin})
    return evidence_result(env, stable, call_id, body, page, [], event_times=[e["event_ns"] for e in events])


def activity_members(env, rows, *, peer_kind=None, relation=None, outgoing=None):
    """把批量聚合行映射为原始实体成员，保留代表事件的真实双端点。"""
    members = {}
    for anchor, uuid, kind, op, forward, count, first, last, edge in rows:
        if peer_kind is not None and kind != peer_kind:
            continue
        if relation is not None and op != relation:
            continue
        if outgoing is not None and forward != outgoing:
            continue
        anchor, peer = "node:" + anchor, "node:" + uuid
        src, dst = (anchor, peer) if forward else (peer, anchor)
        member = members.setdefault(peer, {"entity": env.adapter.node_attributes(peer).model_dump(), "operations": []})
        member["operations"].append({"relation": op, "outgoing": forward, "count": count,
                                     "first_seen": first, "last_seen": last, "event_id": edge,
                                     "src_uuid": src, "dst_uuid": dst})
    return list(members.values())


def member_preview(members, limit):
    """按事件时间顺序截取成员首屏摘要，不替代精确回读与证据引用。"""
    ordered = sorted(members, key=lambda m: (min(op["first_seen"] for op in m["operations"]), m["entity"]["node_uuid"]))
    rows = []
    for member in ordered[:limit]:
        entity = member["entity"]
        ops = member["operations"]
        rows.append({
            "node_uuid": entity["node_uuid"],
            "node_type": entity["node_type"],
            "attributes": entity["attributes"],
            "events": sum(op["count"] for op in ops),
            "first_seen": min(op["first_seen"] for op in ops),
            "last_seen": max(op["last_seen"] for op in ops),
        })
    return rows


def freeze_group(env, call_id, name, seed, interval, members, operation):
    """保存复合查询的完整成员及冻结范围，返回可复制读取入口。"""
    ref = call_id + "/" + name
    env.overview_groups[ref] = {"members": members, "node_uuid": seed, "operation": operation, "time_range": interval,
                                "visible_until": env.query_visible.event_ns, "sequence": env.query_sequence}
    return {"nodes": len(members), "events": sum(op["count"] for m in members for op in m["operations"]),
            "read": {"tool_name": "read_detail", "arguments": {"ref": {"kind": "group", "id": ref}}}}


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
        data_quality=("source_selection_gap" if page.get("excluded_intervals") else "truncated" if page["truncated"] else "complete"),
    )
    return {"records": [card.model_dump()]}, page, [card], []
