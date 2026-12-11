"""精确证据回读与已存调查材料检索，复用冻结分页及原始证据展示。"""

from .detector import anomaly_view
from .graph import group_page, evidence_result
from .interface import detail_arguments, parse_page_token, result_page
from .feedback import PublicValidationError, ContractError
from apt_detection_agent.preprocessing.events import event_view
from apt_detection_agent.agent.memory.records import evidence_view, material_member


def read_detail(env, call, call_id):
    """读取已取得证据或告警记录，按成员页返回原始内容。"""
    a = dict(call.arguments)
    if "event_ids" in a:
        return read_event_ids(env, call, call_id)
    if "result_ref" in a:
        return group_page(env, call, call_id, a["result_ref"], env._page_token(a))
    if "fragment_ref" in a:
        payload = env.memory_reader(a)
        total = payload["fragment"]["total"]
        start = a.get("offset", 0)
        if payload["fragment"].pop("reused", False):
            previous = env.last_result
            last = ((previous.payload.get("fragment") or previous.page) if previous is not None else {})
            same = last.get("fragment_ref") == a["fragment_ref"] and last.get("path", []) == a.get("path", []) and last.get("offset", 0) == start
            page = {"reused": True, "unit": "fragment_characters", **a, "offset": start, "end_exclusive": total}
            record = payload["fragment"].pop("record_id", None)
            source = payload["fragment"].pop("source_page", {})
            if record:
                page["record_id"] = record
                token = source.get("next_page_token")
                if token and source.get("continuation_tool") == "read_detail":
                    identity, offset = parse_page_token(token)
                    descriptor = env.page_queries.get(identity, {})
                    if descriptor.get("tool_name") == "read_detail" and offset in descriptor.get("issued_offsets", ()):
                        page["next_read"] = {"tool_name": "read_detail", "arguments": detail_arguments({"page_token": token})}
            return ({"records": []} if same else payload), page, [], []
        return payload, {"next_page_token": None, "truncated": False}, [], []
    if "member" in a:
        card = env.evidence.get(a["record_ids"][0])
        view = material_member(card.model_dump(), a["member"]) if card and card.visible_until_exclusive <= env.query_visible.event_ns else None
        if view is None:
            raise PublicValidationError('INVALID_REFERENCE: the member is unavailable in that EV record; Copy the exact "read_detail" action from the evidence result.')
        return {"records": [view]}, {}, [], []
    offset = env._page_token(a)
    limit = env.task.tool_limits["read_detail"]["record_members_per_page"]
    cards, evidence = [], []
    more = False
    for key in a["record_ids"]:
        card = env.evidence.get(key) or env.anomalies.get(key)
        if card is None:
            raise PublicValidationError("INVALID_REFERENCE: expected \"ANOM\" or \"EV\" record IDs; Read an observed event using \"read_detail\" with \"ref.kind\":\"event\" and its returned ID in \"ref.id\".")
        raw = card.model_dump()
        if raw["kind"] == "evidence" and offset:
            observation = raw["observation"]
            members = observation.get("neighbors", observation.get("events") or observation.get("entities", []))
            if offset >= len(members):
                continue
        view = anomaly_view(env, raw, offset, limit) if raw["kind"] == "anomaly" else evidence_view(raw, offset, limit)
        if offset and not view.get("node_uuids") and not view.get("edge_ids"):
            continue
        more |= view.get("page", {}).get("next_offset") is not None
        cards.append(view)
        if raw["kind"] == "anomaly" and (view.get("events") or view.get("entities")):
            body = {
                "source_anomaly_id": key,
                "entities": view.get("entities", []),
                "events": view.get("events", []),
                "node_uuids": view.get("node_uuids", []),
                "edge_ids": view.get("edge_ids", []),
            }
            ev_page = {**view["page"], "truncated": view["page"].get("next_offset") is not None}
            ev_payload, _, ev_cards, _ = evidence_result(env, call, call_id, body, ev_page, [], event_times=[e["event_ns"] for e in body["events"]])
            evidence.extend(ev_cards)
            cards.extend(ev_payload["records"])
    token = env._page_token(a, offset + limit) if more else None
    page = {"next_page_token": token, "truncated": more}
    if len(a["record_ids"]) == 1 and cards:
        member_page = cards[0]["page"]
        total = member_page["total"] if raw["kind"] == "anomaly" else len(raw["observation"].get(member_page["unit"], ()))
        page.update(unit=member_page["unit"], start=offset + 1 if total > offset else 0,
                    end=min(offset + limit, total), total=total)
    if token:
        page["next_read"] = {"tool_name": "read_detail", "arguments": {"ref": {"kind": "page", "id": token}}}
    return {"records": cards}, page, evidence, []


def read_memory(env, call, call_id):
    """调用绑定的记忆读取接口，返回当前查询页。"""
    if call.arguments.get("operation") == "evidence":
        return saved_evidence(env, call, call_id)
    if env.memory_reader is None:
        raise PublicValidationError("memory_reader_unavailable: use existing record IDs and the returned page token")
    payload = env.memory_reader(call.arguments)
    token = payload.pop("next_page_token", None)
    page = payload.pop("page", {})
    return payload, {**page, "next_page_token": token, "truncated": bool(token)}, [], []


def saved_evidence(env, call, call_id):
    """按实体检索已保存证据成员，冻结匹配集合后分页。"""
    a = dict(call.arguments)
    offset = env._page_token(a)
    limit = env.task.tool_limits["read_detail"]["record_members_per_page"]
    identity = parse_page_token(env._page_token(a, offset))[0]
    snapshot = env.page_queries[identity]
    if "matches" not in snapshot:
        matches = []
        node, interval = a["node_uuid"], a.get("time_range")
        relations = set(a.get("relation_types", []))
        for key, card in env.evidence.items():
            if card.visible_until_exclusive > env.query_visible.event_ns or node not in card.node_uuids:
                continue
            body = card.observation
            if not interval and not relations and any(n["node_uuid"] == node for n in body.get("entities", [])):
                matches.append((key, {"node_uuid": node}))
            if not interval and not relations:
                for neighbor in body.get("neighbors", []):
                    if neighbor["entity"]["node_uuid"] == node:
                        matches.append((key, {"neighbor_uuid": node}))
            for event in body.get("events", []):
                if node not in (event["src_uuid"], event["dst_uuid"]):
                    continue
                if interval and not interval["start"] <= event["event_ns"] < interval["end"]:
                    continue
                if not relations or event["relation"] in relations:
                    matches.append((key, {"event_id": event["event_id"]}))
        snapshot["matches"] = matches
    matches = snapshot["matches"]
    rows = [material_member(env.evidence[key].model_dump(), selector) for key, selector in matches[offset:offset + limit]]
    return {"records": rows}, result_page(env, a, len(matches), offset, len(rows), "saved_evidence_members"), [], []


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
