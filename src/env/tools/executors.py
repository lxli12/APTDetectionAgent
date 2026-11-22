"""具体工具执行器；查询使用 Environment 注入的已释放数据与服务。"""

# 模块关系：执行器接收已校验 ToolCall 和公开环境；返回 payload、分页信息、新证据卡、新异常卡四元组，由环境统一封装 ToolResult 和统计。

import base64
import copy
import json

from detectors.inference import compare_reference
from env.schemas import EvidenceCard, evidence_view, event_view
from env.tools.feedback import ContractError, PublicValidationError
from storage import digest


# 输入：冻结查询参数；返回已有分页描述符，统计与续页共享同一查询身份。
def query_state(env, arguments):
    token = env._page_token(arguments, 0)
    return env.page_queries[json.loads(base64.urlsafe_b64decode(token))["identity"]]


# 输入：精确总数、当前零起点和实交条数；返回紧凑页区间与可靠续页。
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


# 用途：设置 pending_advance，当前工具调用不直接公开下一窗口。
# 输入：env：实现 Environment 合同的当前调查环境。
#       call：工具名与参数组成的调用对象；本实现不读取此参数，保留统一回调／协议签名。
#       call_id：本次工具调用的审计标识；本实现不读取此参数，保留统一回调／协议签名。
# 返回：(payload, page, [], [])；payload 报告 advance_pending，Agent 保存检查点后才开窗。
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


# 用途：读取已保存证据／异常的成员页，复用首次查询边界，不重新检测。
# 输入：env：实现 Environment 合同的当前调查环境。
#       call：工具名与参数组成的调用对象。
#       call_id：本次工具调用的审计标识；本实现不读取此参数，保留统一回调／协议签名。
# 返回：(含 records 的 payload, page, [], [])；未知记录拒绝，不创建重复卡片。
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


# 用途：通过注入回调读取当前调查记忆，并把续页令牌移入统一分页元数据。
# 输入：env：实现 Environment 合同的当前调查环境。
#       call：工具名与参数组成的调用对象。
#       call_id：本次工具调用的审计标识；本实现不读取此参数，保留统一回调／协议签名。
# 返回：(payload, page, [], [])；没有注入回调时抛公开错误。
def read_memory(env, call, call_id):
    if env.memory_reader is None:
        raise PublicValidationError(
            "memory_reader_unavailable: use existing record IDs and the returned page token"
        )
    payload = env.memory_reader(call.arguments)
    token = payload.pop("next_page_token", None)
    page = payload.pop("page", {})
    return payload, {**page, "next_page_token": token, "truncated": bool(token)}, [], []


# 用途：为执行层已经提交的记忆事务生成回执，禁止工具端再次提交。
# 输入：env：实现 Environment 合同的当前调查环境；本实现不读取此参数，保留统一回调／协议签名。
#       call：工具名与参数组成的调用对象。
#       call_id：本次工具调用的审计标识；本实现不读取此参数，保留统一回调／协议签名。
# 返回：(operation/case_id 回执, 无续页的 page, [], [])。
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


# 用途：对指定检测器查询当前可见评分，按配置选取一页并附实体／事件语义视图。
# 输入：env：实现 Environment 合同的当前调查环境。
#       call：工具名与参数组成的调用对象。
#       call_id：本次工具调用的审计标识。
# 返回：(含 records/processing 的 payload, page, [], selected 异常卡)；成员续页与异常卡页各有令牌。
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


# 用途：为异常卡补充当前允许展示的实体属性和事件示例，成员较多时生成续页入口。
# 输入：env：实现 Environment 合同的当前调查环境。
#       raw：尚未规范化的记录或原始图表示。
#       offset：底层分页容量或页起点；不是模型自由填写的控制字段。
#       limit：本次读取／处理的数量限制；其具体单位由当前函数定义。
# 返回：带分页实体和事件语义的异常卡副本；原始卡片不改写。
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


# 用途：把指定实体的可见活动与冻结正常训练参照比较，返回实际统计及覆盖限制。
# 输入：env：实现 Environment 合同的当前调查环境。
#       call：工具名与参数组成的调用对象。
#       call_id：本次工具调用的审计标识。
# 返回：统一四元组：统计对照 payload、page、新证据列表、空异常列表。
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


# 用途：按类型、文本与事件范围查找已经公开的实体，提供可续接的结果页。
# 输入：env：实现 Environment 合同的当前调查环境。
#       call：工具名与参数组成的调用对象。
#       call_id：本次工具调用的审计标识。
# 返回：统一四元组：匹配实体证据 payload、page、新证据列表、空异常列表。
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


# 用途：执行 read_audit_events 或 query_entity_events 的实体／事件／邻居分支。
# 输入：env：实现 Environment 合同的当前调查环境。
#       call：工具名与参数组成的调用对象。
#       call_id：本次工具调用的审计标识。
# 返回：统一证据结果四元组；时间线按事件分页，邻居按实体聚合并保留事件示例。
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
    seed = a.get("node_uuid")
    saved = query_state(env, a)
    if "total" not in saved:
        saved["total"] = env.adapter.count_events(
            visible,
            tr["start"],
            tr["end"],
            {seed} if seed else None,
            {"outgoing": "forward", "incoming": "backward"}.get(
                a.get("direction"), "both"
            ),
            a.get("relation_types", ()),
            a.get("node_types", ()),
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
            node_types=a.get("node_types", ()),
        )
        if not batch:
            break
        rows.extend(batch)
        scan_after = (batch[-1].event_ns, batch[-1].edge_id)
        if len(batch) < limit + 1:
            break
    more = offset + min(len(rows), limit) < saved["total"]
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


# 用途：将查询到的实体和事件封装为不可变证据卡，并生成工具回执与引用。
# 输入：env：实现 Environment 合同的当前调查环境。
#       call：工具名与参数组成的调用对象。
#       call_id：本次工具调用的审计标识。
#       payload：待编码、解析或提交的结构化正文。
#       page：分页元数据，包含是否有更多结果与续页令牌。
#       rows：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
# 返回：统一四元组：含 evidence 的 payload、page、新 EvidenceCard 列表、空异常列表。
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
