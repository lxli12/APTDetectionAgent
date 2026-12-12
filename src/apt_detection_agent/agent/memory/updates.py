"""公开记忆动作的原子领域处理；字段必须被上下文或调度实际消费。"""

from copy import deepcopy
from itertools import chain

from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES, IncidentAlert, RecordChanges, material_member
from apt_detection_agent.environment.tools.feedback import ContractError, FeedbackText, PublicValidationError, utc_ns
from apt_detection_agent.utils.storage import canonical, digest


def apply_public(memory, op, env):
    """分派案件、调查或告警更新，返回全部受影响的案件身份。"""
    a = deepcopy(op.arguments.data)
    cid, operation = op.arguments.case_id, op.arguments.operation
    now = env.visible_until
    ablations = getattr(env, "ablations", {})
    if op.op == "update_investigation" and ((operation in {"note", "revise_note"} and ablations.get("no_note_memory")) or (operation in {"task", "revise_task"} and ablations.get("no_task_memory"))):
        raise PublicValidationError(f"UNAVAILABLE: \"{operation}\" memory is disabled for this experiment; Choose a tool from the supplied registry.")
    # 开案从已展示来源推导种子实体；模型无需重复提交可唯一推导的节点列表。
    if op.op == "manage_case" and operation == "open":
        refs = source_refs(memory, a["sources"])
        nodes = sorted({n for ref in refs for n in memory.presented_members[ref]["node_uuids"]})
        create_case(
            memory,
            env,
            {"case_id": cid, "question": a["question"], "seed_entities": nodes},
            now,
            set(refs) & memory.evidence.keys(),
            set(refs) & memory.anomalies.keys(),
            cid,
        )
        memory.cases[cid]["links"] = []
        return {cid}
    case = editable_case(memory, cid)
    handlers = {"manage_case": update_case, "update_investigation": update_investigation, "manage_alert": update_alert}
    handlers[op.op](memory, case, operation, a, env)
    case["version"] += 1
    case["last_review"] = now
    affected = {cid}
    if op.op == "update_investigation" and operation == "link":
        affected.add(a["related_case_id"])
    return affected


def editable_case(memory, cid):
    """首次写入时只复制当前案件，后续操作复用同一暂存记录。"""
    case = memory.case_record(cid)
    if isinstance(memory.cases, RecordChanges) and cid not in memory.cases.writes:
        case = memory.cases[cid] = deepcopy(case)
    return case


def update_case(memory, case, operation, a, env):
    """修改案件问题，或在任务和结论满足条件后结案。"""
    cid = case["case_id"]
    if operation == "reopen":
        if case["status"] not in CLOSED_CASE_STATUSES:
            raise PublicValidationError(f'STATE_CONFLICT: case "{cid}" is already "{case["status"]}"; Continue investigating the current case.')
        case["status"] = "investigating"
        memory.focus = cid
    elif operation == "update":
        changes = {k: a[k] for k in ("question",) if k in a}
        if not changes:
            raise PublicValidationError("empty_case_update: supply the changed question; do not rewrite unchanged state")
        case.update(changes)
    else:
        if case["status"] in CLOSED_CASE_STATUSES:
            raise PublicValidationError(f'STATE_CONFLICT: case "{cid}" is already "{case["status"]}"; Inspect remaining open cases or call "advance_time" if the investigation is complete.')
        pending = next((task for task in memory.tasks.values() if task["case_id"] == cid and task["state"] in {"ready", "waiting"}), None)
        if pending is not None:
            raise PublicValidationError(
                f'STATE_CONFLICT: the case has unresolved tasks, including "{pending["task_id"]}"; '
                f'{task_revision_instruction(pending)} Finish or explicitly cancel all unresolved tasks before closing this case.'
            )
        source_refs(memory, a["sources"], evidence=a["outcome"] == "malicious")
        active_alerts = sorted(
            aid for aid, x in memory.alerts.items()
            if x["case_id"] == cid and x["status"] == "active" and x.get("predicted_malicious_nodes")
        )
        if a["outcome"] == "malicious" and not active_alerts:
            raise PublicValidationError(
                "malicious_close_requires_alert: publish an evidence-supported alert before closing this case as malicious"
            )
        if a["outcome"] == "malicious":
            blockers = memory.ledger.blockers(env.visible_until, {cid})
            if blockers:
                public = [{key: row[key] for key in ("obligation_id", "case_id", "question", "source_subject", "page_scope", "next_action", "raw_read") if key in row} for row in blockers]
                raise PublicValidationError(
                    f'STATE_CONFLICT: case "{cid}" has open action obligations {public}; '
                    f'Execute the listed bounded actions before closing as "{a["outcome"]}", or close as "inconclusive" to defer them.'
                )
        case.update(status="closed_" + a["outcome"], conclusion=a["conclusion"], conclusion_sources=a["sources"])
    memory.ledger.transition(cid, operation, a.get("outcome"), a.get("conclusion"))


def update_investigation(memory, case, operation, a, env):
    """更新有来源依据的笔记、任务或双向案件关联。"""
    cid, now = case["case_id"], env.visible_until
    if operation in {"retain_material", "release_material"}:
        retained = case.setdefault("retained_materials", {})
        task_id = case.get("current_task_id")
        for member in a["members"]:
            key = member["record_id"]
            selector = {k: v for k, v in member.items() if k != "record_id"}
            identity = digest([task_id, selector])
            if operation == "retain_material":
                view = memory.material_views.get(key)
                views = view if isinstance(view, list) else [view] if view else []
                selected = next((selected for item in views if (selected := material_member(item, selector)) is not None), None)
                if selected is None:
                    raise PublicValidationError(f"INVALID_REFERENCE: member {member} is absent from the latest display of this record; Use \"read_detail\" to display the member first.")
                retained.setdefault(key, {})[identity] = {"reason": a["reason"], "task_id": task_id, "member": member, "record": selected}
            else:
                if identity not in retained.get(key, {}):
                    raise PublicValidationError(f"INVALID_REFERENCE: member {member} is not retained for this task; Inspect \"read_memory\" with {{\"operation\": \"materials\"}}.")
                del retained[key][identity]
                if not retained[key]:
                    del retained[key]
    elif operation in {"note", "revise_note"}:
        seen = set()
        for index, item in enumerate(a["notes"]):
            nid = item["note_id"] if operation == "revise_note" else f"NOTE-{env.decisions:06}-{len(memory.notes):06}"
            if nid in seen:
                raise PublicValidationError("duplicate_note_in_request")
            seen.add(nid)
            old = memory.notes.get(nid, {})
            if item.get("note_id") and (not old or old["case_id"] != cid):
                field = f"action.arguments.notes[{index}].note_id"
                problem = "This note belongs to another case." if old else "This note does not exist. Rejected note calls do not create IDs."
                read = canonical({"operation": "case", "case_id": cid})
                raise PublicValidationError(FeedbackText("INVALID_REFERENCE", problem + f' Use a saved note_id from the state view or "read_memory" with {read}. To create a note, keep its content and use "operation":"note" without note_id.', field))
            note = {"status": "open", "judgment": "unknown", **old, **item, "note_id": nid, "case_id": cid}
            if "kind" not in note or not note.get("sources"):
                raise PublicValidationError("new_note_requires_kind_and_sources")
            source_refs(
                memory,
                note["sources"],
                evidence=(note["judgment"] == "malicious" and note["status"] == "supported"),
            )
            memory.notes[nid] = note
    elif operation in {"task", "revise_task"}:
        tid = a.get("task_id", case.get("current_task_id")) if operation == "revise_task" else None
        old = memory.tasks.get(tid, {})
        if operation == "revise_task" and (not old or old["case_id"] != cid):
            raise PublicValidationError("task_not_in_case")
        tid = tid or f"TASK-{env.decisions:06}-{len(memory.tasks):06}"
        task = {
            "state": "ready",
            **old,
            **{k: v for k, v in a.items() if k not in {"operation", "case_id"}},
            "task_id": tid,
            "case_id": cid,
        }
        if not task.get("question"):
            raise PublicValidationError("task_requires_question")
        if operation == "task":
            existing = next((item for item in memory.tasks.values()
                             if item["case_id"] == cid and item["state"] in {"ready", "waiting"} and item["question"] == task["question"]), None)
            if existing is not None:
                raise PublicValidationError(
                    f'STATE_CONFLICT: this case already has unresolved task "{existing["task_id"]}" for the same question; '
                    f'{task_revision_instruction(existing)}'
                )
        if any(
            h not in memory.notes or memory.notes[h]["case_id"] != cid or memory.notes[h]["kind"] != "hypothesis"
            for h in task.get("hypothesis_ids", [])
        ):
            raise PublicValidationError("hypothesis_not_in_case")
        if task["state"] == "waiting":
            if not task.get("wake") or not task.get("reason"):
                raise PublicValidationError(
                    "waiting_requires_wake_and_reason: state=waiting requires reason and wake with either a future UTC after time or an already observed node_uuid"
                )
            wake = task["wake"]
            if "after" in wake and utc_ns(wake["after"]) <= now:
                raise PublicValidationError(
                    "wake_must_be_future: choose an after time later than the visible event-time boundary, not wall-clock time"
                )
            if "node_uuid" in wake and wake["node_uuid"] not in env.observed_nodes:
                raise PublicValidationError("wake_node_not_observed: copy node_uuid from an entity already observed in this run")
            task["waiting_since"] = now
            task.pop("wake_matches", None)
        else:
            task.pop("wake", None)
            task.pop("waiting_since", None)
        if task["state"] == "cancelled" and not task.get("reason"):
            raise PublicValidationError("cancel_requires_reason: explain why this task should no longer be pursued")
        if task["state"] == "done":
            if not task.get("conclusion") or not task.get("sources"):
                raise PublicValidationError("INVALID_ARGUMENT: \"state\" equal to \"done\" requires \"conclusion\" and \"sources\"; Supply \"conclusion\" and \"sources\" when setting \"state\": \"done\".")
            source_refs(memory, task["sources"])
        memory.tasks[tid] = task
        case["current_task_id"] = tid
    else:
        other = editable_case(memory, a["related_case_id"])
        if other["case_id"] == cid:
            raise PublicValidationError("self_link")
        source_refs(memory, a["sources"])
        other["version"] += 1
        other["last_review"] = now
        for left, right in ((case, other), (other, case)):
            links = left.setdefault("links", [])
            links[:] = [x for x in links if x["related_case_id"] != right["case_id"]]
            links.append({"related_case_id": right["case_id"], "reason": a["reason"], "sources": a["sources"]})


def task_revision_instruction(task):
    """提供现有任务的精确修改入口和完成或取消所需字段。"""
    arguments = canonical({"operation": "revise_task", "case_id": task["case_id"], "task_id": task["task_id"]})
    return (
        f'Use "update_investigation" with {arguments} to update the existing task. '
        'To finish it, add "state":"done", "conclusion" and "sources". '
        'To cancel it, add "state":"cancelled" and "reason".'
    )


def update_alert(memory, case, operation, a, env):
    """核对逐节点原始依据，发布或修改告警并更新案件判断。"""
    cid, now = case["case_id"], env.visible_until
    aid = a.get("alert_id") or f"ALERT-{env.decisions:06}-{len(memory.alerts):06}"
    prior = memory.alerts.get(aid)
    if operation != "publish":
        if not prior:
            raise PublicValidationError(f'INVALID_REFERENCE: alert "{aid}" does not exist; Call "read_memory" with {{"operation":"case","case_id":"{cid}"}} to inspect active alerts or use "operation":"publish" to create one.')
        if prior["case_id"] != cid:
            raise PublicValidationError(f'STATE_CONFLICT: alert "{aid}" belongs to case "{prior["case_id"]}", not "{cid}"; Supply "case_id":"{prior["case_id"]}" or target an active alert in "{cid}".')
        if prior["status"] != "active":
            raise PublicValidationError(f'STATE_CONFLICT: alert "{aid}" is already "{prior["status"]}" and cannot be modified; Inspect active alerts via "read_memory" or publish a new alert if needed.')
    changed = a["nodes"] if operation == "publish" else a.get("upsert_nodes", [])
    nodes = [n["node_uuid"] for n in changed]
    removed = [n["node_uuid"] for n in a.get("remove_nodes", [])]
    current = {node["node_uuid"]: deepcopy(node) for node in (prior or {}).get("nodes", [])}
    if len(nodes) != len(set(nodes)) or not set(nodes) <= env.observed_nodes:
        raise PublicValidationError("invalid_alert_nodes")
    if operation == "publish":
        for existing_id, existing_alert in memory.alerts.items():
            if existing_alert["case_id"] == cid and existing_alert["status"] == "active" and set(nodes) <= set(existing_alert["predicted_malicious_nodes"]):
                raise PublicValidationError(f'STATE_CONFLICT: active alert "{existing_id}" in this case already covers all proposed nodes; Use manage_alert with "operation":"update" and "alert_id":"{existing_id}" instead of publishing a duplicate alert.')
    if len(removed) != len(set(removed)) or set(removed) & set(nodes) or not set(removed) <= current.keys():
        raise PublicValidationError("INVALID_ARGUMENT: invalid alert removals; Supply distinct current nodes in \"remove_nodes\" and remove any overlap with \"upsert_nodes\".")
    for key in removed:
        del current[key]
    input_nodes = "nodes" if operation == "publish" else "upsert_nodes"
    for index, patch in enumerate(changed):
        node = {**current.get(patch["node_uuid"], {}), **patch}
        if not node.get("reason") or not node.get("sources"):
            raise PublicValidationError("INVALID_ARGUMENT: a new alert node lacks supporting fields; Supply \"reason\" and \"sources\" for each new alert node.")
        if node.get("attack_stage") is None:
            node.pop("attack_stage", None)
        try:
            nr = source_refs(memory, node["sources"], evidence=True)
        except PublicValidationError as exc:
            field = f"action.arguments.{input_nodes}[{index}].sources"
            raise alert_source_error(memory, case, env, node, current.get(node["node_uuid"]), field, exc) from exc
        if not any(node["node_uuid"] in memory.presented_members[k]["node_uuids"] for k in nr if k in memory.evidence):
            field = f"action.arguments.{input_nodes}[{index}].sources"
            raise alert_source_error(memory, case, env, node, current.get(node["node_uuid"]), field)
        current[node["node_uuid"]] = node
    refs = {source["record_id"] for node in current.values() for source in node["sources"]} & memory.evidence.keys()
    edges = sorted({e for k in refs for e in memory.presented_members[k]["edge_ids"]})
    alert = IncidentAlert(
        alert_id=aid,
        case_id=cid,
        dataset=memory.partition,
        emitted_at=prior["emitted_at"] if prior else now,
        updated_at=now,
        predicted_malicious_nodes=list(current),
        evidence_edges=[env.edge(e) for e in edges],
        anchor_nodes=[],
        evidence_refs=sorted(refs),
        affected_host=env.task.host,
        summary=a.get("summary", (prior or {}).get("summary")),
        version=prior["version"] + 1 if prior else 1,
    ).model_dump()
    alert["nodes"] = list(current.values())
    if removed:
        alert["node_removals"] = deepcopy(a["remove_nodes"])
    if operation == "publish" and "report_number" not in case:
        case["report_number"] = 1 + max((c.get("report_number", 0) for c in memory.cases.values()), default=0)
    memory.alerts[aid] = alert
    memory.alert_history.append(deepcopy(alert))
    case["status"] = "alerted"
    case["provisional_malicious_nodes"] = sorted(
        {n for x in memory.alerts.values() if x["case_id"] == cid and x["status"] == "active" for n in x["predicted_malicious_nodes"]}
    )


def alert_source_error(memory, case, env, node, prior, field, error=None):
    """仅在拒绝时为当前节点查找可直接引用的已有案件证据。"""
    node_uuid = node["node_uuid"]
    attempted = [source["record_id"] for source in node["sources"] if "record_id" in source]
    previous = (source["record_id"] for source in (prior or {}).get("sources", ()) if "record_id" in source)
    case_calls = memory.ledger["case_calls"].get(case["case_id"], ())
    deliveries = (ref for call_id in reversed(case_calls) for ref in memory.ledger["coverage"].get(call_id, {}).get("record_ids", ()))
    available = next((
        ref for ref in chain(attempted, previous, case.get("source_refs", ()), case.get("retained_materials", {}), deliveries)
        if ref in memory.evidence and node_uuid in memory.presented_members.get(ref, {}).get("node_uuids", ())
    ), None)
    detail = f'For {canonical(field)}, node "{node_uuid}" has no usable submitted source list.'
    if error is not None:
        reason = str(error.feedback).partition(": ")[2].partition(";")[0]
        detail += f' Submitted record IDs: {canonical(attempted)}. {reason.rstrip(".")}.'
    else:
        detail += " None of the cited EVs contains this node among its displayed members."
    detail += " Correct only this source list and keep supported nodes, reasons and other fields."
    if available:
        detail += f' A displayed EV containing this node is {canonical({"record_id": available})}. Use it if the displayed event supports the stated role.'
    elif not getattr(env, "ablations", {}).get("no_memory_retrieval"):
        read = {"tool_name": "read_memory", "arguments": {"operation": "evidence", "node_uuid": node_uuid}}
        detail += f' Read saved members and their citable EVs with {canonical(read)} before retrying.'
    else:
        detail += " Read the node's evidence using an available provenance tool before retrying."
    return PublicValidationError(FeedbackText(error.feedback.code if error is not None else "INVALID_REFERENCE", detail, field))


def create_case(memory, env, a, now, evidence, anomalies, cid):
    """从已展示来源建立唯一案件，记录事件起点并设置调查焦点。"""
    if cid in memory.cases or not a["seed_entities"] or not set(a["seed_entities"]) <= env.observed_nodes:
        raise ContractError("invalid_case_seeds")
    if not (evidence or anomalies):
        raise ContractError("case_requires_source")
    cards = [memory.evidence.get(ref, memory.anomalies.get(ref)) for ref in evidence | anomalies]
    memory.cases[cid] = {
        **a,
        "status": "open",
        "version": 1,
        "source_refs": sorted(evidence | anomalies),
        "provisional_malicious_nodes": [],
        "opened_at": now,
        "event_time_start": min([c["event_time_min"] for c in cards if c["event_time_min"] is not None] or [now]),
        "last_review": now,
    }
    memory.focus = cid
    memory.ledger.attach(cid, evidence | anomalies)


def source_refs(memory, sources, *, evidence=False):
    """检查来源唯一、存在且已展示，必要时要求原始证据。"""
    receipts = [s["query_ref"] for s in sources if "query_ref" in s]
    if any(ref not in memory._query_receipts for ref in receipts):
        raise PublicValidationError("source_not_loaded: cite a displayed successful query")
    if len(receipts) != len(set(receipts)):
        raise PublicValidationError("duplicate_source")
    refs = [s["record_id"] for s in sources if "record_id" in s]
    if len(refs) != len(set(refs)):
        raise PublicValidationError("duplicate_source")
    unknown = set(refs) - (memory.evidence.keys() | memory.anomalies.keys())
    if unknown:
        wrong = [(i, source["record_id"]) for i, source in enumerate(sources) if source.get("record_id") in unknown]
        retained = [source["record_id"] for source in sources if source.get("record_id") in memory.presented_records]
        details = ", ".join(f"sources[{i}].record_id={canonical(ref)}" for i, ref in wrong)
        hint = "Replace the indicated entries with displayed EV or ANOM record IDs. Preserve unrelated arguments."
        if retained:
            hint = f"Remove or replace only those entries. Keep these displayed records {canonical(retained)} and all unrelated arguments, including the original question."
        if any(ref.startswith("CALL-") for _, ref in wrong):
            hint += " CALL IDs identify tool executions and are not record_id values."
        field = f"action.arguments.sources[{wrong[0][0]}].record_id"
        raise PublicValidationError(FeedbackText("INVALID_REFERENCE", f"Unknown record IDs at {details}. {hint}", field))
    if not set(refs) <= memory.presented_records:
        raise PublicValidationError("source_not_loaded: read the source record before citing it")
    if evidence and not set(refs) & memory.evidence.keys():
        raise PublicValidationError("source_type_insufficient: cite original event/entity evidence")
    return refs
