"""公开记忆动作的原子领域处理；字段必须被上下文或调度实际消费。"""

from copy import deepcopy

from apt_detection_agent.agent.memory.records import IncidentAlert
from apt_detection_agent.environment.tools.feedback import (
    ContractError,
    PublicValidationError,
    utc_ns,
)


def apply_public(memory, op, env):
    """分派案件、调查或告警更新，返回全部受影响的案件身份。"""
    a = deepcopy(op.arguments.data)
    cid, operation = op.arguments.case_id, op.arguments.operation
    now = env.visible_until
    # 开案从已展示来源推导种子实体；模型无需重复提交可唯一推导的节点列表。
    if op.op == "manage_case" and operation == "open":
        refs = source_refs(memory, a["sources"])
        nodes = sorted(
            {n for ref in refs for n in memory.presented_members[ref]["node_uuids"]}
        )
        create_case(
            memory,
            env,
            {
                "case_id": cid,
                "question": a["question"],
                "priority": a.get("priority", 5),
                "seed_entities": nodes,
            },
            now,
            set(refs) & memory.evidence.keys(),
            set(refs) & memory.anomalies.keys(),
            cid,
        )
        memory.cases[cid]["links"] = []
        return {cid}
    case = memory.case_record(cid)
    handlers = {
        "manage_case": update_case,
        "update_investigation": update_investigation,
        "manage_alert": update_alert,
    }
    handlers[op.op](memory, case, operation, a, env)
    case["version"] += 1
    case["last_review"] = now
    affected = {cid}
    if op.op == "update_investigation" and operation == "link":
        affected.add(a["related_case_id"])
    return affected


def update_case(memory, case, operation, a, env):
    """修改案件问题与优先级，或在任务和结论满足条件后结案。"""
    cid = case["case_id"]
    if operation == "reopen":
        case["status"] = "investigating"
        memory.focus = cid
    elif operation == "update":
        changes = {k: a[k] for k in ("question", "priority") if k in a}
        if not changes:
            raise PublicValidationError("empty_case_update")
        case.update(changes)
    else:
        note = memory.notes.get(a["conclusion_note_id"])
        if not note or note["case_id"] != cid:
            raise PublicValidationError("conclusion_note_not_in_case")
        if any(
            t["case_id"] == cid and t["state"] in {"ready", "waiting"}
            for t in memory.tasks.values()
        ):
            raise PublicValidationError(
                "unfinished_tasks: finish or explicitly cancel unresolved questions"
            )
        if a["outcome"] != "inconclusive" and (
            note.get("judgment") != a["outcome"] or note["status"] != "supported"
        ):
            raise PublicValidationError("conclusion_not_supported")
        if a["outcome"] == "malicious" and not any(
            x["case_id"] == cid and x["status"] == "active"
            for x in memory.alerts.values()
        ):
            raise PublicValidationError("malicious_close_requires_alert")
        case.update(status="closed_" + a["outcome"], conclusion_note_id=note["note_id"])


def update_investigation(memory, case, operation, a, env):
    """更新有来源依据的笔记、任务或双向案件关联。"""
    cid, now = case["case_id"], env.visible_until
    if operation == "note":
        seen = set()
        for item in a["notes"]:
            nid = (
                item.get("note_id") or f"NOTE-{env.decisions:06}-{len(memory.notes):06}"
            )
            if nid in seen:
                raise PublicValidationError("duplicate_note_in_request")
            seen.add(nid)
            old = memory.notes.get(nid, {})
            if item.get("note_id") and (not old or old["case_id"] != cid):
                raise PublicValidationError("note_not_in_case")
            note = {
                "status": "open",
                "judgment": "unknown",
                **old,
                **item,
                "note_id": nid,
                "case_id": cid,
            }
            if "kind" not in note or not note.get("sources"):
                raise PublicValidationError("new_note_requires_kind_and_sources")
            source_refs(
                memory,
                note["sources"],
                evidence=note["kind"] == "finding"
                or (note["judgment"] == "malicious" and note["status"] == "supported"),
            )
            memory.notes[nid] = note
    elif operation == "task":
        tid = a.get("task_id")
        current = memory.tasks.get(case.get("current_task_id"), {})
        if (
            not tid
            and current
            and current["state"] in {"ready", "waiting"}
            and a.get("question", current["question"]) == current["question"]
        ):
            tid = current["task_id"]
        old = memory.tasks.get(tid, {})
        if tid and (not old or old["case_id"] != cid):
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
        if any(
            h not in memory.notes
            or memory.notes[h]["case_id"] != cid
            or memory.notes[h]["kind"] != "hypothesis"
            for h in task.get("hypothesis_ids", [])
        ):
            raise PublicValidationError("hypothesis_not_in_case")
        if task["state"] == "waiting":
            if not task.get("wake") or not task.get("reason"):
                raise PublicValidationError("waiting_requires_wake_and_reason")
            wake = task["wake"]
            if "after" in wake and utc_ns(wake["after"]) <= now:
                raise PublicValidationError("wake_must_be_future")
            if "node_uuid" in wake and wake["node_uuid"] not in env.observed_nodes:
                raise PublicValidationError("wake_node_not_observed")
            task["waiting_since"] = now
            task.pop("wake_matches", None)
        else:
            task.pop("wake", None)
            task.pop("waiting_since", None)
        if task["state"] == "cancelled" and not task.get("reason"):
            raise PublicValidationError("cancel_requires_reason")
        if task["state"] == "done":
            note = memory.notes.get(task.get("completion_note_id"))
            if not note or note["case_id"] != cid:
                raise PublicValidationError("completion_note_missing")
        memory.tasks[tid] = task
        case["current_task_id"] = tid
    else:
        other = memory.case_record(a["related_case_id"])
        if other["case_id"] == cid:
            raise PublicValidationError("self_link")
        source_refs(memory, a["sources"])
        other["version"] += 1
        other["last_review"] = now
        for left, right in ((case, other), (other, case)):
            links = left.setdefault("links", [])
            links[:] = [x for x in links if x["related_case_id"] != right["case_id"]]
            links.append(
                {
                    "related_case_id": right["case_id"],
                    "reason": a["reason"],
                    "sources": a["sources"],
                }
            )


def update_alert(memory, case, operation, a, env):
    """核对逐节点原始依据，发布、修改或撤回告警并更新案件判断。"""
    cid, now = case["case_id"], env.visible_until
    aid = a.get("alert_id") or f"ALERT-{env.decisions:06}-{len(memory.alerts):06}"
    prior = memory.alerts.get(aid)
    if operation != "publish" and (
        not prior or prior["case_id"] != cid or prior["status"] != "active"
    ):
        raise PublicValidationError("invalid_alert_transition")
    if operation == "retract":
        alert = {
            **prior,
            "status": "retracted",
            "updated_at": now,
            "version": prior["version"] + 1,
            "retraction_reason": a["reason"],
        }
    else:
        nodes = [n["node_uuid"] for n in a["nodes"]]
        if len(nodes) != len(set(nodes)) or not set(nodes) <= env.observed_nodes:
            raise PublicValidationError("invalid_alert_nodes")
        refs = set()
        for node in a["nodes"]:
            nr = source_refs(memory, node["sources"], evidence=True)
            if not any(
                node["node_uuid"] in memory.presented_members[k]["node_uuids"]
                for k in nr
                if k in memory.evidence
            ):
                raise PublicValidationError("node_not_supported")
            refs.update(set(nr) & memory.evidence.keys())
        edges = sorted(
            {e for k in refs for e in memory.presented_members[k]["edge_ids"]}
        )
        alert = IncidentAlert(
            alert_id=aid,
            case_id=cid,
            dataset=memory.partition,
            emitted_at=prior["emitted_at"] if prior else now,
            updated_at=now,
            predicted_malicious_nodes=nodes,
            evidence_edges=[env.edge(e) for e in edges],
            anchor_nodes=[],
            evidence_refs=sorted(refs),
            affected_host=env.task.host,
            summary=a["summary"],
            version=prior["version"] + 1 if prior else 1,
        ).model_dump()
        alert["nodes"] = a["nodes"]
    if operation == "publish" and "report_number" not in case:
        case["report_number"] = 1 + max(
            (c.get("report_number", 0) for c in memory.cases.values()), default=0
        )
    memory.alerts[aid] = alert
    memory.alert_history.append(deepcopy(alert))
    case["status"] = "alerted" if operation != "retract" else "investigating"
    case["provisional_malicious_nodes"] = sorted(
        {
            n
            for x in memory.alerts.values()
            if x["case_id"] == cid and x["status"] == "active"
            for n in x["predicted_malicious_nodes"]
        }
    )


def create_case(memory, env, a, now, evidence, anomalies, cid):
    """从已展示来源建立唯一案件，记录事件起点并设置调查焦点。"""
    if (
        cid in memory.cases
        or not a["seed_entities"]
        or not set(a["seed_entities"]) <= env.observed_nodes
    ):
        raise ContractError("invalid_case_seeds")
    if not (evidence or anomalies):
        raise ContractError("case_requires_source")
    cards = [
        memory.evidence.get(ref, memory.anomalies.get(ref))
        for ref in evidence | anomalies
    ]
    memory.cases[cid] = {
        **a,
        "status": "open",
        "version": 1,
        "source_refs": sorted(evidence | anomalies),
        "provisional_malicious_nodes": [],
        "opened_at": now,
        "event_time_start": min(
            [c["event_time_min"] for c in cards if c["event_time_min"] is not None]
            or [now]
        ),
        "last_review": now,
    }
    memory.focus = cid


def source_refs(memory, sources, *, evidence=False):
    """检查来源唯一、存在且已展示，必要时要求原始证据。"""
    refs = [s["record_id"] for s in sources]
    if len(refs) != len(set(refs)):
        raise PublicValidationError("duplicate_source")
    if not set(refs) <= memory.evidence.keys() | memory.anomalies.keys():
        raise PublicValidationError("source_not_found")
    if not set(refs) <= memory.presented_records:
        raise PublicValidationError(
            "source_not_loaded: read the source record before citing it"
        )
    if evidence and not set(refs) & memory.evidence.keys():
        raise PublicValidationError(
            "source_type_insufficient: cite original event/entity evidence"
        )
    return refs
