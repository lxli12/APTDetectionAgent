"""公开记忆动作的原子领域处理；字段必须被上下文或调度实际消费。"""

# 模块关系：控制器先校验引用和事务边界；本模块再执行案件管理、调查记录或告警操作；成功由控制器统一发布版本，失败由外层回滚。

from copy import deepcopy

from env.schemas import IncidentAlert
from env.tools.feedback import PublicValidationError


# 用途：校验来源 ID 无重复、已存在且已展示；evidence=True 时至少包含一条原始证据。
# 输入：memory：调查记忆控制器或其受限视图。
#       sources：模型提交的来源条目列表，每项用 record_id 引用证据。
#       evidence：是否要求来源至少含一条原始证据卡，不能只引用异常评分；默认 False。
# 返回：按输入顺序返回 record_id 列表；不修改记忆。
def source_refs(memory, sources, *, evidence=False):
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


# 用途：执行 manage_case、update_investigation 或 manage_alert 的具体状态变更；由控制器提供原子性。
# 输入：memory：调查记忆控制器或其受限视图。
#       op：一个由校验层生成的内部记忆操作。
#       env：实现 Environment 合同的当前调查环境。
# 返回：None。
def apply_public(memory, op, env):
    a = deepcopy(op.arguments.data)
    cid, operation = op.arguments.case_id, op.arguments.operation
    now = env.visible_until
    # 开案从已展示来源推导种子实体；模型无需重复提交可唯一推导的节点列表。
    if op.op == "manage_case" and operation == "open":
        refs = source_refs(memory, a["sources"])
        nodes = sorted(
            {n for ref in refs for n in memory.presented_members[ref]["node_uuids"]}
        )
        memory._open_case(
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
        return
    case = memory._case(cid)
    if op.op == "manage_case":
        if operation == "update":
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
            case.update(
                status="closed_" + a["outcome"], conclusion_note_id=note["note_id"]
            )
    # 调查内容分为笔记、任务与案件关联；任务只引用笔记 ID，不维护反向重复字段。
    elif op.op == "update_investigation":
        if operation == "note":
            seen = set()
            for item in a["notes"]:
                nid = (
                    item.get("note_id")
                    or f"NOTE-{env.decisions:06}-{len(memory.notes):06}"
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
                    or (
                        note["judgment"] == "malicious"
                        and note["status"] == "supported"
                    ),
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
                from apt_agent.validation import utc_ns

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
            other = memory._case(a["related_case_id"])
            if other["case_id"] == cid:
                raise PublicValidationError("self_link")
            source_refs(memory, a["sources"])
            for left, right in ((case, other), (other, case)):
                links = left.setdefault("links", [])
                links[:] = [
                    x for x in links if x["related_case_id"] != right["case_id"]
                ]
                links.append(
                    {
                        "related_case_id": right["case_id"],
                        "reason": a["reason"],
                        "sources": a["sources"],
                    }
                )
    else:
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
    case["version"] += 1
    case["last_review"] = now
