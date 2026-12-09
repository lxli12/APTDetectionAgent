"""从实际交付维护查询覆盖、独立处置裁决及可延期的调查义务。"""

import copy

from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES
from apt_detection_agent.utils.storage import digest


class InvestigationLedger(dict):
    """保存可序列化领域状态，按调用和案件索引增量处理而不扫描事件。"""

    def __init__(self, state=None):
        """初始化账本或从快照重建，不持有环境及记忆的共享引用。"""
        super().__init__(copy.deepcopy(state) if state is not None else {
            "coverage": {}, "case_calls": {}, "record_calls": {}, "reviewed_delivery_counts": {},
            "dirty_cases": {}, "obligations": {}, "reviews": {}, "approved_alerts": {}, "obligation_alert_reviews": {},
        })

    def touch(self, case_ids):
        """只标记本次实际发生调查变化的案件，供切窗批量处置。"""
        for cid in case_ids:
            self["dirty_cases"][cid] = True

    def attach(self, case_id, record_ids):
        """开案时通过来源倒排索引关联先前已交付查询。"""
        calls = self["case_calls"].setdefault(case_id, [])
        for record_id in record_ids:
            for call_id in self["record_calls"].get(record_id, []):
                if call_id not in calls:
                    calls.append(call_id)
        self.touch([case_id])

    def observe_delivery(self, memory, receipt):
        """消费本次最终交付，不把后台候选、未读目录或失败调用当作证据。"""
        if not memory.queries or not receipt.get("conversation"):
            return
        query = memory.queries[-1]
        call_id = query.get("call_id")
        if query.get("status") != "ok" or not call_id:
            return
        if query.get("tool") == "read_memory":
            action = query.get("resolved_action") or {"tool_name": query["tool"], "arguments": query.get("arguments", {})}
            for obligation in self["obligations"].values():
                if obligation["status"] != "open" or obligation["completion_kind"] != "action":
                    continue
                if action_key(obligation["expected_action"]) == action_key(action):
                    qref = action.get("arguments", {}).get("query_ref")
                    sources = [{"query_ref": qref}] if qref else [{"record_id": key} for key in sorted(receipt.get("records", ()))]
                    obligation.update(status="resolved", resolution_sources=sources, resolution_call_id=call_id, resolved_at=query["visible_until_exclusive"])
                    self.touch([obligation["case_id"]])
            return
        if query.get("tool") not in {
            "query_entity_events", "read_audit_events", "query_detector", "search_observed_entities", "read_detail",
        }:
            return
        observed = receipt["observation"]
        payload = observed.get("payload", {})
        action = query.get("resolved_action") or {"tool_name": query["tool"], "arguments": query.get("arguments", {})}
        row = {
            "call_id": call_id, "case_id": query.get("case_id"), "action": copy.deepcopy(action),
            "visible_until_exclusive": query["visible_until_exclusive"],
            "record_ids": sorted(receipt["records"]), "page": copy.deepcopy(observed.get("page", {})),
            "selection": copy.deepcopy(payload.get("selection", {})),
            "directories": {key: copy.deepcopy(payload[key]) for key in ("overview", "lineage", "peers", "query_range", "distribution") if key in payload},
        }
        self["coverage"][call_id] = row
        for record_id in row["record_ids"]:
            calls = self["record_calls"].setdefault(record_id, [])
            if call_id not in calls:
                calls.append(call_id)
        cid = row["case_id"]
        if cid in memory.cases:
            calls = self["case_calls"].setdefault(cid, [])
            # 同一调用的新片段也是一次交付，不能被先前通过的处置游标跳过。
            calls.append(call_id)
            self.touch([cid])
        raw_page = query.get("page") or {}
        for obligation in self["obligations"].values():
            if obligation["status"] != "open" or obligation["completion_kind"] != "action":
                continue
            selection = row["selection"]
            target = obligation.get("delivery_target")
            material = action["arguments"].get("result_ref")
            raw = bool(material and material == obligation.get("raw_source_ref"))
            selected = bool(material and material == obligation.get("selected_ref"))
            matches = action_key(obligation["expected_action"]) == action_key(action)
            continuing_source = bool(obligation.get("raw_source_ref") and selection.get("source_ref") == obligation["raw_source_ref"])
            continuing_page = bool(target and target.get("query_id") and target["query_id"] == raw_page.get("query_id"))
            if not (matches or continuing_source or continuing_page or raw or selected):
                continue
            if selection.get("source_ref") and matches:
                obligation["raw_source_ref"] = selection["source_ref"]
                obligation["selected_ref"] = selection.get("selected_ref")
                if selection.get("raw_read"):
                    obligation["raw_read"] = copy.deepcopy(selection["raw_read"])
            deferred = bool(payload.get("fragment") or row["page"].get("records_deferred"))
            if deferred:
                obligation["requires_raw_delivery"] = True
                continue
            if raw or selected:
                if selected and obligation.get("requires_raw_delivery"):
                    continue
                # 这里只读原先请求对应的冻结候选页，不扩大到底层查询的所有后续页。
                target = {"query_id": raw_page.get("query_id"), "start": 1 if raw_page.get("total") else 0, "end": raw_page.get("total", 0)}
            elif selection:
                if selection.get("selection_complete") is False:
                    continue
                if selection.get("delivery_complete") is False:
                    obligation["pending_selected_delivery"] = True
                    continue
                reused = selection.get("feedback", {}).get("code") == "RESULT_REUSED"
                if obligation.get("pending_selected_delivery") or obligation.get("requires_raw_delivery") or (reused and not matches):
                    continue
                target = {key: raw_page[key] for key in ("query_id", "start", "end") if key in raw_page}
            else:
                if target is None:
                    target = obligation["delivery_target"] = {key: raw_page[key] for key in ("query_id", "start", "end") if key in raw_page}
            if target.get("start") and target.get("query_id"):
                intervals = memory.presented_pages.get(target["query_id"], [])
                if not any(first <= target["start"] and last >= target["end"] for first, last in intervals):
                    continue
            sources = ([{"query_ref": call_id}] if call_id in memory._query_receipts else [{"record_id": key} for key in row["record_ids"]])
            obligation.update(status="resolved", resolution_sources=sources, resolution_call_id=call_id, resolved_at=row["visible_until_exclusive"])
            self.touch([obligation["case_id"]])

    def coverage(self, case_id, *, unreviewed=False):
        """按案件索引读取交付目录，处置复核只展开上次通过后新增的交付。"""
        calls = self["case_calls"].get(case_id, [])
        start = self["reviewed_delivery_counts"].get(case_id, 0) if unreviewed else 0
        return [self["coverage"][key] for key in dict.fromkeys(calls[start:])]

    def handoff_coverage(self, queries):
        """从已有交付账本投影指定查询的覆盖事实，不推断候选已经逐一调查。"""
        rows = []
        for query in queries:
            row = self["coverage"].get(query.get("call_id"))
            if row is None:
                continue
            selection = row["selection"]
            rows.append({
                "query_ref": row["call_id"], "action": copy.deepcopy(row["action"]),
                "page": copy.deepcopy(row["page"]),
                "selection": {key: copy.deepcopy(selection[key]) for key in (
                    "source_page", "reading_progress", "selected_count", "source_complete", "selection_complete", "source_continuation",
                ) if key in selection},
            })
        return rows

    def evidence_scope(self, sources, memory):
        """展示引用材料的范围，不把材料涉及的实体等同于已验证结论。"""
        calls = set()
        records = []
        for source in sources:
            if "record_id" in source:
                key = source["record_id"]
                members = memory.presented_members.get(key, {})
                records.append({"record_id": key, "displayed_nodes": len(members.get("node_uuids", [])), "displayed_events": len(members.get("edge_ids", []))})
                calls.update(self["record_calls"].get(key, []))
            elif "query_ref" in source:
                calls.add(source["query_ref"])
        return {"records": records, "queries": [
            {"query_ref": key, "action": self["coverage"][key]["action"],
             "visible_until_exclusive": self["coverage"][key]["visible_until_exclusive"]}
            for key in sorted(calls) if key in self["coverage"]
        ]}

    def note_view(self, note, memory):
        """为焦点、检索和任务回读复用同一引用范围投影。"""
        return {**copy.deepcopy(note), "evidence_scope": self.evidence_scope(note.get("sources", []), memory)}

    def visible_obligations(self):
        """保留全局未决和延期入口，焦点切换不代表义务已经解决。"""
        return [
            {**{key: copy.deepcopy(value) for key, value in row.items() if key not in {"expected_action", "delivery_target"}}, "case_read": {"tool_name": "read_memory", "arguments": {"operation": "case", "case_id": row["case_id"]}},
             "reopen": {"tool_name": "manage_case", "arguments": {"operation": "reopen", "case_id": row["case_id"]}}}
            for row in self["obligations"].values() if row["status"] in {"open", "deferred"}
        ]

    def blockers(self, now, case_ids=None):
        """只阻断已审查且当前可执行的动作义务，不把覆盖不足升级为检查。"""
        return [row for row in self["obligations"].values()
                if row["status"] == "open" and row["completion_kind"] == "action"
                and row["required_until"] <= now and (case_ids is None or row["case_id"] in case_ids)]

    def transition(self, case_id, operation, outcome=None, reason=None):
        """显式未决结案延期义务，重开案件恢复义务但不产生新判断。"""
        for row in self["obligations"].values():
            if row["case_id"] != case_id:
                continue
            if outcome == "inconclusive" and row["status"] == "open":
                row.update(status="deferred", defer_reason=reason)
            elif operation == "reopen" and row["status"] == "deferred":
                row["status"] = "open"
                row.pop("defer_reason", None)
        self.touch([case_id])

    def confirm_alerts(self, alerts, review_key):
        """只保存通过告警复核的具体版本，普通活动告警不自动取得解除权限。"""
        for alert in alerts:
            self["approved_alerts"][alert["alert_id"]] = {"case_id": alert["case_id"], "version": alert["version"], "review_key": review_key}

    def approved_alerts(self, memory, case_id):
        """按版本关联已提交或本次已复核的告警，不逐节点重复校验。"""
        return [copy.deepcopy(alert) for aid, alert in memory.alerts.items()
                if alert["case_id"] == case_id and alert["status"] == "active"
                and self["approved_alerts"].get(aid, {}).get("version") == alert["version"]]

    def alert_profile(self, memory, case_id):
        """以具体复核裁决身份判断变化，纯摘要修改不反复触发豁免审查。"""
        return {aid: marker["review_key"] for aid, marker in self["approved_alerts"].items()
                if marker["case_id"] == case_id and (alert := memory.alerts.get(aid))
                and alert["status"] == "active" and marker["version"] == alert["version"]}

    def reconsider_cases(self, memory):
        """新通过复核的有效告警允许重审旧义务，不自动消除任何义务。"""
        owners = {row["case_id"] for row in self["obligations"].values() if row["status"] == "open"}
        return {cid for cid in owners if (profile := self.alert_profile(memory, cid))
                and profile != self["obligation_alert_reviews"].get(cid, {})}

    def candidates(self, memory, advancing, operations):
        """基于预演后的状态选择处置对象，空切窗同样检查本轮变化案件。"""
        closing = {op.arguments.case_id for op in operations
                   if op.op == "manage_case" and op.arguments.operation == "close" and op.arguments.data.get("outcome") == "benign"}
        if not advancing:
            return sorted(closing)
        return sorted(closing | {cid for cid in self["dirty_cases"]
                                if cid in memory.cases and memory.cases[cid]["status"] not in CLOSED_CASE_STATUSES})

    def review_key(self, proposals, coverage):
        """对结论、交付及义务状态共同取键，不把相同记录的新交付误作旧审查。"""
        return digest([proposals, coverage])

    def apply_review(self, review, expected_actions, key, now):
        """保存有效裁决及独立义务；允许开放交接不等于确认良性。"""
        for result in review["cases"]:
            cid = result["case_id"]
            for item, expected in zip(result["obligations"], expected_actions[cid]):
                oid = "OBL-" + digest([cid, item["question"], expected])[7:27]
                old = self["obligations"].get(oid, {})
                self["obligations"][oid] = {
                    **old, **copy.deepcopy(item), "obligation_id": oid, "case_id": cid, "origin": key,
                    "expected_action": expected, "required_until": (expected or {}).get("arguments", {}).get("time_range", {}).get("end", now),
                    "status": "open", "created_at": old.get("created_at", now),
                }
            for release in result["release_obligations"]:
                row = self["obligations"][release["obligation_id"]]
                row.update(status="waived", waiver_reason=release["reason"], resolution_sources=copy.deepcopy(release["basis_sources"]), resolution_review=key, resolved_at=now)
            if result["verdict"] == "allow":
                for row in self["obligations"].values():
                    if row["case_id"] == cid and row["status"] == "open" and row["completion_kind"] == "judgment":
                        row.update(status="resolved", resolved_at=now, resolution_review=key)
                self["dirty_cases"].pop(cid, None)
                self["reviewed_delivery_counts"][cid] = len(self["case_calls"].get(cid, []))


def action_key(action):
    """比较已解析的冻结动作范围，不受等价 time 表达方式影响。"""
    return digest({"tool_name": action["tool_name"], "arguments": {key: value for key, value in action["arguments"].items() if key != "time"}})
