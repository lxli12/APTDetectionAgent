"""从实际交付维护查询覆盖、独立处置裁决及可延期的调查义务。"""

import copy

from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES, RecordChanges
from apt_detection_agent.environment.tools.interface import fragment_coverage_key
from apt_detection_agent.utils.storage import digest


class InvestigationLedger(dict):
    """保存可序列化领域状态，按调用和案件索引增量处理而不扫描事件。"""

    def __init__(self, state=None):
        """初始化账本或从快照重建，不持有环境及记忆的共享引用。"""
        super().__init__(copy.deepcopy(state) if state is not None else {
            "coverage": {}, "case_calls": {}, "record_calls": {}, "reviewed_delivery_counts": {},
            "dirty_cases": {}, "obligations": {}, "reviews": {},
        })

    def touch(self, case_ids):
        """只标记本次实际发生调查变化的案件，供切窗批量处置。"""
        for cid in case_ids:
            self["dirty_cases"][cid] = True

    def attach(self, case_id, record_ids):
        """开案时通过来源倒排索引关联先前已交付查询。"""
        calls = self["case_calls"][case_id] = list(self["case_calls"].get(case_id, ()))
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
        if query.get("status") != "ok" or not call_id or (query.get("page") or {}).get("reused"):
            return
        observed = receipt["observation"]
        payload = observed.get("payload", {})
        if query.get("tool") == "read_memory" and not payload.get("selection"):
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
            "query_entity_events", "read_audit_events", "query_detector", "search_observed_entities", "read_detail", "read_memory",
        }:
            return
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
            pending = obligation.get("pending_selection_pages", {})
            selected = bool(material and (material == obligation.get("selected_ref") or material in pending))
            selection_batch = bool(selection.get("source_ref") and "selection_complete" in selection
                                   and not (material and material in (selection["source_ref"], selection.get("selected_ref"))))
            resumed = bool(selection_batch and selection.get("reused_from") and selection["reused_from"] == obligation.get("raw_source_ref"))
            matches = action_key(obligation["expected_action"]) == action_key(action)
            continuing_source = bool(obligation.get("raw_source_ref") and selection.get("source_ref") == obligation["raw_source_ref"])
            continuing_page = bool(target and target.get("query_id") and target["query_id"] == raw_page.get("query_id"))
            expected_args = obligation["expected_action"]["arguments"]
            same_fragment = bool(expected_args.get("fragment_ref") and expected_args.get("fragment_ref") == action["arguments"].get("fragment_ref") and expected_args.get("path", []) == action["arguments"].get("path", []))
            if not (matches or resumed or continuing_source or continuing_page or raw or selected or same_fragment):
                continue
            reused = selection.get("feedback", {}).get("code") == "RESULT_REUSED"
            if selection_batch and (matches or resumed) and not reused:
                obligation["raw_source_ref"] = selection["source_ref"]
                obligation["selected_ref"] = selection.get("selected_ref")
                obligation["selection_complete"] = selection["selection_complete"]
                if selection.get("resume_selection"):
                    obligation["resume_selection"] = copy.deepcopy(selection["resume_selection"])
                else:
                    obligation.pop("resume_selection", None)
                if selection.get("raw_read"):
                    obligation["raw_read"] = copy.deepcopy(selection["raw_read"])
                if selection.get("delivery_complete") is False:
                    pending[selection["selected_ref"]] = copy.deepcopy(row["page"]["next_read"])
                    obligation["pending_selection_pages"] = pending
                if pending or obligation.get("resume_selection"):
                    obligation["next_action"] = copy.deepcopy(next(iter(pending.values())) if pending else obligation["resume_selection"])
            fragment = payload.get("fragment") or {}
            if target is None and matches and obligation.get("page_scope") and raw_page.get("query_id"):
                scope = obligation["page_scope"]
                target = obligation["delivery_target"] = {"query_id": raw_page["query_id"], "start": scope["start"], "end": scope["end"]}
            deferred = bool(fragment or row["page"].get("records_deferred"))
            if same_fragment and fragment.get("total") is not None:
                key = fragment_coverage_key(expected_args["fragment_ref"], expected_args.get("path", []))
                if not any(lo <= expected_args.get("offset", 0) and hi >= fragment["total"] for lo, hi in memory.presented_pages.get(key, ())):
                    continue
                deferred = False
            if deferred:
                obligation["requires_raw_delivery"] = True
                continue
            if raw or selected:
                if selected and obligation.get("requires_raw_delivery"):
                    continue
                # 这里只读原先请求对应的冻结候选页，不扩大到底层查询的所有后续页。
                target = {"query_id": raw_page.get("query_id"), "start": 1 if raw_page.get("total") else 0, "end": raw_page.get("total", 0)}
            elif selection:
                if reused or selection.get("selection_complete") is False or pending or obligation.get("requires_raw_delivery"):
                    continue
                target = {key: raw_page[key] for key in ("query_id", "start", "end") if key in raw_page}
            else:
                if target is None:
                    target = obligation["delivery_target"] = {key: raw_page[key] for key in ("query_id", "start", "end") if key in raw_page}
            if target.get("start") and target.get("query_id"):
                intervals = memory.presented_pages.get(target["query_id"], [])
                if not any(first <= target["start"] and last >= target["end"] for first, last in intervals):
                    page = row["page"]
                    if selected and material in pending and page.get("next_read"):
                        pending[material] = copy.deepcopy(page["next_read"])
                        obligation["next_action"] = copy.deepcopy(next(iter(pending.values())))
                    if obligation.get("page_scope") and page.get("next_read") and target["start"] <= page.get("end", 0) < target["end"] and any(first <= target["start"] and last >= page["end"] for first, last in intervals):
                        obligation["next_action"] = copy.deepcopy(page["next_read"])
                    continue
            if selected:
                pending.pop(material, None)
                if pending or obligation.get("selection_complete") is False:
                    if pending or obligation.get("resume_selection"):
                        obligation["next_action"] = copy.deepcopy(next(iter(pending.values())) if pending else obligation["resume_selection"])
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
                "displayed_record_count": len(row["record_ids"]),
                "selection": {key: copy.deepcopy(selection[key]) for key in (
                    "source_page", "reading_progress", "selected_count", "source_complete", "selection_complete",
                    "delivery_complete", "resume_selection", "source_continuation", "raw_read",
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
        for oid, row in self["obligations"].items():
            if row["case_id"] != case_id:
                continue
            if outcome == "inconclusive" and row["status"] == "open":
                row = self._editable_obligation(oid)
                row.update(status="deferred", defer_reason=reason)
            elif operation == "reopen" and row["status"] == "deferred":
                row = self._editable_obligation(oid)
                row["status"] = "open"
                row.pop("defer_reason", None)
        self.touch([case_id])

    def candidates(self, memory, advancing, closing):
        """基于预演后的状态选择处置对象，空切窗同样检查本轮变化案件。"""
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
            if result["verdict"] == "allow":
                for oid, row in self["obligations"].items():
                    if row["case_id"] == cid and row["status"] == "open" and row["completion_kind"] == "judgment":
                        row = self._editable_obligation(oid)
                        row.update(status="resolved", resolved_at=now, resolution_review=key)
                self["dirty_cases"].pop(cid, None)
                self["reviewed_delivery_counts"][cid] = len(self["case_calls"].get(cid, []))


    def _editable_obligation(self, oid):
        """在预演首次原地修改义务时隔离该条记录。"""
        rows = self["obligations"]
        if isinstance(rows, RecordChanges) and oid not in rows.writes:
            rows[oid] = copy.deepcopy(rows[oid])
        return rows[oid]


def action_key(action):
    """比较已解析的冻结动作范围，不受等价 time 表达方式影响。"""
    return digest({"tool_name": action["tool_name"], "arguments": {key: value for key, value in action["arguments"].items() if key != "time"}})
