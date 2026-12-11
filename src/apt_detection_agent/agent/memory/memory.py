"""当前调查记录、分页读视图、原子记忆事务与任务唤醒。"""

from __future__ import annotations

from apt_detection_agent.environment.tools.interface import detail_arguments

import copy
import json
from collections import ChainMap
from contextlib import ExitStack

from pydantic import BaseModel, ConfigDict, Field

from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES, RECORD_COLLECTIONS, RecordChanges, append_versions, rebuild_views, record_heads
from apt_detection_agent.agent.memory.retrieval import MemoryIndex, memory_page, read_memory
from apt_detection_agent.agent.memory.triggers import TriggerIndex, TriggerLimits, subscriptions, wake_view
from apt_detection_agent.agent.memory.updates import apply_public
from apt_detection_agent.agent.memory.ledger import InvestigationLedger
from apt_detection_agent.environment.tools.feedback import ContractError, PublicValidationError, validate_references
from apt_detection_agent.utils.configuration import agent_defaults
from apt_detection_agent.utils.storage import digest


QUERY_TOOLS = {"query_entity_events", "read_audit_events", "query_detector", "search_observed_entities"}


class RetrievalConfig(BaseModel):
    """定义全文检索命中片段的长度。"""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    snippet_tokens: int = Field(gt=0, le=64)


class MemoryController:
    """管理调查记录、可见证据、检索分页、原子更新和唤醒状态。"""

    def __init__(self, run_id, partition, trigger_limits=None, retrieval=None):
        """初始化独立运行的调查存储与唯一配置来源。"""
        self.run_id, self.partition = run_id, partition
        self.retrieval = RetrievalConfig.model_validate({**agent_defaults()["memory"]["retrieval"], **(retrieval or {})}).model_dump()
        self.trigger_limits = TriggerLimits.model_validate(trigger_limits or {}).model_dump()
        self._trigger_index = TriggerIndex()
        self._search = MemoryIndex()
        self.committed_decisions = {}
        self.version = 0
        self.focus = None
        self.review_matches = {}
        self.ledger = InvestigationLedger()
        self.cases = {}
        self.summaries = {}
        self.query_pages = {}
        self.page_keys = {}
        self.presented_pages = {}
        self.notes = {}
        self.tasks = {}
        self.presented_records = set()
        self.presented_members = {}
        self.material_views = {}
        self.delivery_sources = {}
        self.alerts = {}
        self.evidence = {}
        self.anomalies = {}
        self.history = []
        self.investigation_records = []
        self._record_heads = {}
        self.alert_history = []
        self.queries = []
        self._query_receipts = {}
        self.initial_message = None
        self.public_state = {}
        self.window_start_index = 0
        self.provisional_snapshots = []

    def ingest(self, env):
        """接收环境已产生的证据与异常卡，拒绝同身份内容变更。"""
        changed = False
        for kind in ("evidence", "anomalies"):
            store = getattr(self, kind)
            for key, card in getattr(env, kind).items():
                if key in store:
                    if store[key] != card.model_dump():
                        raise ValueError("immutable observation identity changed")
                    continue
                changed = True
                store[key] = card.model_dump()
                self._search.put(key, kind, store[key])
        if changed:
            self.version += 1

    def transaction(self, operations, env, context_ids, decision_id, step_index=None):
        """幂等提交整组记忆更新并发布所有受影响案件；失败时恢复原状态。"""
        projected = self.preview(operations, env, context_ids, decision_id, step_index)
        self.commit_preview(projected)

    def preview(self, operations, env, context_ids, decision_id, step_index=None):
        """为本次写入建立增量视图；原证据、历史和检索索引均无需复制。"""
        projected = copy.copy(self)
        projected._base_version = self.version
        projected._search = None
        projected._affected_cases = set()
        projected._trigger_changes = None
        projected._prediction_header = None
        for name in (*RECORD_COLLECTIONS, "_record_heads", "committed_decisions"):
            setattr(projected, name, RecordChanges(getattr(self, name)))
        for name in ("history", "investigation_records", "alert_history", "provisional_snapshots"):
            setattr(projected, name, [])
        projected.ledger = copy.copy(self.ledger)
        for name in ("case_calls", "dirty_cases", "obligations", "reviewed_delivery_counts", "reviews"):
            projected.ledger[name] = RecordChanges(self.ledger[name])
        projected._stage_operations(operations, env, context_ids, decision_id, step_index, len(self.investigation_records))
        return projected

    def _stage_operations(self, operations, env, context_ids, decision_id, step_index, record_offset):
        """在同一增量视图中依次应用整批操作并生成新增版本。"""
        if not operations:
            return
        operation_hash = digest([op.model_dump() for op in operations])
        if decision_id in self.committed_decisions:
            if self.committed_decisions[decision_id] != operation_hash:
                raise ContractError("decision_id_reused_with_different_memory_operations")
            return
        affected_cases, disposition_cases = set(), set()
        for index, op in enumerate(operations):
            try:
                self._refs(op, context_ids)
                touched = apply_public(self, op, env)
                affected_cases.update(touched)
                if op.op != "manage_alert":
                    disposition_cases.update(touched)
            except (ContractError, PublicValidationError) as exc:
                raise PublicValidationError(exc, field=f"action.arguments.updates[{index}]" if len(operations) > 1 else None) from exc
            self.version += 1
            self.history.append({"version": self.version, "decision_id": decision_id, "operation": op.model_dump()})
        if not getattr(env, "ablations", {}).get("no_event_wakeup"):
            self._trigger_changes = self._trigger_index.prepare_sync(
                list(subscriptions(self.alerts, self.tasks)), env.visible_until, self.trigger_limits, env.observed_nodes
            )
        self._affected_cases = affected_cases
        append_versions(self.investigation_records, self, source=decision_id, event_time=env.visible_until, case_ids=affected_cases, offset=record_offset)
        self.ledger.touch(disposition_cases)
        self.committed_decisions[decision_id] = operation_hash
        self._prediction_header = {
            "run_id": self.run_id,
            "step_index": env.decisions if step_index is None else step_index,
            "decision_id": decision_id,
            "call_id": f"CALL-{env.calls + 1:06}",
            "event_time": env.visible_until,
        }

    def _prediction_snapshot(self, header):
        """仅在提交时生成现有评估报告需要的全案预测。"""
        return {
            **header,
            "predicted_incidents": [
                sorted(case["provisional_malicious_nodes"]) for case in self.cases.values()
                if case["status"] not in CLOSED_CASE_STATUSES and case["provisional_malicious_nodes"]
            ],
            "evidence_refs_by_case": {
                cid: sorted({
                    source["record_id"] for note in self.notes.values() if note["case_id"] == cid
                    for source in note["sources"] if source.get("record_id") in self.evidence
                })
                for cid in self.cases
            },
            "anomaly_refs_by_case": {
                cid: [ref for ref in case["source_refs"] if ref in self.anomalies]
                for cid, case in self.cases.items()
            },
        }

    def wake(self, env):
        """仅匹配新释放窗口；命中为复查线索，不生成恶意判断。"""
        result = env.match_triggers(self._trigger_index.records)
        self._trigger_index = TriggerIndex(result["records"])
        matches = result["matches"]
        self.review_matches = matches
        for cid, hits in matches.items():
            hits = [{**hit, "window_start": env.manifest["window_start"], "window_end": env.manifest["window_end"]} for hit in hits]
            matches[cid] = hits
            for hit in hits:
                owner = result["records"][hit["trigger_id"]]["owner"]
                if owner.startswith("task:"):
                    task = self.tasks[owner.removeprefix("task:")]
                    task["state"] = "ready"
                    task.setdefault("wake_matches", []).append(wake_view(hit))
                    task.pop("wake", None)
                    task.pop("waiting_since", None)
            self.cases[cid].update(wake_reasons=sorted({h["wake_reason"] for h in hits}), wake_matches=[wake_view(hit) for hit in hits])
            self.version += 1
        if matches:
            self._publish_views("trigger", env.visible_until, set(matches))
        return matches

    def snapshot(self):
        """保存领域状态与触发记录，派生索引在恢复时重建。"""
        return {
            **copy.deepcopy(
                {k: v for k, v in vars(self).items() if k not in {"_trigger_index", "_record_heads", "_search", "_query_receipts", "presented_records"}}
            ),
            "presented_records": sorted(self.presented_records),
            "trigger_records": copy.deepcopy(self._trigger_index.records),
        }

    def restore(self, data):
        """校验运行身份与当前合同，恢复状态并重建版本和触发索引。"""
        if data["run_id"] != self.run_id or data["partition"] != self.partition:
            raise ValueError("cross-run memory restore")
        if set(data) != (set(vars(self)) - {"_trigger_index", "_record_heads", "_search", "_query_receipts"}) | {"trigger_records"}:
            raise ValueError("memory snapshot fields differ from the current contract")
        views = rebuild_views(data["investigation_records"])
        if any(views[name] != data[name] for name in views):
            raise ValueError("memory projection differs from investigation records")
        self.__dict__.update(copy.deepcopy({k: v for k, v in data.items() if k != "trigger_records"}))
        self.ledger = InvestigationLedger(self.ledger)
        self._query_receipts = {
            q["call_id"]: i for i, q in enumerate(self.queries)
            if q.get("public_messages") and q.get("status") == "ok" and q.get("tool") in QUERY_TOOLS
            and not (q.get("page") or {}).get("reused")
        }
        self._record_heads = record_heads(self.investigation_records)
        self.presented_records = set(data["presented_records"])
        self._trigger_index = TriggerIndex(data["trigger_records"])
        self._search.db.close()
        self._search = MemoryIndex()
        for kind in ("evidence", "anomalies"):
            for key, value in getattr(self, kind).items():
                self._search.put(key, kind, value)
        for cid in self.cases:
            self._search.update_case(self, cid)
        for row in self.summaries.get("history", {}).get("segments", []):
            self._search.put(row["summary_id"], "summaries", {"record_id": row["summary_id"], **row})

    def case_record(self, case_id):
        """读取已存在案件，缺失时返回统一合同错误。"""
        if case_id not in self.cases:
            raise ContractError("unknown_case")
        return self.cases[case_id]

    def case_record_ids(self, case_id):
        """汇总案件及笔记实际引用的原始证据和异常记录。"""
        case = self.case_record(case_id)
        refs = set(case.get("source_refs", []))
        refs.update(source["record_id"] for source in case.get("conclusion_sources", []) if "record_id" in source)
        for item in [*case.get("links", []), *(n for n in self.notes.values() if n["case_id"] == case_id)]:
            refs.update(source["record_id"] for source in item.get("sources", []) if "record_id" in source)
        return refs

    def task_records(self, task_id):
        """读取任务及其案件、假设和完成依据，供显式选择调查任务。"""
        if task_id not in self.tasks:
            raise PublicValidationError("unknown_task: choose an existing task_id")
        task = self.tasks[task_id]
        notes = [
            self.ledger.note_view(n, self)
            for n in self.notes.values()
            if n["case_id"] == task["case_id"]
            and (n["kind"] == "finding" or n["note_id"] in task.get("hypothesis_ids", []))
        ]
        refs = {r["record_id"] for n in notes for r in n.get("sources", []) if "record_id" in r}
        refs.update(source["record_id"] for source in task.get("sources", []) if "record_id" in source)
        refs.update(self.cases[task["case_id"]].get("source_refs", []))
        return [
            copy.deepcopy(task),
            *copy.deepcopy(notes),
            *[
                {"record_id": key, "kind": "source_locator", "read": {"tool_name": "read_detail", "arguments": detail_arguments({"record_ids": [key]})}}
                for key in sorted(refs)
                if key in self.evidence or key in self.anomalies
            ],
        ]

    def read_memory(self, arguments: dict, size: int | None = None) -> dict:
        """使用统一检索入口读取案件、任务或搜索结果。"""
        return read_memory(self, arguments, size)

    def related_cases(self, nodes, focus_case_id):
        """提供当前实体、告警新活动与显式案件关系的有界查询入口。"""
        related = self._search.related(nodes)
        for cid in self.review_matches:
            related.setdefault(cid, [])
        if focus_case_id in self.cases:
            for link in self.cases[focus_case_id].get("links", []):
                related.setdefault(link["related_case_id"], [])
        return [
            {
                "case_id": cid,
                "report_number": self.cases[cid].get("report_number"),
                "question": self.cases[cid]["question"],
                "status": self.cases[cid]["status"],
                "shared_entities": shared,
                "wake_matches": [wake_view(hit) for hit in self.review_matches.get(cid, [])],
            }
            for cid, shared in related.items() if cid != focus_case_id
        ]

    def detector_queries(self, visible_until=None, current_records=None):
        """分页导航只保存查询定位和共享成员数量，不展开逐事件关联目录。"""
        current_records = current_records or {}
        current_nodes = {node for record in current_records.values() for node in record.get("node_uuids", [])}
        current_edges = {edge for record in current_records.values() for edge in record.get("edge_ids", [])}
        rows = []
        for query in reversed(self.queries):
            if (
                query.get("tool") != "query_detector"
                or visible_until is not None and query["visible_until_exclusive"] != visible_until
            ):
                continue
            arguments = (query.get("resolved_action") or {}).get("arguments", query.get("arguments", {}))
            refs = [key for key in query.get("card_refs", []) if key in self.presented_records or key in current_records]
            row = {
                "kind": "detector_query",
                "decision_id": query.get("decision_id"),
                "call_id": query.get("call_id"),
                "detector_id": arguments.get("detector_id"),
                "time_range": arguments.get("time_range"),
                "visible_until_exclusive": query["visible_until_exclusive"],
                "status": query.get("status"),
                "record_ids": list(dict.fromkeys(refs)),
                "raw_read": copy.deepcopy(query.get("raw_read")),
                "page": {key: copy.deepcopy(value) for key, value in (query.get("display_page") or query.get("page") or {}).items() if key != "query_id"},
                "error": query.get("error"),
            }
            previous = [self.presented_members[key] for key in refs if key not in current_records and key in self.presented_members]
            if previous and current_records:
                nodes = {node for record in previous for node in record.get("node_uuids", [])}
                edges = {edge for record in previous for edge in record.get("edge_ids", [])}
                row["shared_with_current_result"] = {"nodes": len(nodes & current_nodes), "events": len(edges & current_edges)}
            rows.append(row)
        return rows

    def context_preview(self):
        """建立共享只读记录的分页候选，展示交付前不写持久状态。"""
        view = copy.copy(self)
        view.query_pages = ChainMap({}, self.query_pages)
        view.page_keys = ChainMap({}, self.page_keys)
        return view

    def page_records(self, arguments, rows, size):
        """冻结已选定记录并复用内容相同的分页结果。"""
        key = digest([self.run_id, arguments, rows])
        identity = self.page_keys.get(key)
        if identity is None:
            identity = f"M{len(self.query_pages) + 1:06d}"
            self.page_keys[key] = identity
            self.query_pages[identity] = {"arguments": copy.deepcopy(arguments), "rows": copy.deepcopy(rows), "result": {}}
        return memory_page(self, identity, 0, size)

    def present_result(self, result, size):
        """按指定展示规模重取冻结记忆页，保留可靠的续页令牌。"""
        shown = copy.deepcopy(result)
        page = shown["page"]
        sliced = memory_page(self, page["query_id"], max(0, page["start"] - 1), size)
        shown["page"] = sliced.pop("page")
        shown["page"]["next_page_token"] = sliced.pop("next_page_token", None)
        shown["payload"] = sliced
        return shown

    def record_display(self, receipt: dict) -> None:
        """提交实际展示覆盖，扩大已读成员集合而不篡改原始记录。"""
        self.query_pages.update(receipt.get("query_pages", {}))
        self.page_keys.update(receipt.get("page_keys", {}))
        navigation = receipt.get("environment", {}).get("page_navigation")
        if navigation and navigation[0] in self.query_pages:
            self.query_pages[navigation[0]]["last_displayed_page"] = navigation[1]
        delivered = receipt.get("conversation", [])
        if self.initial_message is None and delivered:
            self.initial_message = copy.deepcopy(delivered[0])
            delivered = delivered[1:]
        if self.queries and delivered:
            query = self.queries[-1]
            if query["status"] == "ok" and query["tool"] in QUERY_TOOLS and not (query.get("page") or {}).get("reused"):
                self._query_receipts[query["call_id"]] = len(self.queries) - 1
            self.queries[-1]["public_messages"] = copy.deepcopy(delivered)
            self.queries[-1]["displayed_record_ids"] = list(receipt["records"])
            for source in receipt.get("evidence_sources", []):
                self.delivery_sources.setdefault(source["record_id"], {}).setdefault(source["signature"], {
                    "query_index": len(self.queries) - 1,
                    "message_index": len(delivered) - 1,
                    "path": source["path"],
                })
        if "public_state" in receipt:
            self.public_state = copy.deepcopy(receipt["public_state"])
        if self.queries and receipt.get("context_path"):
            self.queries[-1]["context_path"] = receipt["context_path"]
        if self.queries and receipt["limit"] is not None:
            self.queries[-1].update(display_limit=receipt["limit"], display_page=receipt["page"])
        self.presented_pages.update(receipt["pages"])
        self.presented_records.update(receipt["records"])
        self.material_views.update(copy.deepcopy(receipt.get("material_views", {})))
        for key, members in receipt["records"].items():
            coverage = self.presented_members.setdefault(key, {})
            for field, values in members.items():
                coverage[field] = sorted(set(coverage.get(field, ())).union(values))
        self.ledger.observe_delivery(self, receipt)

    def begin_window(self):
        """重置模型工作区与已交付状态，保留推进调用、正式记忆和全部原始轨迹。"""
        self.initial_message = None
        self.public_state = {}
        self.window_start_index = max(0, len(self.queries) - 1)

    def evidence_deliveries(self, record_ids):
        """只解析引用命中的交付消息，复用原文定位并排除无关历史片段。"""
        parsed, deliveries = {}, {}
        for key in sorted(record_ids):
            for locator in self.delivery_sources.get(key, {}).values():
                index = locator["query_index"], locator["message_index"]
                query = self.queries[index[0]]
                if index not in parsed:
                    parsed[index] = json.loads(query["public_messages"][index[1]]["content"])
                body = parsed[index]
                value = body
                for part in locator["path"]:
                    value = value[part]
                observed = body.get("observation", {})
                fragment = locator["path"][-1] == "fragment"
                entry = {"decision_id": query["decision_id"], "records": [] if fragment else [value]}
                if fragment:
                    entry["fragment"] = value
                if locator["path"][0] == "observation":
                    entry.update(page=observed.get("page"), selection=observed.get("payload", {}).get("selection"))
                deliveries.setdefault(digest(entry), entry)
        return list(deliveries.values())

    def set_focus(self, case_id, now):
        """工具执行后更新调查焦点；实际变更才推进版本并发布投影。"""
        self.case_record(case_id)
        if self.focus != case_id:
            self.focus = case_id
            self.version += 1

    def select_task(self, task_id, now):
        """校验任务归属后更新当前案件和任务焦点。"""
        task = self.tasks[task_id]
        case = self.case_record(task["case_id"])
        if case.get("current_task_id") != task_id:
            case["current_task_id"] = task_id
            self.version += 1
            self._publish_views("select_task", now, {task["case_id"]})

    def record_query(self, decision, result, context, visible_until, requested=None, result_ref=None, memory_changes=None, model_message=None):
        """记录决策请求、实际动作、反馈和结果引用，推进记忆版本。"""
        self.version += 1
        action = (requested or {}).get("action") or {}
        if not isinstance(action, dict):
            action = {}
        self.queries.append(
            {
                "decision_id": decision.decision_id if decision else None,
                "model_message": copy.deepcopy(model_message),
                "call_id": result.call_id if result else None,
                "case_id": (decision.focus_case_id if decision else context.get("focus_case_id")),
                "tool": action.get("tool_name") or (result.tool_name if result else None),
                "status": result.status if result else None,
                "arguments": action.get("arguments", decision.action.arguments if decision else {}),
                "requested_decision": requested,
                "result_ref": result_ref,
                "selection_progress": {k: copy.deepcopy(v) for k, v in result.payload.get("selection", {}).items()
                                       if k in {"reading_progress", "resume_selection", "source_continuation", "selected_ref", "feedback", "source_complete", "selection_complete", "source_page"}} if result else {},
                "raw_read": copy.deepcopy((result.payload.get("selection") or {}).get("raw_read")) if result else None,
                "memory_changes": memory_changes or [],
                "resolved_action": (decision.action.model_dump() if decision else None),
                "error": result.error if result else None,
                "feedback": result.feedback if result else None,
                "card_refs": (
                    (
                        result.evidence_card_ids
                        + result.anomaly_card_ids
                        + [c[k] for c in result.payload.get("records", []) for k in ("record_id",) if k in c]
                    )
                    if result
                    else []
                ),
                "page": result.page if result else None,
                "visible_until_exclusive": visible_until,
            }
        )

    def save_summary(self, row, end):
        """替换或清除活动累计摘要及覆盖位置，保留原始调用产物。"""
        state = self.summaries["history"]
        for previous in state["segments"]:
            self._search.remove(previous["summary_id"])
        state["segments"] = [row] if row is not None else []
        state["count"] = end
        self.public_state = {}
        if row is not None:
            self._search.put(row["summary_id"], "summaries", {"record_id": row["summary_id"], **row})

    def active_alerts(self):
        """返回独立的有效告警视图。"""
        return [copy.deepcopy(a) for a in self.alerts.values() if a["status"] == "active"]

    def close(self):
        """释放当前调查拥有的全文检索连接，增量视图不占用连接。"""
        if self._search is not None:
            self._search.db.close()

    def capabilities(self):
        """给出当前记忆事务支持的操作名。"""
        return {"trigger_limits": {name: self.trigger_limits[name] for name in ("per_case", "per_run")}}

    def commit_preview(self, projected):
        """在同一提交边界内增量写入索引、领域记录和本批历史。"""
        if projected._base_version != self.version:
            raise PublicValidationError("stale_context")
        prediction = projected._prediction_snapshot(projected._prediction_header) if projected._prediction_header else None
        db = self._search.db
        db.execute("SAVEPOINT memory_commit")
        try:
            with ExitStack() as undo:
                for cid in projected._affected_cases:
                    self._search.update_case(projected, cid, projected.investigation_records)
                for name in (*RECORD_COLLECTIONS, "_record_heads", "committed_decisions"):
                    getattr(projected, name).publish(undo)
                for table in projected.ledger.values():
                    if isinstance(table, RecordChanges):
                        table.publish(undo)
                for name in ("history", "investigation_records", "alert_history", "provisional_snapshots"):
                    target = getattr(self, name)
                    undo.callback(target.__delitem__, slice(len(target), None))
                    target.extend(getattr(projected, name))
                if prediction is not None:
                    self.provisional_snapshots.append(prediction)
                if projected._trigger_changes is not None:
                    self._trigger_index.publish_sync(projected._trigger_changes, undo)
                undo.callback(setattr, self, "focus", self.focus)
                undo.callback(setattr, self, "version", self.version)
                self.focus, self.version = projected.focus, projected.version
                db.execute("RELEASE memory_commit")
                undo.pop_all()
        except BaseException:
            db.execute("ROLLBACK TO memory_commit")
            db.execute("RELEASE memory_commit")
            raise

    def _refs(self, op, context_ids):
        """检查事务证据存在且已实际展示给策略。"""
        if not set(op.evidence_refs) <= set(self.evidence) or not set(op.anomaly_refs) <= set(self.anomalies):
            raise ContractError("unobserved_evidence_or_anomaly")
        validate_references(
            set(op.evidence_refs) | set(op.anomaly_refs),
            set(context_ids) | self.presented_records,
            field=f"memory_ops.{op.op}.references",
            addressable=set(self.evidence) | set(self.anomalies),
        )

    def _publish_views(self, source, event_time, case_ids):
        """只为本次受影响案件追加实际内容变化的记录版本。"""
        start = len(self.investigation_records)
        append_versions(self.investigation_records, self, source=source, event_time=event_time, case_ids=case_ids)
        for cid in case_ids:
            self._search.update_case(self, cid, self.investigation_records[start:])
