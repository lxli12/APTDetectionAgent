"""当前调查记录、分页读视图、原子记忆事务与任务唤醒。"""

from __future__ import annotations
import copy
from pydantic import BaseModel, ConfigDict, Field
from apt_detection_agent.agent.memory.retrieval import read_memory
from apt_detection_agent.agent.memory.records import append_versions, rebuild_views, record_heads
from apt_detection_agent.agent.memory.triggers import TriggerIndex, TriggerLimits, subscriptions
from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES
from apt_detection_agent.environment.tools.feedback import ContractError, validate_references
from apt_detection_agent.environment.tools.feedback import PublicValidationError
from apt_detection_agent.utils.storage import digest
from apt_detection_agent.utils.configuration import agent_defaults
from apt_detection_agent.agent.memory.updates import apply_public






class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    bm25_k1: float = Field(gt=0)
    bm25_b: float = Field(ge=0, le=1)
    snippet_before_chars: int = Field(ge=0)
    snippet_after_chars: int = Field(gt=0)


class MemoryController:
    def __init__(self, run_id, partition, trigger_limits=None, retrieval=None):
        self.run_id, self.partition = run_id, partition
        self.retrieval = RetrievalConfig.model_validate(
            {
                **agent_defaults()["memory"]["retrieval"],
                **(retrieval or {}),
            }
        ).model_dump()
        self.trigger_limits = TriggerLimits.model_validate(
            trigger_limits or {}
        ).model_dump()
        self._trigger_index = TriggerIndex()
        self.committed_decisions = {}
        self.version = 0
        self.focus = None
        self.cases = {}
        self.summaries = {}
        self.query_pages = {}
        self.presented_pages = {}
        self.notes = {}
        self.tasks = {}
        self.presented_records = set()
        self.presented_members = {}
        self.alerts = {}
        self.evidence = {}
        self.anomalies = {}
        self.history = []
        self.investigation_records = []
        self._record_heads = {}
        self.alert_history = []
        self.queries = []
        self.provisional_snapshots = []

    def context_view(self, start):
        """生成仅含当前窗口调查的隔离视图，原有持久状态与版本不变。"""
        memory = copy.deepcopy(self)
        memory.cases = {
            k: c for k, c in memory.cases.items() if c["last_review"] > start
        }
        memory.focus = memory.focus if memory.focus in memory.cases else None
        memory.alerts = {
            k: a for k, a in memory.alerts.items() if a["case_id"] in memory.cases
        }
        for field in ("notes", "tasks"):
            setattr(
                memory,
                field,
                {
                    k: v
                    for k, v in getattr(memory, field).items()
                    if v["case_id"] in memory.cases
                },
            )
        memory.summaries = {}
        memory.queries = [
            q for q in memory.queries if q["visible_until_exclusive"] > start
        ]
        return memory

    def case_record_ids(self, case_id):
        case = self._case(case_id)
        refs = set(case.get("source_refs", []))
        for item in [
            *case.get("links", []),
            *(n for n in self.notes.values() if n["case_id"] == case_id),
        ]:
            refs.update(source["record_id"] for source in item.get("sources", []))
        return refs

    def task_records(self, task_id):
        if task_id not in self.tasks:
            raise PublicValidationError("unknown_task: choose an existing task_id")
        task = self.tasks[task_id]
        notes = [
            n
            for n in self.notes.values()
            if n["case_id"] == task["case_id"]
            and (
                n["kind"] == "finding"
                or n["note_id"] in task.get("hypothesis_ids", [])
                or n["note_id"] == task.get("completion_note_id")
            )
        ]
        refs = {r["record_id"] for n in notes for r in n.get("sources", [])}
        refs.update(self.cases[task["case_id"]].get("source_refs", []))
        return [
            copy.deepcopy(task),
            *copy.deepcopy(notes),
            *[
                copy.deepcopy(self.evidence.get(key) or self.anomalies[key])
                for key in sorted(refs)
                if key in self.evidence or key in self.anomalies
            ],
        ]

    def read_memory(self, arguments: dict, size: int | None = None) -> dict:
        return read_memory(self, arguments, size)

    # 只用于 Context 已选定的记录；原持久记录不裁剪，页大小不参与查询身份。
    def record_display(self, receipt: dict) -> None:
        if self.queries and receipt["limit"] is not None:
            self.queries[-1].update(
                display_limit=receipt["limit"], display_page=receipt["page"]
            )
        self.presented_pages.update(receipt["pages"])
        self.presented_records.update(receipt["records"])
        for key, members in receipt["records"].items():
            coverage = self.presented_members.setdefault(key, {})
            for field, values in members.items():
                coverage[field] = sorted(set(coverage.get(field, ())).union(values))

    def page_records(self, arguments, rows, size):
        identity = digest([self.run_id, arguments, rows])
        self.query_pages.setdefault(
            identity,
            {
                "arguments": copy.deepcopy(arguments),
                "rows": copy.deepcopy(rows),
                "result": {},
            },
        )
        return self._memory_page(identity, 0, size)

    def present_result(self, result, size):
        shown = copy.deepcopy(result)
        page = shown["page"]
        sliced = self._memory_page(page["query_id"], max(0, page["start"] - 1), size)
        shown["page"] = sliced.pop("page")
        shown["page"]["next_page_token"] = sliced.pop("next_page_token", None)
        shown["payload"] = sliced
        return shown

    def set_focus(self, case_id, now):
        """工具执行后更新调查焦点；实际变更才推进版本并发布投影。"""
        self._case(case_id)
        if self.focus != case_id:
            self.focus = case_id
            self.version += 1

    def select_task(self, task_id, now):
        task = self.tasks[task_id]
        case = self._case(task["case_id"])
        if case.get("current_task_id") != task_id:
            case["current_task_id"] = task_id
            self.version += 1
            self._publish_views("select_task", now, {task["case_id"]})

    def capabilities(self):
        return {"trigger_limits": self.trigger_limits}

    def snapshot(self):
        return {
            **copy.deepcopy(
                {
                    k: v
                    for k, v in vars(self).items()
                    if k not in {"_trigger_index", "_record_heads", "presented_records"}
                }
            ),
            "presented_records": sorted(self.presented_records),
            "trigger_records": copy.deepcopy(self._trigger_index.records),
        }

    def restore(self, data):
        if data["run_id"] != self.run_id or data["partition"] != self.partition:
            raise ValueError("cross-run memory restore")
        if "investigation_records" not in data:
            raise ValueError("historical memory checkpoint is read-only")
        if set(data) != (set(vars(self)) - {"_trigger_index", "_record_heads"}) | {"trigger_records"}:
            raise ValueError("memory snapshot fields differ from the current contract")
        views = rebuild_views(data["investigation_records"])
        if any(views[name] != data[name] for name in views):
            raise ValueError("memory projection differs from investigation records")
        self.__dict__.update(
            copy.deepcopy({k: v for k, v in data.items() if k != "trigger_records"})
        )
        self._record_heads = record_heads(self.investigation_records)
        self.presented_records = set(data.get("presented_records", []))
        self._trigger_index = TriggerIndex(data.get("trigger_records", {}))

    def record_query(
        self,
        decision,
        result,
        context,
        visible_until,
        requested=None,
        result_ref=None,
        memory_changes=None,
    ):
        self.version += 1
        action = (requested or {}).get("action") or {}
        if not isinstance(action, dict):
            action = {}
        self.queries.append(
            {
                "decision_id": decision.decision_id if decision else None,
                "call_id": result.call_id if result else None,
                "case_id": (
                    decision.focus_case_id if decision else context.get("focus_case_id")
                ),
                "tool": action.get("tool_name")
                or (result.tool_name if result else None),
                "status": result.status if result else None,
                "arguments": action.get(
                    "arguments", decision.action.arguments if decision else {}
                ),
                "requested_decision": requested,
                "result_ref": result_ref,
                "memory_changes": memory_changes or [],
                "resolved_action": (decision.action.model_dump() if decision else None),
                "error": result.error if result else None,
                "feedback": result.feedback if result else None,
                "card_refs": (
                    (
                        result.evidence_card_ids
                        + result.anomaly_card_ids
                        + [
                            c[k]
                            for c in result.payload.get("records", [])
                            for k in ("record_id",)
                            if k in c
                        ]
                    )
                    if result
                    else []
                ),
                "page": result.page if result else None,
                "visible_until_exclusive": visible_until,
            }
        )

    # ── 观察接入：收录环境已产生的不可变证据与异常卡片 ──

    def ingest(self, env):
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
        if changed:
            self.version += 1

    def _case(self, case_id):
        if case_id not in self.cases:
            raise ContractError("unknown_case")
        return self.cases[case_id]

    # ── 证据与结论：卡片是观察，假设状态是模型解释 ──

    def _refs(self, op, context_ids):
        if not set(op.evidence_refs) <= set(self.evidence) or not set(
            op.anomaly_refs
        ) <= set(self.anomalies):
            raise ContractError("unobserved_evidence_or_anomaly")
        validate_references(
            set(op.evidence_refs) | set(op.anomaly_refs),
            set(context_ids) | self.presented_records,
            field=f"memory_ops.{op.op}.references",
            addressable=set(self.evidence) | set(self.anomalies),
        )

    def preview(self, operations, env, context_ids, decision_id):
        """构造隔离的事务后视图；其他存储实现可使用数据库事务/版本视图。"""
        projected = type(self)(
            self.run_id,
            self.partition,
            trigger_limits=self.trigger_limits,
            retrieval=self.retrieval,
        )
        projected.restore(self.snapshot())
        projected.transaction(operations, env, context_ids, decision_id)
        return projected

    def transaction(
        self,
        operations,
        env,
        context_ids,
        decision_id,
        decision_index=None,
    ):
        if not operations:
            return
        operation_hash = digest([op.model_dump() for op in operations])
        if decision_id in self.committed_decisions:
            if self.committed_decisions[decision_id] != operation_hash:
                raise ContractError(
                    "decision_id_reused_with_different_memory_operations"
                )
            return
        before = self.snapshot()
        try:
            for index, op in enumerate(operations):
                try:
                    self._refs(op, context_ids)
                    self._apply(op, env)
                except (ContractError, PublicValidationError) as exc:
                    raise PublicValidationError(
                        f"updates[{index}]: {exc}" if len(operations) > 1 else str(exc)
                    ) from exc
                self.version += 1
                self.history.append(
                    {
                        "version": self.version,
                        "decision_id": decision_id,
                        "operation": op.model_dump(),
                    }
                )
            self._trigger_index.synchronize(
                list(subscriptions(self.alerts, self.tasks)),
                env.visible_until,
                self.trigger_limits,
                env.observed_nodes,
            )
            self._publish_views(decision_id, env.visible_until, {op.arguments.case_id for op in operations})
            self.committed_decisions[decision_id] = operation_hash
            if operations:
                self.provisional_snapshots.append(
                    {
                        "rollout_id": self.run_id,
                        "decision_index": (
                            env.decisions - 1
                            if decision_index is None
                            else decision_index
                        ),
                        "decision_id": decision_id,
                        "call_id": f"CALL-{env.calls+1:06}",
                        "event_time": env.visible_until,
                        "predicted_incidents": [
                            sorted(c["provisional_malicious_nodes"])
                            for c in self.cases.values()
                            if c["status"] not in CLOSED_CASE_STATUSES
                            and c["provisional_malicious_nodes"]
                        ],
                        "evidence_refs_by_case": {
                            k: sorted(
                                {
                                    source["record_id"]
                                    for n in self.notes.values()
                                    if n["case_id"] == k
                                    for source in n["sources"]
                                    if source["record_id"] in self.evidence
                                }
                            )
                            for k in self.cases
                        },
                        "anomaly_refs_by_case": {
                            k: [
                                ref for ref in c["source_refs"] if ref in self.anomalies
                            ]
                            for k, c in self.cases.items()
                        },
                    }
                )
        except Exception:
            self.restore(before)
            raise

    def _apply(self, op, env):

        apply_public(self, op, env)

    def _open_case(self, env, a, now, evidence, anomalies, cid):
        if (
            cid in self.cases
            or not a["seed_entities"]
            or not set(a["seed_entities"]) <= env.observed_nodes
        ):
            raise ContractError("invalid_case_seeds")
        if not (evidence or anomalies):
            raise ContractError("case_requires_source")
        cards = [
            self.evidence.get(ref, self.anomalies.get(ref))
            for ref in evidence | anomalies
        ]
        self.cases[cid] = {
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
        self.focus = cid

    def wake(self, env):
        """仅匹配新释放窗口；命中为复查线索，不生成恶意判断。"""
        result = env.match_triggers(self._trigger_index.records)
        self._trigger_index = TriggerIndex(result["records"])
        matches = result["matches"]
        for cid, hits in matches.items():
            for hit in hits:
                owner = result["records"][hit["trigger_id"]]["owner"]
                if owner.startswith("task:"):
                    task = self.tasks[owner.removeprefix("task:")]
                    task["state"] = "ready"
                    task.setdefault("wake_matches", []).append(copy.deepcopy(hit))
                    task.pop("wake", None)
                    task.pop("waiting_since", None)
            self.cases[cid].update(
                status="ready_for_review",
                wake_reasons=sorted({h["wake_reason"] for h in hits}),
                wake_matches=hits,
            )
            self.version += 1
        if matches:
            self._publish_views("trigger", env.visible_until, set(matches))
        return matches

    def active_alerts(self):
        return [
            copy.deepcopy(a) for a in self.alerts.values() if a["status"] == "active"
        ]

    def _publish_views(self, source, event_time, case_ids):
        append_versions(
            self.investigation_records, self, source=source, event_time=event_time, case_ids=case_ids
        )
