"""当前调查记录、分页读视图、原子记忆事务与任务唤醒。"""

from __future__ import annotations

import copy
import math
import re
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from apt_agent.memory.records import append_versions, rebuild_views
from apt_agent.memory.triggers import TriggerIndex, TriggerLimits, subscriptions
from env.schemas import (
    TERMINAL_CASE_STATUSES,
)
from env.tools.feedback import ContractError, validate_references
from env.tools.feedback import PublicValidationError
from storage import agent_defaults, digest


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
                **agent_defaults()["components"]["memory"]["options"]["retrieval"],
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
        self.notes = {}
        self.tasks = {}
        self.presented_records = set()
        self.presented_members = {}
        self.alerts = {}
        self.evidence = {}
        self.anomalies = {}
        self.history = []
        self.investigation_records = []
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

    def read_memory(self, arguments, size=None):
        import base64
        import json

        from env.tools.registry import restore_page_arguments

        size = (
            agent_defaults()["tool_limits"]["read_memory"]["limit"]
            if size is None
            else size
        )
        arguments = restore_page_arguments(arguments)
        identity = digest(
            {
                "run": self.run_id,
                "state": digest(
                    [
                        self.cases,
                        self.notes,
                        self.tasks,
                        self.alerts,
                        sorted(self.evidence),
                        sorted(self.anomalies),
                    ]
                ),
                "args": {k: v for k, v in arguments.items() if k != "page_token"},
                "retrieval": self.retrieval,
            }
        )
        offset = 0
        if arguments.get("page_token"):
            try:
                token = json.loads(base64.urlsafe_b64decode(arguments["page_token"]))
                if (
                    token["identity"] != identity
                    or type(token["offset"]) is not int
                    or token["offset"] < 0
                ):
                    raise ValueError()
                offset = token["offset"]
            except (ValueError, KeyError, TypeError):
                raise PublicValidationError(
                    "invalid_memory_page_token: use existing record IDs and the returned page token"
                ) from None
        if arguments["operation"] == "case":
            cid = arguments["case_id"]
            case = self._case(cid)
            rows = (
                [
                    {"kind": "note", **n}
                    for n in self.notes.values()
                    if n["case_id"] == cid
                ]
                + [
                    {"kind": "task", **t}
                    for t in self.tasks.values()
                    if t["case_id"] == cid
                ]
                + [{"kind": "link", **x} for x in case.get("links", [])]
                + [
                    {"kind": "alert", **x}
                    for x in self.alerts.values()
                    if x["case_id"] == cid
                ]
            )
            result = {
                "case_id": cid,
                "question": case["question"],
                "state": case["status"],
            }
        else:
            query = arguments["query"].casefold()

            def terms(text):
                return re.findall(r"[a-z0-9_./:@-]+|[\u4e00-\u9fff]", text.casefold())

            documents = []
            for kind in ("cases", "notes", "tasks", "alerts", "evidence", "anomalies"):
                for key, value in getattr(self, kind).items():
                    if (
                        arguments.get("case_id")
                        and value.get("case_id") != arguments["case_id"]
                    ):
                        continue
                    tr = arguments.get("time_range")
                    timestamp = value.get(
                        "event_time_max",
                        value.get("updated_at", value.get("last_review")),
                    )
                    if tr and (
                        timestamp is None or not tr["start"] <= timestamp < tr["end"]
                    ):
                        continue
                    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
                    documents.append((key, kind, value, text, Counter(terms(text))))
            frequencies = Counter(token for *_, counts in documents for token in counts)
            average = sum(sum(d[-1].values()) for d in documents) / max(
                1, len(documents)
            )
            k1, b = self.retrieval["bm25_k1"], self.retrieval["bm25_b"]
            ranked = []
            for key, kind, value, text, counts in documents:
                score = 0.0
                for token in set(terms(query)):
                    frequency = counts[token]
                    if frequency:
                        idf = math.log(
                            1
                            + (len(documents) - frequencies[token] + 0.5)
                            / (frequencies[token] + 0.5)
                        )
                        score += (
                            idf
                            * frequency
                            * (k1 + 1)
                            / (
                                frequency
                                + k1
                                * (1 - b + b * sum(counts.values()) / max(average, 1))
                            )
                        )
                exact = query == key.casefold() or query in text.casefold()
                if exact or score > 0:
                    pos = text.casefold().find(query)
                    if pos < 0:
                        pos = next(
                            (
                                text.casefold().find(t)
                                for t in terms(query)
                                if t in text.casefold()
                            ),
                            0,
                        )
                    ranked.append(
                        (
                            not exact,
                            -score,
                            key,
                            {
                                "record_id": key,
                                "kind": kind,
                                "snippet": text[
                                    max(
                                        0, pos - self.retrieval["snippet_before_chars"]
                                    ) : pos
                                    + self.retrieval["snippet_after_chars"]
                                ],
                                **{
                                    k: value[k]
                                    for k in (
                                        "case_id",
                                        "question",
                                        "source",
                                        "event_time_min",
                                        "event_time_max",
                                    )
                                    if k in value
                                },
                            },
                        )
                    )
            rows = [row[-1] for row in sorted(ranked, key=lambda row: row[:3])]
            result = {}
        result["records"] = rows[offset : offset + size]
        if offset + size < len(rows):
            result["next_page_token"] = base64.urlsafe_b64encode(
                json.dumps(
                    {
                        "identity": identity,
                        "offset": offset + size,
                        "arguments": {
                            k: v for k, v in arguments.items() if k != "page_token"
                        },
                    }
                ).encode()
            ).decode()
        return result

    def set_focus(self, case_id, now):
        """工具执行后更新调查焦点；实际变更才推进版本并发布投影。"""
        self._case(case_id)
        if self.focus != case_id:
            self.focus = case_id
            self.version += 1
            self._publish_views("focus", now)

    def capabilities(self):
        return {"trigger_limits": self.trigger_limits}

    def snapshot(self):
        return {
            **copy.deepcopy(
                {
                    k: v
                    for k, v in vars(self).items()
                    if k not in {"_trigger_index", "presented_records"}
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
        if set(data) != (set(vars(self)) - {"_trigger_index"}) | {"trigger_records"}:
            raise ValueError("memory snapshot fields differ from the current contract")
        views = rebuild_views(data["investigation_records"])
        if any(views[name] != data[name] for name in views):
            raise ValueError("memory projection differs from investigation records")
        self.__dict__.update(
            copy.deepcopy({k: v for k, v in data.items() if k != "trigger_records"})
        )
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
        action = (requested or {}).get("next_action") or {}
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
                    "arguments", decision.next_action.arguments if decision else {}
                ),
                "requested_decision": requested,
                "result_ref": result_ref,
                "memory_changes": memory_changes or [],
                "resolved_action": (
                    decision.next_action.model_dump() if decision else None
                ),
                "error": result.error if result else None,
                "feedback": result.feedback if result else None,
                "card_refs": (
                    (
                        result.evidence_card_ids
                        + result.anomaly_card_ids
                        + result.knowledge_card_ids
                        + [
                            c[k]
                            for c in result.payload.get("cards", [])
                            for k in ("evidence_id", "anomaly_id", "knowledge_id")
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

    # ── 查询接口：按案件与数据时间汇总已执行的查询 ──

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
            self._publish_views("observation", env.visible_until)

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
                        "state_hash": digest(
                            {
                                "cases": self.cases,
                                "notes": self.notes,
                                "tasks": self.tasks,
                                "alerts": self.alerts,
                            }
                        ),
                    }
                )
            self._trigger_index.synchronize(
                list(subscriptions(self.alerts, self.tasks)),
                env.visible_until,
                self.trigger_limits,
                env.observed_nodes,
            )
            self._publish_views(decision_id, env.visible_until)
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
                            if c["status"] not in TERMINAL_CASE_STATUSES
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
                        "state_hash": digest(self.cases),
                    }
                )
        except Exception:
            self.restore(before)
            raise

    def _apply(self, op, env):
        from apt_agent.memory.public import apply_public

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
                    task.pop("wake", None)
                    task.pop("waiting_since", None)
            self.cases[cid].update(
                status="ready_for_review",
                wake_reasons=sorted({h["wake_reason"] for h in hits}),
                wake_matches=hits,
            )
            self.version += 1
        self._publish_views("trigger", env.visible_until)
        return matches

    def active_alerts(self):
        return [
            copy.deepcopy(a) for a in self.alerts.values() if a["status"] == "active"
        ]

    def _publish_views(self, source, event_time):
        append_versions(
            self.investigation_records, self, source=source, event_time=event_time
        )

    def rebuild_projections(self):
        """从权威调查版本恢复读视图，TriggerIndex 从订阅记录单独重建。"""
        for name, value in rebuild_views(self.investigation_records).items():
            setattr(self, name, value)
        self._trigger_index = TriggerIndex(self._trigger_index.records)
