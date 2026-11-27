"""当前调查记录、分页读视图、原子记忆事务与任务唤醒。"""


from __future__ import annotations

import copy
import math
import re
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from apt_detection_agent.agent.memory.records import append_versions, rebuild_views
from apt_detection_agent.agent.memory.triggers import TriggerIndex, TriggerLimits, subscriptions
from apt_detection_agent.environment.schemas import (
    TERMINAL_CASE_STATUSES,
)
from apt_detection_agent.environment.tools.feedback import ContractError, validate_references
from apt_detection_agent.environment.tools.feedback import PublicValidationError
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

    def read_memory(self, arguments, size=None):
        import base64
        import json

        from apt_detection_agent.agent.context import model_view
        from apt_detection_agent.environment.tools.registry import restore_page_arguments

        size = (
            agent_defaults()["tool_limits"]["read_memory"]["memory_entries_per_page"]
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
                saved = self.query_pages[token["identity"]]
                if (
                    saved["arguments"]
                    != {k: v for k, v in arguments.items() if k != "page_token"}
                    or type(token["offset"]) is not int
                    or token["offset"] not in saved.get("issued_offsets", [])
                ):
                    raise ValueError()
                offset = token["offset"]
                identity = token["identity"]
                return self._memory_page(identity, offset, size)
            except (ValueError, KeyError, TypeError):
                raise PublicValidationError(
                    "invalid_memory_page_token: use next_page_token from the previous result"
                ) from None
        if arguments["operation"] == "cases":
            rows = [
                copy.deepcopy(c)
                for c in self.cases.values()
                if not c["status"].startswith("closed_")
            ]
            result = {}
        elif arguments["operation"] == "tasks":
            rows = [
                copy.deepcopy(t)
                for t in self.tasks.values()
                if t["state"] not in {"done", "cancelled"}
            ]
            result = {}
        elif arguments["operation"] == "task":
            rows = self.task_records(arguments["task_id"])
            result = {"case_id": self.tasks[arguments["task_id"]]["case_id"]}
        elif arguments["operation"] == "case":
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
                        and key not in self.case_record_ids(arguments["case_id"])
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
                    # 排序和片段都使用模型可见字段；原记录及其哈希仍用于身份和版本核验。
                    text = json.dumps(
                        model_view(value), ensure_ascii=False, sort_keys=True
                    )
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
                                "content_hash": digest(value),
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
        self.query_pages.setdefault(
            identity,
            {
                "arguments": {k: v for k, v in arguments.items() if k != "page_token"},
                "rows": copy.deepcopy(rows),
                "result": copy.deepcopy(result),
            },
        )
        return self._memory_page(identity, offset, size)

    def _memory_page(self, identity, offset, size):
        import base64
        import json

        saved = self.query_pages[identity]
        rows = saved["rows"]
        result = {
            **copy.deepcopy(saved["result"]),
            "records": copy.deepcopy(rows[offset : offset + size]),
            "page": {
                "query_id": identity,
                "unit": "memory_records",
                "total": len(rows),
                "start": offset + 1 if rows[offset : offset + size] else 0,
                "end": min(offset + size, len(rows)),
            },
        }
        if offset + size < len(rows):
            if offset + size not in saved.setdefault("issued_offsets", []):
                saved["issued_offsets"].append(offset + size)
            result["next_page_token"] = base64.urlsafe_b64encode(
                json.dumps(
                    {
                        "identity": identity,
                        "offset": offset + size,
                        "arguments": saved["arguments"],
                    }
                ).encode()
            ).decode()
        return result

    # 只用于 Context 已选定的记录；原持久记录不裁剪，页大小不参与查询身份。
    def record_display(self, receipt: dict) -> None:
        if self.queries and receipt["limit"] is not None:
            self.queries[-1].update(display_limit=receipt["limit"], display_page=receipt["page"])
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
            self._publish_views("focus", now)

    def select_task(self, task_id, now):
        task = self.tasks[task_id]
        case = self._case(task["case_id"])
        if case.get("current_task_id") != task_id:
            case["current_task_id"] = task_id
            self.version += 1
            self._publish_views("select_task", now)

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
        from apt_detection_agent.agent.memory.public import apply_public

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
