"""调查状态：不可变知识存储、记忆查询、证据规则、原子事务、领域更新和生命周期。"""

from __future__ import annotations

import copy

from apt_agent.memory.records import append_versions, rebuild_views
from apt_agent.memory.triggers import TriggerIndex, TriggerLimits, subscriptions
from env.schemas import (
    CLOSED_CASE_STATUSES,
    IncidentAlert,
    KnowledgeCard,
    TERMINAL_CASE_STATUSES,
)
from env.tools.feedback import ContractError, validate_references
from env.tools.feedback import PublicValidationError
from storage import agent_defaults, digest


class ImmutableKnowledgeStore(dict):
    def add(self, card):
        row = KnowledgeCard.model_validate(card).model_dump()
        key = row["knowledge_id"]
        prior = dict.get(self, key)
        if prior is not None:
            if prior != row:
                raise ValueError("immutable knowledge card changed")
            return False
        dict.__setitem__(self, key, copy.deepcopy(row))
        return True

    def __setitem__(self, key, value):
        if key != value["knowledge_id"]:
            raise ValueError("knowledge key mismatch")
        self.add(value)

    def __getitem__(self, key):
        return copy.deepcopy(dict.__getitem__(self, key))

    def get(self, key, default=None):
        return copy.deepcopy(dict.get(self, key, default))

    def items(self):
        return copy.deepcopy(dict(self)).items()

    def values(self):
        return copy.deepcopy(dict(self)).values()

    def __deepcopy__(self, memo):
        result = type(self)()
        for row in dict.values(self):
            result.add(row)
        return result

    def __delitem__(self, key):
        raise TypeError("knowledge records are immutable")

    def clear(self):
        raise TypeError("knowledge records are immutable")

    def pop(self, *args):
        raise TypeError("knowledge records are immutable")

    def popitem(self):
        raise TypeError("knowledge records are immutable")

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other):
        self.update(other)
        return self


class MemoryController:
    def __init__(self, run_id, partition, trigger_limits=None):
        self.run_id, self.partition = run_id, partition
        self.trigger_limits = TriggerLimits.model_validate(
            trigger_limits or {}
        ).model_dump()
        self._trigger_index = TriggerIndex()
        self.committed_decisions = {}
        self.version = 0
        self.focus = None
        self.cases = {}
        self.candidates = {}
        self.summaries = {}
        self.notes = {}
        self.tasks = {}
        self.presented_records = set()
        self.presented_members = {}
        self.hypotheses = {}
        self.gaps = {}
        self.alerts = {}
        self.knowledge = ImmutableKnowledgeStore()
        self.evidence = {}
        self.anomalies = {}
        self.entities = {}
        self.conflicts = []
        self.assessments = []
        self.history = []
        self.investigation_records = []
        self.alert_history = []
        self.queries = []
        self.detector_choices = []
        self.provisional_snapshots = []

    def context_view(self, start):
        """生成仅含当前窗口调查的隔离视图，原有持久状态与版本不变。"""
        memory = copy.deepcopy(self)
        memory.cases = {
            k: c for k, c in memory.cases.items() if c["last_review"] > start
        }
        memory.focus = memory.focus if memory.focus in memory.cases else None
        memory.hypotheses = {
            k: h for k, h in memory.hypotheses.items() if h["case_id"] in memory.cases
        }
        memory.gaps = {
            k: g for k, g in memory.gaps.items() if g["case_id"] in memory.cases
        }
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
        memory.summaries = {
            k: v for k, v in memory.summaries.items() if k in memory.cases
        }
        memory.queries = [
            q for q in memory.queries if q["visible_until_exclusive"] > start
        ]
        return memory

    def case_digest(self, case_id):
        """读取案件摘要和可检索卡片 ID，不把立案依据当成已证实结论。"""
        case = self._case(case_id)
        refs = {"evidence_ids": set(), "anomaly_ids": set(), "knowledge_ids": set()}
        # 事务历史保留立案及后续操作的原始引用，避免增加重复的持久索引。
        for row in self.history:
            op = row["operation"]
            # 驻留温度变化是内部审计记录，不携带模型操作的参数与卡片引用。
            if op["op"] == "deterministic_residency":
                continue
            if op["arguments"].get("case_id") == case_id:
                for field, source in (
                    ("evidence_ids", "evidence_refs"),
                    ("anomaly_ids", "anomaly_refs"),
                    ("knowledge_ids", "knowledge_refs"),
                ):
                    refs[field].update(op.get(source, []))
        refs["evidence_ids"].update(
            case["supporting_evidence"]
            + case["refuting_evidence"]
            + case["conflicting_evidence"]
        )
        refs["anomaly_ids"].update(case["anomaly_refs"])
        refs["knowledge_ids"].update(case["knowledge_refs"])
        fields = (
            "case_id",
            "status",
            "priority",
            "question",
            "frontier",
            "event_time_start",
            "opened_at",
            "last_review",
            "review_at",
            "wake_triggers",
            "storyline",
        )
        return {
            **{key: copy.deepcopy(case[key]) for key in fields},
            **{key: sorted(values) for key, values in refs.items()},
        }

    def read_memory(self, arguments, size=100):
        import base64
        import json

        from env.tools.registry import restore_page_arguments

        arguments = restore_page_arguments(arguments)
        identity = digest(
            {
                "run": self.run_id,
                "state": digest([self.cases, self.notes, self.tasks, self.alerts]),
                "args": {k: v for k, v in arguments.items() if k != "page_token"},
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
            rows = []
            for store in (
                self.cases,
                self.notes,
                self.tasks,
                self.evidence,
                self.anomalies,
            ):
                for key, value in store.items():
                    if query in str(value).casefold():
                        rows.append(
                            {
                                "record_id": key,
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
                            }
                        )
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
        views = rebuild_views(data["investigation_records"])
        if any(views[name] != data[name] for name in views):
            raise ValueError("memory projection differs from investigation records")
        self.__dict__.update(
            copy.deepcopy({k: v for k, v in data.items() if k != "trigger_records"})
        )
        self.presented_records = set(data.get("presented_records", []))
        self._trigger_index = TriggerIndex(data.get("trigger_records", {}))
        self.knowledge = ImmutableKnowledgeStore()
        for card in data["knowledge"].values():
            self.knowledge.add(card)

    def record_query(self, decision, result, context, visible_until, requested=None):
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
                "workflow_phase": (
                    decision.next_action.workflow_phase if decision else None
                ),
            }
        )

        cid = decision.focus_case_id if decision else context.get("focus_case_id")
        if cid in self.cases and result and result.status == "ok":
            refs = self.queries[-1]["card_refs"]
            if refs:
                self.cases[cid]["last_result_pages"] = {
                    card.get("evidence_id", card.get("anomaly_id")): copy.deepcopy(card)
                    for field in ("cards", "evidence", "anomalies")
                    for card in result.payload.get(field, [])
                }
                self._publish_views("query_result", visible_until)

    # ── 查询接口：按案件与数据时间汇总已执行的查询 ──
    def query_summary(self, case_id, visible_until, limit=None):
        if limit is None:

            limit = agent_defaults()["tool_limits"]["read_memory"]["limit"]
        groups = {}
        for row in self.queries:
            if (
                row.get("case_id") != case_id
                or row.get("visible_until_exclusive") != visible_until
            ):
                continue
            key = digest({"tool": row.get("tool"), "arguments": row.get("arguments")})
            item = groups.setdefault(
                key,
                {
                    "tool": row.get("tool"),
                    "arguments": row.get("arguments", {}),
                    "attempts": 0,
                    "successful_calls": 0,
                    "card_refs": [],
                },
            )
            item["attempts"] += 1
            item["successful_calls"] += row.get("status") == "ok"
            item["last_status"] = row.get("status")
            item["last_error"] = row.get("error")
            item["card_refs"] = sorted(
                set(item["card_refs"]) | set(row.get("card_refs", []))
            )
        return sorted(groups.values(), key=lambda item: item["attempts"], reverse=True)[
            :limit
        ]

    def record_ids(self):
        return (
            set(self.cases)
            | set(self.candidates)
            | set(self.hypotheses)
            | set(self.gaps)
            | set(self.alerts)
            | set(self.evidence)
            | set(self.anomalies)
            | set(self.entities)
            | set(self.knowledge)
        )

    def ingest(self, env):
        changed = False
        for card in env.knowledge.values():
            changed = self.knowledge.add(card.model_dump()) or changed
        for kind in ("evidence", "anomalies"):
            store = getattr(self, kind)
            for key, card in getattr(env, kind).items():
                if key in store:
                    if store[key] != card.model_dump():
                        raise ValueError("immutable observation identity changed")
                    continue
                changed = True
                store[key] = card.model_dump()
                for uuid in card.node_uuids:
                    node = env.node(uuid).model_dump()
                    entity = self.entities.setdefault(
                        uuid,
                        {
                            "node_uuid": uuid,
                            "node_type": node["node_type"],
                            "attribute_observations": {},
                            "first_seen_event_time": card.event_time_min,
                            "last_seen_event_time": card.event_time_max,
                            "first_observed_at": env.visible_until,
                            "last_observed_at": env.visible_until,
                            "evidence_refs": [],
                            "anomaly_refs": [],
                            "coverage": [],
                        },
                    )
                    entity["first_seen_event_time"] = min(
                        (
                            v
                            for v in (
                                entity["first_seen_event_time"],
                                card.event_time_min,
                            )
                            if v is not None
                        ),
                        default=None,
                    )
                    entity["last_seen_event_time"] = max(
                        (
                            v
                            for v in (
                                entity["last_seen_event_time"],
                                card.event_time_max,
                            )
                            if v is not None
                        ),
                        default=None,
                    )
                    entity["last_observed_at"] = env.visible_until
                    entity[
                        "evidence_refs" if kind == "evidence" else "anomaly_refs"
                    ].append(key)
                    if kind == "evidence":
                        entity["coverage"].append(card.coverage)
                    for attr, value in node["attributes"].items():
                        observations = entity["attribute_observations"].setdefault(
                            attr,
                            [],
                        )
                        if not any(x["value"] == value for x in observations):
                            if observations:
                                self.conflicts.append(
                                    {
                                        "subject": uuid,
                                        "attribute": attr,
                                        "claims": [x["source"] for x in observations]
                                        + [key],
                                        "status": "unresolved",
                                    }
                                )
                            observations.append(
                                {
                                    "value": value,
                                    "source": key,
                                    "observed_at": env.visible_until,
                                }
                            )
        if changed:
            self.version += 1
            self._publish_views("observation", env.visible_until)

    def _case(self, case_id):
        if case_id not in self.cases:
            raise ContractError("unknown_case")
        return self.cases[case_id]

    # ── 证据与结论：卡片是观察，假设状态是模型解释 ──
    def _require_conclusive_evidence(self, refs):
        for ref in refs:
            observation = self.evidence[ref]["observation"]
            if "reference" in observation and (
                not observation["reference"]
                or any(
                    not item.get("comparison_complete", False)
                    for item in observation["reference"].values()
                )
            ):
                raise ContractError("comparison_incomplete")

    def _benign_reviewed(self, case):
        return any(
            h["case_id"] == case["case_id"]
            and h["kind"] == "benign"
            and h["status"] in ("supported", "weakened", "rejected")
            and (h["supporting_evidence"] or h["refuting_evidence"])
            for h in self.hypotheses.values()
        )

    def _benign_supported(self, case):
        return any(
            h["case_id"] == case["case_id"]
            and h["kind"] == "benign"
            and h["status"] == "supported"
            and h["supporting_evidence"]
            for h in self.hypotheses.values()
        )

    def _close_case(self, case, arguments):
        outcome = arguments["outcome"]
        if any(
            a["case_id"] == case["case_id"] and a["status"] == "active"
            for a in self.alerts.values()
        ):
            raise ContractError("active_alert_requires_review")
        if outcome == "benign":
            if not self._benign_supported(case):
                raise ContractError("benign_closure_requires_support")
            for hypothesis in self.hypotheses.values():
                if hypothesis["case_id"] != case["case_id"]:
                    continue
                if hypothesis["status"] == "supported":
                    if hypothesis["kind"] == "attack":
                        raise ContractError("closure_conflicting_hypotheses")
                    self._require_conclusive_evidence(hypothesis["supporting_evidence"])
        case.update(
            status="closed_benign" if outcome == "benign" else "closed_inconclusive",
            temperature="cold",
            provisional_malicious_nodes=[],
            provisional_incident_status=(
                "likely_benign" if outcome == "benign" else "unresolved"
            ),
            closure={**arguments, "source": "model"},
        )

    def _alert_ready(self, case):
        hypotheses = [
            h for h in self.hypotheses.values() if h["case_id"] == case["case_id"]
        ]
        attack = any(
            h["kind"] == "attack"
            and h["status"] == "supported"
            and h["supporting_evidence"]
            for h in hypotheses
        )
        benign = any(
            h["kind"] == "benign"
            and h["status"] in ("rejected", "weakened")
            and h["refuting_evidence"]
            for h in hypotheses
        )
        return attack and benign

    def _refs(self, op, context_ids):
        if not set(op.evidence_refs) <= set(self.evidence) or not set(
            op.anomaly_refs
        ) <= set(self.anomalies):
            raise ContractError("unobserved_evidence_or_anomaly")
        if not set(op.knowledge_refs) <= self.knowledge.keys():
            raise ContractError("unobserved_knowledge")
        validate_references(
            set(op.evidence_refs) | set(op.anomaly_refs) | set(op.knowledge_refs),
            set(context_ids) | self.presented_records,
            field=f"memory_ops.{op.op}.references",
            addressable=set(self.evidence) | set(self.anomalies) | set(self.knowledge),
        )

    def preview(self, operations, env, context_ids, decision_id):
        """构造隔离的事务后视图；其他存储实现可使用数据库事务/版本视图。"""
        projected = type(self)(
            self.run_id, self.partition, trigger_limits=self.trigger_limits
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
        operation_hash = digest([op.model_dump() for op in operations])
        if decision_id in self.committed_decisions:
            if self.committed_decisions[decision_id] != operation_hash:
                raise ContractError(
                    "decision_id_reused_with_different_memory_operations"
                )
            return
        before = self.snapshot()
        try:
            for op in operations:
                self._refs(op, context_ids)
                self._apply(op, env)
                self.version += 1
                self.history.append(
                    {
                        "version": self.version,
                        "decision_id": decision_id,
                        "operation": op.model_dump(),
                        "state_hash": digest(
                            {
                                "cases": self.cases,
                                "hypotheses": self.hypotheses,
                                "gaps": self.gaps,
                                "alerts": self.alerts,
                            }
                        ),
                    }
                )
            self._trigger_index.synchronize(
                list(subscriptions(self.cases, self.gaps, self.alerts, self.tasks)),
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
                            k: c["supporting_evidence"] for k, c in self.cases.items()
                        },
                        "anomaly_refs_by_case": {
                            k: c["anomaly_refs"] for k, c in self.cases.items()
                        },
                        "state_hash": digest(self.cases),
                    }
                )
        except Exception:
            self.restore(before)
            raise

    def _apply(self, op, env):
        name = op.op
        if name in {"manage_case", "update_investigation", "manage_alert"}:
            from apt_agent.memory.public import apply_public

            return apply_public(self, op, env)
        a = op.arguments.model_dump()
        now = env.visible_until
        evidence = set(op.evidence_refs)
        anomalies = set(op.anomaly_refs)
        knowledge = set(op.knowledge_refs)
        if knowledge and name not in (
            "attach_knowledge",
            "create_hypothesis",
            "revise_hypothesis",
            "add_benign_alternative",
            "add_causal_gap",
            "add_or_resolve_causal_gap",
        ):
            raise ContractError("knowledge_cannot_establish_raw_fact")
        if name == "record_detector_choice":
            self.detector_choices.append(a)
            return
        if name in (
            "create_candidate",
            "ignore_candidate",
            "defer_candidate",
            "attach_candidate",
        ):
            return self._apply_candidate(env, name, a, now, evidence, anomalies)
        cid = a["case_id"]
        if name == "open_case":
            return self._open_case(env, a, now, evidence, anomalies, cid)
        case = self._case(cid)
        case["event_time_start"] = min(
            [case["event_time_start"]]
            + [
                self.evidence[r]["event_time_min"]
                for r in evidence
                if self.evidence[r]["event_time_min"] is not None
            ]
            + [self.anomalies[r]["event_time_min"] for r in anomalies]
        )
        case["version"] += 1
        case["last_review"] = now
        if name == "attach_knowledge":
            if not knowledge:
                raise ContractError("attach_knowledge_requires_known_knowledge_refs")
            case["knowledge_refs"] = sorted(set(case["knowledge_refs"]) | knowledge)
            return
        if name == "append_story_edge":
            return self._append_story_edge(env, a, evidence, cid, case)
        if name == "resolve_conflict":
            if not evidence or a["conflict_index"] >= len(self.conflicts):
                raise ContractError("invalid_conflict_resolution")
            self.conflicts[a["conflict_index"]].update(
                status="resolved",
                resolution_evidence=sorted(evidence),
                resolution=a["resolution"],
            )
            return
        if name == "set_focus_case":
            self.focus = cid
            return
        if name in ("create_hypothesis", "revise_hypothesis", "add_benign_alternative"):
            return self._apply_hypothesis(
                name, a, evidence, anomalies, knowledge, cid, case
            )
        if name in (
            "add_causal_gap",
            "resolve_causal_gap",
            "add_or_resolve_causal_gap",
        ):
            return self._apply_gap(env, name, a, evidence, knowledge, cid)
        if name in ("record_anomaly_assessment", "record_evidence_assessment"):
            return self._apply_assessment(name, a, evidence, anomalies, case)
        if name in ("update_case_assessment", "add_or_remove_provisional_node"):
            return self._apply_case_assessment(env, name, a, evidence, anomalies, case)
        if name in ("emit_alert", "update_alert", "retract_alert"):
            return self._apply_alert(env, name, a, now, evidence, cid, case)
        if name == "merge_cases":
            return self._merge_cases(name, a, evidence, cid, case)
        if name == "split_case":
            return self._split_case(name, a, evidence, cid, case)
        if name in ("defer_case", "set_wake_trigger", "set_review_at"):
            if not a["wake_triggers"] and (
                a["review_at"] is None or a["review_at"] <= now
            ):
                raise ContractError("defer_requires_future_trigger")
            case.update(wake_triggers=a["wake_triggers"], review_at=a["review_at"])
            if name == "defer_case":
                case.update(status="deferred", temperature="warm")
            return
        if name == "close_case":
            self._close_case(case, a)
            return
        if name in ("resume_case", "reopen_case"):
            allowed = (
                ("ready_for_review", "deferred")
                if name == "resume_case"
                else CLOSED_CASE_STATUSES
            )
            if case["status"] not in allowed:
                raise ContractError("invalid_case_recovery")
            case.update(
                status="investigating",
                temperature="hot",
                wake_triggers=[],
                review_at=None,
            )
            return
        raise ContractError("unsupported_memory_operation")

    def _apply_candidate(self, env, name, a, now, evidence, anomalies):
        cid = a["candidate_id"]
        if name == "create_candidate":
            if (
                cid in self.candidates
                or not a["node_uuids"]
                or not (evidence or anomalies)
            ):
                raise ContractError("candidate_requires_observed_source")
            if not set(a["node_uuids"]) <= env.observed_nodes:
                raise ContractError("unobserved_candidate_node")
            self.candidates[cid] = {
                **a,
                "evidence_refs": list(evidence),
                "anomaly_refs": list(anomalies),
                "status": "candidate",
            }
        else:
            if cid not in self.candidates:
                raise ContractError("unknown_candidate")
            if name == "defer_candidate" and (
                a["review_at"] is None or a["review_at"] <= now
            ):
                raise ContractError("defer_requires_future_review")
            if name == "attach_candidate":
                self._case(a["case_id"])["candidate_ids"].append(cid)
            self.candidates[cid].update(a, status=name.removesuffix("_candidate"))
        return

    def _open_case(self, env, a, now, evidence, anomalies, cid):
        if (
            cid in self.cases
            or not a["seed_entities"]
            or not set(a["seed_entities"]) <= env.observed_nodes
        ):
            raise ContractError("invalid_case_seeds")
        if not (evidence or anomalies or a["candidate_id"] in self.candidates):
            raise ContractError("case_requires_source")
        self.cases[cid] = {
            **a,
            "status": "open",
            "temperature": "hot",
            "version": 1,
            "frontier": a["seed_entities"],
            "candidate_ids": [a["candidate_id"]] if a["candidate_id"] else [],
            "anomaly_refs": sorted(anomalies),
            "supporting_evidence": [],
            "refuting_evidence": [],
            "conflicting_evidence": [],
            "provisional_malicious_nodes": [],
            "provisional_incident_status": "unresolved",
            "wake_triggers": [],
            "review_at": None,
            "opened_at": now,
            "event_time_start": min(
                [
                    self.evidence[r]["event_time_min"]
                    for r in evidence
                    if self.evidence[r]["event_time_min"] is not None
                ]
                + [self.anomalies[r]["event_time_min"] for r in anomalies]
                or [now]
            ),
            "last_review": now,
            "wake_reasons": [],
            "storyline": [],
            "knowledge_refs": [],
        }
        self.focus = cid
        return

    def _append_story_edge(self, env, a, evidence, cid, case):
        if not evidence:
            raise ContractError("story_edge_requires_original_evidence")
        known = self.record_ids() | env.observed_edges
        known -= set(self.knowledge)
        if a["source_ref"] not in known or a["target_ref"] not in known:
            raise ContractError("unobserved_storyline_endpoint")
        if a["inferred"]:
            gap = self.gaps.get(a["unresolved_gap_id"])
            if gap is None or gap["case_id"] != cid or gap["status"] != "open":
                raise ContractError("inference_requires_unresolved_causal_gap")
        elif a["edge_id"]:
            if not any(a["edge_id"] in self.evidence[r]["edge_ids"] for r in evidence):
                raise ContractError("story_edge_not_grounded")
            edge = env.edge(a["edge_id"])
            if edge is None or (edge.src_uuid, edge.dst_uuid) != (
                a["source_ref"],
                a["target_ref"],
            ):
                raise ContractError("story_direction_differs_from_raw_edge")
            labels = {
                "executed": {"execute", "exec", "start"},
                "read": {"read", "recvfrom", "recvmsg"},
                "wrote": {"write", "sendto", "sendmsg", "modify"},
                "connected": {"connect", "message"},
            }
            raw_relation = edge.relation.lower().removeprefix("event_")
            if a["relation"] in labels and raw_relation not in labels[a["relation"]]:
                raise ContractError("story_relation_contradicts_raw_edge")
        elif a["relation"] != "supports":
            raise ContractError("observed_story_relation_requires_raw_edge")
        if any(x["story_edge_id"] == a["story_edge_id"] for x in case["storyline"]):
            raise ContractError("duplicate_story_edge")
        case["storyline"].append({**a, "evidence_refs": sorted(evidence)})
        return

    # ── 假设创建与修订 ──
    def _apply_hypothesis(self, name, a, evidence, anomalies, knowledge, cid, case):
        hid = a["hypothesis_id"]
        prior = self.hypotheses.get(hid)
        if name == "revise_hypothesis" and (prior is None or prior["case_id"] != cid):
            raise ContractError("unknown_hypothesis")
        if name != "revise_hypothesis" and prior:
            raise ContractError("duplicate_hypothesis")
        if name == "add_benign_alternative" and a["kind"] != "benign":
            raise ContractError("normal_alternative_must_be_benign")
        if a["status"] in ("supported", "rejected", "weakened") and not evidence:
            raise ContractError("hypothesis_verdict_requires_raw_evidence")
        if a["status"] in ("supported", "rejected", "weakened"):
            self._require_conclusive_evidence(evidence)
        self.hypotheses[hid] = {
            **a,
            "source": "model",
            "version": (prior["version"] + 1 if prior else 1),
            "supporting_evidence": (
                sorted(evidence) if a["status"] == "supported" else []
            ),
            "refuting_evidence": (
                sorted(evidence) if a["status"] in ("rejected", "weakened") else []
            ),
            "anomaly_refs": sorted(anomalies),
            "knowledge_refs": sorted(knowledge),
            "supersedes": (
                {"hypothesis_id": hid, "version": prior["version"]} if prior else None
            ),
        }
        case["status"] = "investigating"
        return

    # ── 信息缺口与后续唤醒条件 ──
    def _apply_gap(self, env, name, a, evidence, knowledge, cid):
        if not set(a["frontier_entities"]) <= env.observed_nodes:
            raise ContractError("unobserved_frontier")
        if name == "resolve_causal_gap":
            if (
                a["gap_id"] not in self.gaps
                or self.gaps[a["gap_id"]]["case_id"] != cid
                or not evidence
            ):
                raise ContractError("gap_resolution_requires_evidence")
            a = {**self.gaps[a["gap_id"]], "status": "resolved"}
        elif not a["question"]:
            raise ContractError("gap_requires_question")
        if a["gap_id"] in self.gaps and self.gaps[a["gap_id"]]["case_id"] != cid:
            raise ContractError("cross_case_gap_mutation")
        if a["status"] == "resolved" and not evidence:
            raise ContractError("gap_resolution_requires_raw_evidence")
        self.gaps[a["gap_id"]] = {
            **a,
            "evidence_refs": sorted(evidence),
            "knowledge_refs": sorted(knowledge),
        }
        return

    # ── 证据解释与异常线索评价 ──
    def _apply_assessment(self, name, a, evidence, anomalies, case):
        if name == "record_anomaly_assessment" and (
            not anomalies
            or a["relation"] not in ("relevant", "irrelevant", "needs_corroboration")
        ):
            raise ContractError("anomaly_cannot_establish_fact")
        if name == "record_evidence_assessment" and not evidence:
            raise ContractError("assessment_requires_raw_evidence")

        if a["relation"] in ("supporting", "refuting", "conflicting"):
            self._require_conclusive_evidence(evidence)
        self.assessments.append(
            {
                **a,
                "source": "model",
                "evidence_refs": sorted(evidence),
                "anomaly_refs": sorted(anomalies),
                "version": self.version + 1,
            }
        )
        field = a["relation"] + "_evidence"
        if field in case:
            case[field] = sorted(set(case[field]) | evidence)
        return

    # ── 案件临时判断 ──
    def _apply_case_assessment(self, env, name, a, evidence, anomalies, case):
        nodes = set(a["provisional_malicious_nodes"])
        if not nodes <= env.observed_nodes:
            raise ContractError("unobserved_provisional_node")
        support = {n for ref in evidence for n in self.evidence[ref]["node_uuids"]}
        if a["provisional_incident_status"] == "ready_to_alert" and (
            not evidence or not nodes or not nodes <= support
        ):
            raise ContractError("every_ready_node_requires_raw_evidence")
        if a[
            "provisional_incident_status"
        ] == "ready_to_alert" and not self._benign_reviewed(case):
            raise ContractError("ready_to_alert_requires_benign_review")
        case.update(a)
        case["supporting_evidence"] = sorted(evidence)
        case["anomaly_refs"] = sorted(anomalies)
        return

    # ── 告警发布与更新 ──
    def _apply_alert(self, env, name, a, now, evidence, cid, case):
        aid = a["alert_id"]
        prior = self.alerts.get(aid)
        if (name == "emit_alert" and prior) or (
            name != "emit_alert"
            and (not prior or prior["case_id"] != cid or prior["status"] != "active")
        ):
            raise ContractError("invalid_alert_transition")
        if not evidence or (name != "retract_alert" and not self._alert_ready(case)):
            raise ContractError(
                "alert_requires_supported_attack_and_checked_competing_benign_explanation"
            )
        nodes = set(a["predicted_malicious_nodes"])
        supported = {n for ref in evidence for n in self.evidence[ref]["node_uuids"]}
        if name != "retract_alert" and (
            not nodes or not nodes <= env.observed_nodes or not nodes <= supported
        ):
            raise ContractError("alert_node_lacks_observed_evidence")
        edge_ids = set(a["evidence_edge_ids"])
        if not edge_ids <= {
            e for ref in evidence for e in self.evidence[ref]["edge_ids"]
        }:
            raise ContractError("alert_edge_not_in_evidence")
        edges = [env.edge(e) for e in a["evidence_edge_ids"]]
        if any(e is None for e in edges):
            raise ContractError("invalid_or_future_alert_edge")
        if not set(a["anchor_nodes"]) <= nodes:
            raise ContractError("anchor_outside_alert")
        alert = IncidentAlert(
            alert_id=aid,
            case_id=cid,
            status="retracted" if name == "retract_alert" else "active",
            dataset=self.partition,
            emitted_at=prior["emitted_at"] if prior else now,
            updated_at=now,
            predicted_malicious_nodes=a["predicted_malicious_nodes"],
            evidence_edges=edges,
            anchor_nodes=a["anchor_nodes"],
            evidence_refs=sorted(evidence),
            affected_host=env.task.host,
            summary=a["summary"],
            techniques=a["techniques"],
            version=prior["version"] + 1 if prior else 1,
        ).model_dump()
        self.alerts[aid] = alert
        self.alert_history.append(alert)
        case["status"] = "alerted" if alert["status"] == "active" else "investigating"
        case["provisional_malicious_nodes"] = (
            a["predicted_malicious_nodes"] if alert["status"] == "active" else []
        )
        return

    # ── 关联案件合并 ──
    def _merge_cases(self, name, a, evidence, cid, case):
        other = self._case(a["other_case_id"])
        shared = set(case["frontier"]) & set(other["frontier"])
        bridge = any(
            set(self.evidence[r]["node_uuids"]) & set(case["frontier"])
            and set(self.evidence[r]["node_uuids"]) & set(other["frontier"])
            for r in evidence
        )
        if not shared and not bridge:
            raise ContractError("merge_requires_observed_relation")
        for field in (
            "frontier",
            "supporting_evidence",
            "anomaly_refs",
            "knowledge_refs",
            "provisional_malicious_nodes",
        ):
            case[field] = sorted(set(case[field]) | set(other[field]))
        case["event_time_start"] = min(
            case["event_time_start"],
            other["event_time_start"],
        )
        other["status"] = "merged"
        other["merged_into"] = cid
        other["version"] += 1
        case.setdefault("related_case_ids", []).append(other["case_id"])
        for record in list(self.hypotheses.values()) + list(self.gaps.values()):
            if record["case_id"] == other["case_id"]:
                record["previous_case_id"] = other["case_id"]
                record["case_id"] = cid
        case["storyline"] += copy.deepcopy(other["storyline"])
        return

    # ── 案件拆分与记录归属 ──
    def _split_case(self, name, a, evidence, cid, case):
        subset = set(a["node_uuids"])
        rest = set(case["frontier"]) - subset
        if (
            not subset
            or not rest
            or not subset <= set(case["frontier"])
            or a["new_case_id"] in self.cases
            or not evidence
        ):
            raise ContractError("invalid_split")
        for ref in evidence:
            for edge in self.evidence[ref]["observation"].get("edges", []):
                if {edge["src_uuid"], edge["dst_uuid"]} & subset and {
                    edge["src_uuid"],
                    edge["dst_uuid"],
                } & rest:
                    raise ContractError("split_evidence_connects_components")
        new = copy.deepcopy(case)
        new.update(case_id=a["new_case_id"], frontier=sorted(subset), version=1)
        new["provisional_malicious_nodes"] = sorted(
            set(case["provisional_malicious_nodes"]) & subset
        )
        case["frontier"] = sorted(rest)
        case["provisional_malicious_nodes"] = sorted(
            set(case["provisional_malicious_nodes"]) - subset
        )
        new["related_case_ids"] = [cid]
        case.setdefault("related_case_ids", []).append(a["new_case_id"])
        new["storyline"] = [
            s
            for s in new["storyline"]
            if s["source_ref"] in subset or s["target_ref"] in subset
        ]
        case["storyline"] = [s for s in case["storyline"] if s not in new["storyline"]]
        for gap in self.gaps.values():
            if gap["case_id"] == cid and set(gap["frontier_entities"]) <= subset:
                gap["previous_case_id"] = cid
                gap["case_id"] = a["new_case_id"]
        self.cases[a["new_case_id"]] = new
        return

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
                temperature="warm",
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

    def maintain_lifecycle(
        self,
        now,
        archive_after_ns=86_400_000_000_000,
    ):
        """驻留时长只调整记忆温度，保留事实和案件历史。"""
        for case in self.cases.values():
            age = now - case["last_review"]
            old = case["temperature"]
            if case["status"] in TERMINAL_CASE_STATUSES:
                level = (
                    "archived"
                    if archive_after_ns is not None and age >= archive_after_ns
                    else "cold"
                )
            elif case["status"] in ("deferred", "ready_for_review"):
                level = "warm"
            elif case["case_id"] == self.focus:
                level = "hot"
            else:
                level = "cold"
            case["temperature"] = level
            if old != level:
                self.version += 1
                self.history.append(
                    {
                        "version": self.version,
                        "operation": {
                            "op": "deterministic_residency",
                            "case_id": case["case_id"],
                            "from": old,
                            "to": level,
                        },
                        "event_time": now,
                    }
                )

        self._publish_views("residency", now)

    def _publish_views(self, source, event_time):
        append_versions(
            self.investigation_records, self, source=source, event_time=event_time
        )

    def rebuild_projections(self):
        """从权威调查版本恢复读视图，TriggerIndex 从订阅记录单独重建。"""
        for name, value in rebuild_views(self.investigation_records).items():
            setattr(self, name, value)
        self._trigger_index = TriggerIndex(self._trigger_index.records)
