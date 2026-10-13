"""调查记忆的读取、更新与容量约束。"""

from __future__ import annotations

import copy

from env.schemas import IncidentAlert, KnowledgeCard
from storage import digest

# 提供不可变、读取时分离副本的知识卡存储。


# 限制知识记录修改并保持稳定的生产者关联。
class ImmutableKnowledgeStore(dict):
    # 校验并保存新知识卡，拒绝同一标识下的内容变化。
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

    # 校验键与知识标识一致后通过不可变写入接口添加。
    def __setitem__(self, key, value):
        if key != value["knowledge_id"]:
            raise ValueError("knowledge key mismatch")
        self.add(value)

    # 返回指定知识卡的深拷贝。
    def __getitem__(self, key):
        return copy.deepcopy(dict.__getitem__(self, key))

    # 返回知识卡或默认值的深拷贝。
    def get(self, key, default=None):
        return copy.deepcopy(dict.get(self, key, default))

    # 返回与内部存储分离的键值视图。
    def items(self):
        return copy.deepcopy(dict(self)).items()

    # 返回与内部存储分离的知识卡视图。
    def values(self):
        return copy.deepcopy(dict(self)).values()

    # 复制全部知识记录并保留不可变存储类型。
    def __deepcopy__(self, memo):
        result = type(self)()
        for row in dict.values(self):
            result.add(row)
        return result

    # 拒绝删除已有知识记录。
    def __delitem__(self, key):
        raise TypeError("knowledge records are immutable")

    # 拒绝清空不可变知识存储。
    def clear(self):
        raise TypeError("knowledge records are immutable")

    # 拒绝移除指定知识记录。
    def pop(self, *args):
        raise TypeError("knowledge records are immutable")

    # 拒绝弹出知识记录。
    def popitem(self):
        raise TypeError("knowledge records are immutable")

    # 逐项通过不可变写入规则添加知识卡。
    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    # 仅在键不存在时校验并添加默认知识卡。
    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    # 通过受控更新实现字典合并赋值。
    def __ior__(self, other):
        self.update(other)
        return self


# 以事务方式维护调查案件、假设、证据引用、告警与唤醒条件。


# 管理调查期间的结构化记忆与案件生命周期。
class MemoryController:
    def __init__(self, run_id, partition):
        self.run_id, self.partition = run_id, partition
        self.version = 0
        self.focus = None
        self.cases = {}
        self.candidates = {}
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
        self.alert_history = []
        self.queries = []
        self.detector_choices = []
        self.provisional_snapshots = []

    # 深拷贝当前记忆以支持检查点和事务回滚。
    def snapshot(self):
        return copy.deepcopy(vars(self))

    # 从快照恢复案件、卡片与告警状态。
    def restore(self, data):
        if data["run_id"] != self.run_id or data["partition"] != self.partition:
            raise ValueError("cross-run memory restore")
        self.__dict__.update(copy.deepcopy(data))
        self.knowledge = ImmutableKnowledgeStore()
        for card in data["knowledge"].values():
            self.knowledge.add(card)

    # 汇总可被调查操作引用的记录标识。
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

    # 吸收环境已公开的证据、异常和知识卡。
    def ingest(self, env):
        changed = False
        for card in env.knowledge.values():
            changed = self.knowledge.add(card.model_dump()) or changed
        # 接收新证据和异常卡，并检查已有记录的生产者身份。
        for kind in ("evidence", "anomalies"):
            store = getattr(self, kind)
            for key, card in getattr(env, kind).items():
                if key in store:
                    continue
                changed = True
                store[key] = card.model_dump()
                for uuid in card.node_uuids:
                    node = env.adapter.node(uuid, env.replay.visible).model_dump()
                    entity = self.entities.setdefault(
                        uuid,
                        {
                            "node_uuid": uuid,
                            "node_type": node["node_type"],
                            "attribute_observations": {},
                            "first_seen_event_time": card.event_time_min,
                            "last_seen_event_time": card.event_time_max,
                            "first_observed_at": env.replay.visible.event_ns,
                            "last_observed_at": env.replay.visible.event_ns,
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
                    entity["last_observed_at"] = env.replay.visible.event_ns
                    entity[
                        "evidence_refs" if kind == "evidence" else "anomaly_refs"
                    ].append(key)
                    if kind == "evidence":
                        entity["coverage"].append(card.coverage)
                    for attr, value in node["attributes"].items():
                        observations = entity["attribute_observations"].setdefault(
                            attr, []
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
                                    "observed_at": env.replay.visible.event_ns,
                                }
                            )
        if changed:
            self.version += 1

    # 取得指定案件并校验其存在性。
    def _case(self, case_id):
        if case_id not in self.cases:
            raise ValueError("unknown case")
        return self.cases[case_id]

    # 检查案件是否已评估主要正常解释。
    def _benign_checked(self, case):
        return any(
            h["case_id"] == case["case_id"]
            and h["kind"] == "benign"
            and (h["supporting_evidence"] or h["refuting_evidence"])
            for h in self.hypotheses.values()
        )

    # 核验告警所需证据、节点与调查条件。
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

    # 检查记忆操作引用的卡片是否合法且可见。
    def _refs(self, op, context_ids):
        if not set(op.evidence_refs) <= set(self.evidence) or not set(
            op.anomaly_refs
        ) <= set(self.anomalies):
            raise ValueError("unobserved evidence or anomaly")
        if not set(op.knowledge_refs) <= self.knowledge.keys():
            raise ValueError("unobserved knowledge")
        if (
            not (set(op.evidence_refs) | set(op.anomaly_refs) | set(op.knowledge_refs))
            <= context_ids
        ):
            raise ValueError("memory reference absent from current context")

    # 原子应用一组记忆操作，失败时恢复先前状态。
    def transaction(
        self, operations, env, context_ids, decision_id, decision_index=None
    ):
        before = self.snapshot()
        # 在临时事务状态应用操作，任一步失败即回滚。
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
                        "event_time": env.replay.visible.event_ns,
                        "predicted_incidents": [
                            sorted(c["provisional_malicious_nodes"])
                            for c in self.cases.values()
                            if c["status"] not in ("closed_benign", "merged")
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

    # 分派单个记忆操作并更新案件或告警记录。
    def _apply(self, op, env):
        name = op.op
        a = op.arguments.model_dump()
        now = env.replay.visible.event_ns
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
            raise ValueError(
                "knowledge can only explain or generate investigation questions"
            )
        if name == "record_detector_choice":
            self.detector_choices.append(a)
            return
        # 处理候选创建、关联、忽略及延后操作。
        if name in (
            "create_candidate",
            "ignore_candidate",
            "defer_candidate",
            "attach_candidate",
        ):
            cid = a["candidate_id"]
            if name == "create_candidate":
                if (
                    cid in self.candidates
                    or not a["node_uuids"]
                    or not (evidence or anomalies)
                ):
                    raise ValueError("candidate requires observed source")
                if not set(a["node_uuids"]) <= env.observed_nodes:
                    raise ValueError("unobserved candidate node")
                self.candidates[cid] = {
                    **a,
                    "evidence_refs": list(evidence),
                    "anomaly_refs": list(anomalies),
                    "status": "candidate",
                }
            else:
                if cid not in self.candidates:
                    raise ValueError("unknown candidate")
                if name == "defer_candidate" and (
                    a["review_at"] is None or a["review_at"] <= now
                ):
                    raise ValueError("defer requires future review")
                if name == "attach_candidate":
                    self._case(a["case_id"])["candidate_ids"].append(cid)
                self.candidates[cid].update(a, status=name.removesuffix("_candidate"))
            return
        cid = a["case_id"]
        # 建立新案件并初始化证据、假设与生命周期字段。
        if name == "open_case":
            if (
                cid in self.cases
                or not a["seed_entities"]
                or not set(a["seed_entities"]) <= env.observed_nodes
            ):
                raise ValueError("invalid case seeds")
            if not (evidence or anomalies or a["candidate_id"] in self.candidates):
                raise ValueError("case requires source")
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
                raise ValueError("attach_knowledge requires known knowledge refs")
            case["knowledge_refs"] = sorted(set(case["knowledge_refs"]) | knowledge)
            return
        # 校验叙事关系的真实端点、方向或显式推断依据。
        if name == "append_story_edge":
            if not evidence:
                raise ValueError("story edge requires original evidence")
            known = self.record_ids() | env.observed_edges
            known -= set(self.knowledge)
            if a["source_ref"] not in known or a["target_ref"] not in known:
                raise ValueError("unobserved storyline endpoint")
            if a["inferred"]:
                gap = self.gaps.get(a["unresolved_gap_id"])
                if gap is None or gap["case_id"] != cid or gap["status"] != "open":
                    raise ValueError("inference requires unresolved causal gap")
            elif a["edge_id"]:
                if not any(
                    a["edge_id"] in self.evidence[r]["edge_ids"] for r in evidence
                ):
                    raise ValueError("story edge not grounded")
                edge = env.adapter.edge(a["edge_id"], env.replay.visible)
                if edge is None or (edge.src_uuid, edge.dst_uuid) != (
                    a["source_ref"],
                    a["target_ref"],
                ):
                    raise ValueError("story direction differs from raw edge")
                labels = {
                    "executed": {"execute", "exec", "start"},
                    "read": {"read", "recvfrom", "recvmsg"},
                    "wrote": {"write", "sendto", "sendmsg", "modify"},
                    "connected": {"connect", "message"},
                }
                raw_relation = edge.relation.lower().removeprefix("event_")
                if (
                    a["relation"] in labels
                    and raw_relation not in labels[a["relation"]]
                ):
                    raise ValueError("story relation contradicts raw edge")
            elif a["relation"] != "supports":
                raise ValueError("observed story relation requires raw edge")
            if any(x["story_edge_id"] == a["story_edge_id"] for x in case["storyline"]):
                raise ValueError("duplicate story edge")
            case["storyline"].append({**a, "evidence_refs": sorted(evidence)})
            return
        if name == "resolve_conflict":
            if not evidence or a["conflict_index"] >= len(self.conflicts):
                raise ValueError("invalid conflict resolution")
            self.conflicts[a["conflict_index"]].update(
                status="resolved",
                resolution_evidence=sorted(evidence),
                resolution=a["resolution"],
            )
            return
        if name == "set_focus_case":
            self.focus = cid
            return
        # 创建或修订攻击假设及正常解释。
        if name in ("create_hypothesis", "revise_hypothesis", "add_benign_alternative"):
            hid = a["hypothesis_id"]
            prior = self.hypotheses.get(hid)
            if name == "revise_hypothesis" and (
                prior is None or prior["case_id"] != cid
            ):
                raise ValueError("unknown hypothesis")
            if name != "revise_hypothesis" and prior:
                raise ValueError("duplicate hypothesis")
            if name == "add_benign_alternative" and a["kind"] != "benign":
                raise ValueError("normal alternative must be benign")
            if a["status"] in ("supported", "rejected", "weakened") and not evidence:
                raise ValueError("hypothesis verdict requires raw evidence")
            self.hypotheses[hid] = {
                **a,
                "version": (prior["version"] + 1 if prior else 1),
                "supporting_evidence": (
                    sorted(evidence) if a["status"] == "supported" else []
                ),
                "refuting_evidence": (
                    sorted(evidence) if a["status"] in ("rejected", "weakened") else []
                ),
                "anomaly_refs": sorted(anomalies),
                "knowledge_refs": sorted(knowledge),
                "supersedes": prior,
            }
            case["status"] = "investigating"
            return
        # 记录信息缺口、待查实体和唤醒条件。
        if name in (
            "add_causal_gap",
            "resolve_causal_gap",
            "add_or_resolve_causal_gap",
        ):
            if not set(a["frontier_entities"]) <= env.observed_nodes:
                raise ValueError("unobserved frontier")
            if name == "resolve_causal_gap":
                if (
                    a["gap_id"] not in self.gaps
                    or self.gaps[a["gap_id"]]["case_id"] != cid
                    or not evidence
                ):
                    raise ValueError("gap resolution requires evidence")
                a = {**self.gaps[a["gap_id"]], **a, "status": "resolved"}
            elif not a["question"]:
                raise ValueError("gap requires question")
            if a["gap_id"] in self.gaps and self.gaps[a["gap_id"]]["case_id"] != cid:
                raise ValueError("cross-case gap mutation")
            if a["status"] == "resolved" and not evidence:
                raise ValueError("gap resolution requires raw evidence")
            self.gaps[a["gap_id"]] = {
                **a,
                "evidence_refs": sorted(evidence),
                "knowledge_refs": sorted(knowledge),
            }
            return
        # 把异常与原始证据评估关联到案件判断。
        if name in ("record_anomaly_assessment", "record_evidence_assessment"):
            if name == "record_anomaly_assessment" and (
                not anomalies
                or a["relation"]
                not in ("relevant", "irrelevant", "needs_corroboration")
            ):
                raise ValueError("anomaly cannot establish fact")
            if name == "record_evidence_assessment" and not evidence:
                raise ValueError("assessment requires raw evidence")
            self.assessments.append(
                {
                    **a,
                    "evidence_refs": sorted(evidence),
                    "anomaly_refs": sorted(anomalies),
                    "version": self.version + 1,
                }
            )
            field = a["relation"] + "_evidence"
            if field in case:
                case[field] = sorted(set(case[field]) | evidence)
            return
        if name in ("update_case_assessment", "add_or_remove_provisional_node"):
            nodes = set(a["provisional_malicious_nodes"])
            if not nodes <= env.observed_nodes:
                raise ValueError("unobserved provisional node")
            support = {n for ref in evidence for n in self.evidence[ref]["node_uuids"]}
            if a["provisional_incident_status"] == "ready_to_alert" and (
                not evidence
                or not nodes
                or not nodes <= support
                or not self._benign_checked(case)
            ):
                raise ValueError("every ready node requires raw evidence")
            case.update(a)
            case["supporting_evidence"] = sorted(evidence)
            case["anomaly_refs"] = sorted(anomalies)
            return
        # 校验支撑证据后发布、更新或撤回告警并保留历史。
        if name in ("emit_alert", "update_alert", "retract_alert"):
            aid = a["alert_id"]
            prior = self.alerts.get(aid)
            if (name == "emit_alert" and prior) or (
                name != "emit_alert"
                and (
                    not prior or prior["case_id"] != cid or prior["status"] != "active"
                )
            ):
                raise ValueError("invalid alert transition")
            if not evidence or (
                name != "retract_alert" and not self._alert_ready(case)
            ):
                raise ValueError(
                    "alert requires supported attack and checked competing benign explanation"
                )
            nodes = set(a["predicted_malicious_nodes"])
            supported = {
                n for ref in evidence for n in self.evidence[ref]["node_uuids"]
            }
            if name != "retract_alert" and (
                not nodes or not nodes <= env.observed_nodes or not nodes <= supported
            ):
                raise ValueError("alert node lacks observed evidence")
            edge_ids = set(a["evidence_edge_ids"])
            if not edge_ids <= {
                e for ref in evidence for e in self.evidence[ref]["edge_ids"]
            }:
                raise ValueError("alert edge not in evidence")
            edges = [
                env.adapter.edge(e, env.replay.visible) for e in a["evidence_edge_ids"]
            ]
            if any(e is None for e in edges):
                raise ValueError("invalid or future alert edge")
            if not set(a["anchor_nodes"]) <= nodes:
                raise ValueError("anchor outside alert")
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
            case["status"] = (
                "alerted" if alert["status"] == "active" else "investigating"
            )
            case["provisional_malicious_nodes"] = (
                a["predicted_malicious_nodes"] if alert["status"] == "active" else []
            )
            return
        # 合并案件状态、引用与继承关系。
        if name == "merge_cases":
            other = self._case(a["other_case_id"])
            shared = set(case["frontier"]) & set(other["frontier"])
            bridge = any(
                set(self.evidence[r]["node_uuids"]) & set(case["frontier"])
                and set(self.evidence[r]["node_uuids"]) & set(other["frontier"])
                for r in evidence
            )
            if not shared and not bridge:
                raise ValueError("merge requires observed relation")
            for field in (
                "frontier",
                "supporting_evidence",
                "anomaly_refs",
                "knowledge_refs",
                "provisional_malicious_nodes",
            ):
                case[field] = sorted(set(case[field]) | set(other[field]))
            case["event_time_start"] = min(
                case["event_time_start"], other["event_time_start"]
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
        # 拆分案件实体归属并维护原有事实关联。
        if name == "split_case":
            subset = set(a["node_uuids"])
            rest = set(case["frontier"]) - subset
            if (
                not subset
                or not rest
                or not subset <= set(case["frontier"])
                or a["new_case_id"] in self.cases
                or not evidence
            ):
                raise ValueError("invalid split")
            for ref in evidence:
                for edge in self.evidence[ref]["observation"].get("edges", []):
                    if {edge["src_uuid"], edge["dst_uuid"]} & subset and {
                        edge["src_uuid"],
                        edge["dst_uuid"],
                    } & rest:
                        raise ValueError("split evidence connects components")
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
            case["storyline"] = [
                s for s in case["storyline"] if s not in new["storyline"]
            ]
            for gap in self.gaps.values():
                if gap["case_id"] == cid and set(gap["frontier_entities"]) <= subset:
                    gap["previous_case_id"] = cid
                    gap["case_id"] = a["new_case_id"]
            self.cases[a["new_case_id"]] = new
            return
        if name in ("defer_case", "set_wake_trigger", "set_review_at"):
            if not a["wake_triggers"] and (
                a["review_at"] is None or a["review_at"] <= now
            ):
                raise ValueError("defer requires future trigger")
            case.update(wake_triggers=a["wake_triggers"], review_at=a["review_at"])
            if name == "defer_case":
                case.update(status="deferred", temperature="warm")
            return
        if name == "close_case":
            if (
                not self._benign_checked(case)
                and not a["insufficient_evidence_boundary"]
            ):
                raise ValueError(
                    "close requires benign check or insufficiency boundary"
                )
            case.update(
                status="closed_benign",
                temperature="cold",
                provisional_malicious_nodes=[],
            )
            return
        if name in ("resume_case", "reopen_case"):
            allowed = (
                ("ready_for_review", "deferred")
                if name == "resume_case"
                else ("closed_benign",)
            )
            if case["status"] not in allowed:
                raise ValueError("invalid case recovery")
            case.update(status="investigating", temperature="hot")
            return
        raise ValueError("unsupported memory operation")

    # 根据新事件与复查时间唤醒等待中的案件。
    def wake(self, env):
        if hasattr(env, "match_wake"):
            matches = env.match_wake(
                list(self.cases.values()), list(self.gaps.values())
            )
            for cid, reasons in matches.items():
                self.cases[cid].update(
                    status="ready_for_review", wake_reasons=reasons, temperature="warm"
                )
                self.version += 1
            return matches
        now = env.replay.visible.event_ns
        batch = env.replay.batch
        matches = {}
        # 逐案件匹配新活动和复查期限以唤醒等待调查。
        for case in self.cases.values():
            reasons = []
            if case["review_at"] is not None and now >= case["review_at"]:
                reasons.append("review_deadline")
            triggers = case["wake_triggers"] + [
                t
                for g in self.gaps.values()
                if g["case_id"] == case["case_id"] and g["status"] == "open"
                for t in g["wake_triggers"]
            ]
            for trigger in triggers:
                if (
                    trigger["type"] == "time_deadline"
                    and trigger.get("review_at") is not None
                    and now >= trigger["review_at"]
                ):
                    reasons.append("time_deadline")
                for edge in batch:
                    if trigger["type"] == "entity_activity" and trigger[
                        "node_uuid"
                    ] in (edge.src_uuid, edge.dst_uuid):
                        reasons.append("entity_activity")
                    if (
                        trigger["type"] == "relation"
                        and edge.relation == trigger["relation"]
                        and (
                            not trigger.get("node_uuid")
                            or trigger["node_uuid"] in (edge.src_uuid, edge.dst_uuid)
                        )
                    ):
                        reasons.append("relation")
                    if trigger["type"] == "attribute_match":
                        for n in (edge.src_uuid, edge.dst_uuid):
                            value = env.adapter.node(
                                n, env.replay.visible
                            ).attributes.get(trigger["field"])
                            if digest(value) == trigger["value_hash"]:
                                reasons.append("attribute_match")
            if case["status"] == "alerted" and any(
                set((e.src_uuid, e.dst_uuid)) & set(case["frontier"]) for e in batch
            ):
                reasons.append("alert_activity")
            if reasons:
                case.update(
                    status="ready_for_review",
                    wake_reasons=sorted(set(reasons)),
                    temperature="warm",
                )
                self.version += 1
                matches[case["case_id"]] = case["wake_reasons"]
        return matches

    # 返回当前尚未撤回的有效告警。
    def active_alerts(self):
        return [
            copy.deepcopy(a) for a in self.alerts.values() if a["status"] == "active"
        ]

    # 更新记忆驻留状态并保留事实与案件历史。
    def maintain_lifecycle(
        self, now, cold_after_ns=3_600_000_000_000, archive_after_ns=86_400_000_000_000
    ):
        """TTL changes context residency only; facts and case history stay intact."""
        # 更新上下文驻留级别，保留案件事实与历史记录。
        for case in self.cases.values():
            age = now - case["last_review"]
            old = case["temperature"]
            if case["status"] in ("ready_for_review", "alerted"):
                continue
            if case["status"] in ("closed_benign", "merged"):
                case["temperature"] = "archived" if age >= archive_after_ns else "cold"
            elif case["status"] == "deferred":
                case["temperature"] = "cold" if age >= cold_after_ns else "warm"
            elif case["case_id"] != self.focus and age >= cold_after_ns:
                case["temperature"] = "warm"
            if old != case["temperature"]:
                self.version += 1
                self.history.append(
                    {
                        "version": self.version,
                        "operation": {
                            "op": "deterministic_residency",
                            "case_id": case["case_id"],
                            "from": old,
                            "to": case["temperature"],
                        },
                        "event_time": now,
                    }
                )
