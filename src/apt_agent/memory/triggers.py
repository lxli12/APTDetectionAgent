"""前瞻记忆投影：稳定订阅、反向索引与新窗口单次扫描。"""

from collections import Counter, defaultdict
import copy
import heapq

from pydantic import BaseModel, ConfigDict, Field

from env.schemas import Trigger
from env.tools.feedback import ContractError
from storage import agent_defaults, digest


class TriggerLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    per_case: int = Field(
        default_factory=lambda: agent_defaults()["components"]["memory"]["options"][
            "trigger_limits"
        ]["per_case"],
        gt=0,
    )
    per_run: int = Field(
        default_factory=lambda: agent_defaults()["components"]["memory"]["options"][
            "trigger_limits"
        ]["per_run"],
        gt=0,
    )
    attribute_fields: list[str] = Field(
        default_factory=lambda: [
            "path",
            "cmd",
            "src_addr",
            "src_port",
            "dst_addr",
            "dst_port",
        ]
    )


class TriggerIndex:
    def __init__(self, records=None):
        self.records = copy.deepcopy(records or {})
        self.entities = defaultdict(set)
        self.attributes = defaultdict(set)
        self.deadlines = []
        for key, row in self.records.items():
            if row["status"] == "active":
                self._index(key, row)

    def _index(self, key, row):
        p = row["predicate"]
        if p["type"] == "entity_activity":
            self.entities[p["node_uuid"]].add(key)
        elif p["type"] == "attribute_match":
            self.attributes[(p["field"], p["value_hash"])].add(key)
        else:
            heapq.heappush(self.deadlines, (p["review_at"], key))

    def synchronize(self, desired, now, limits, observed_nodes):
        limits = TriggerLimits.model_validate(limits)
        validated = {}
        for owner, case_id, predicate in desired:
            p = Trigger.model_validate(predicate).model_dump()
            if p["type"] not in ("entity_activity", "attribute_match", "time_deadline"):
                raise ValueError("relation is a filter of entity_activity")
            if p["type"] == "entity_activity" and p["node_uuid"] not in observed_nodes:
                raise ContractError("trigger_entity_must_already_be_observed")
            if (
                p["type"] == "attribute_match"
                and p["field"] not in limits.attribute_fields
            ):
                raise ContractError(
                    "trigger_attribute_is_not_in_the_configured_whitelist"
                )
            key = "TRG-" + digest([owner, p])[7:27]
            old = self.records.get(key)
            if (
                (not old or old["status"] == "cancelled")
                and p["type"] == "time_deadline"
                and p["review_at"] <= now
            ):
                raise ContractError("new_trigger_deadline_must_be_in_the_future")
            validated[key] = {
                "trigger_id": key,
                "case_id": case_id,
                "owner": owner,
                "predicate": p,
            }
        counts = Counter(
            row["case_id"]
            for k, row in validated.items()
            if self.records.get(k, {}).get("status") != "matched"
        )
        if sum(counts.values()) > limits.per_run or any(
            n > limits.per_case for n in counts.values()
        ):
            raise ContractError(
                "trigger_quota_exceeded_existing_subscriptions_are_retained"
            )
        for key, row in self.records.items():
            if row["status"] == "active" and key not in validated:
                self._transition(row, "cancelled", now)
                p = row["predicate"]
                if p["type"] == "entity_activity":
                    self.entities[p["node_uuid"]].discard(key)
                elif p["type"] == "attribute_match":
                    self.attributes[(p["field"], p["value_hash"])].discard(key)
        for key, row in validated.items():
            if key not in self.records:
                self.records[key] = {
                    **row,
                    "status": "active",
                    "activated_at": now,
                    "version": 1,
                }
                self._index(key, self.records[key])
            elif self.records[key]["status"] == "cancelled":
                self._transition(self.records[key], "active", now)
                self.records[key]["activated_at"] = now
                self._index(key, self.records[key])
        if len(self.deadlines) > 2 * len(validated) + 64:
            self.deadlines = [
                (r["predicate"]["review_at"], k)
                for k, r in self.records.items()
                if r["status"] == "active" and r["predicate"]["type"] == "time_deadline"
            ]
            heapq.heapify(self.deadlines)

    @staticmethod
    def _transition(row, status, now):
        row.setdefault("history", []).append(
            {"status": row["status"], "version": row["version"], "until": now}
        )
        row.update(
            status=status,
            ended_at=None if status == "active" else now,
            version=row["version"] + 1,
        )

    def match(self, edges, now, node_reader):
        hits = defaultdict(set)
        while self.deadlines and self.deadlines[0][0] <= now:
            _, key = heapq.heappop(self.deadlines)
            if self.records[key]["status"] == "active":
                hits[key].add(
                    "deadline:" + str(self.records[key]["predicate"]["review_at"])
                )
        fields = {field for field, _ in self.attributes}
        seen_nodes = set()
        for edge in edges:
            for node in (edge.src_uuid, edge.dst_uuid):
                for key in self.entities.get(node, ()):
                    row = self.records[key]
                    relation = row["predicate"].get("relation")
                    if (
                        row["status"] == "active"
                        and edge.event_ns >= row["activated_at"]
                        and (relation is None or relation == edge.relation)
                    ):
                        hits[key].add(edge.edge_id)
                if node not in seen_nodes:
                    attrs = node_reader(node).attributes if fields else {}
                    for field in fields:
                        if field not in attrs:
                            continue
                        for key in self.attributes.get(
                            (field, digest(attrs[field])), ()
                        ):
                            if (
                                self.records[key]["status"] == "active"
                                and edge.event_ns >= self.records[key]["activated_at"]
                            ):
                                hits[key].add(edge.edge_id)
                    seen_nodes.add(node)
        result = defaultdict(list)
        for key, refs in sorted(hits.items()):
            row = self.records[key]
            self._transition(row, "matched", now)
            result[row["case_id"]].append(
                {
                    "trigger_id": key,
                    "wake_reason": row["predicate"]["type"],
                    "matched_observation_refs": sorted(refs),
                }
            )
        return dict(result)


def subscriptions(cases, gaps, alerts, tasks=None):
    for case in cases.values():
        if case["status"] not in (
            "deferred",
            "ready_for_review",
            "investigating",
            "open",
            "alerted",
        ):
            continue
        cid = case["case_id"]
        for p in case["wake_triggers"]:
            yield "case:" + cid, cid, p
        if case.get("review_at") is not None:
            yield "case-deadline:" + cid, cid, {
                "type": "time_deadline",
                "review_at": case["review_at"],
            }
    for gid, gap in gaps.items():
        if gap["status"] == "open" and cases[gap["case_id"]]["status"] not in (
            "closed_benign",
            "closed_inconclusive",
            "merged",
        ):
            for p in gap["wake_triggers"]:
                yield "gap:" + gid, gap["case_id"], p

    # 告警归属独立于案件调度状态；同一告警实体保持稳定订阅身份。
    for aid, alert in alerts.items():
        if alert["status"] == "active":
            for node in sorted(set(alert["predicted_malicious_nodes"])):
                yield "alert:" + aid, alert["case_id"], {
                    "type": "entity_activity",
                    "node_uuid": node,
                }

    for tid, task in (tasks or {}).items():
        if task["state"] != "waiting":
            continue
        wake = task["wake"]
        if "after" in wake:
            from apt_agent.validation import utc_ns

            predicate = {"type": "time_deadline", "review_at": utc_ns(wake["after"])}
        else:
            predicate = {"type": "entity_activity", "node_uuid": wake["node_uuid"]}
        yield "task:" + tid, task["case_id"], predicate
