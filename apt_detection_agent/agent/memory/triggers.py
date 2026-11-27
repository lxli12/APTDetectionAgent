"""前瞻记忆投影：稳定订阅、反向索引与新窗口单次扫描。"""

from collections import Counter, defaultdict
import copy
import heapq
from pydantic import BaseModel, ConfigDict, Field
from apt_detection_agent.agent.memory.records import Trigger
from apt_detection_agent.environment.tools.feedback import ContractError
from apt_detection_agent.utils.storage import digest
from apt_detection_agent.utils.configuration import agent_defaults
from apt_detection_agent.environment.tools.feedback import utc_ns





class TriggerLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    per_case: int = Field(
        default_factory=lambda: agent_defaults()["memory"]["trigger_limits"][
            "per_case"
        ],
        gt=0,
    )
    per_run: int = Field(
        default_factory=lambda: agent_defaults()["memory"]["trigger_limits"]["per_run"],
        gt=0,
    )


class TriggerIndex:
    def __init__(self, records=None):
        self.records = copy.deepcopy(records or {})
        self.entities = defaultdict(set)
        self.deadlines = []
        for key, row in self.records.items():
            if row["status"] == "active":
                self._index(key, row)

    def _index(self, key, row):
        p = row["predicate"]
        if p["type"] == "entity_activity":
            self.entities[p["node_uuid"]].add(key)
        else:
            heapq.heappush(self.deadlines, (p["review_at"], key))

    def synchronize(self, desired, now, limits, observed_nodes):
        limits = TriggerLimits.model_validate(limits)
        validated = {}
        for owner, case_id, predicate in desired:
            p = Trigger.model_validate(predicate).model_dump()
            if p["type"] == "entity_activity" and p["node_uuid"] not in observed_nodes:
                raise ContractError("trigger_entity_must_already_be_observed")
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

    def match(self, edges, now):
        hits = defaultdict(set)
        while self.deadlines and self.deadlines[0][0] <= now:
            _, key = heapq.heappop(self.deadlines)
            if self.records[key]["status"] == "active":
                hits[key].add(
                    "deadline:" + str(self.records[key]["predicate"]["review_at"])
                )
        for edge in edges:
            for node in (edge.src_uuid, edge.dst_uuid):
                for key in self.entities.get(node, ()):
                    row = self.records[key]
                    if (
                        row["status"] == "active"
                        and edge.event_ns >= row["activated_at"]
                    ):
                        hits[key].add(edge.edge_id)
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


# node})；或 ('task:' + tid, task['case_id'], predicate)。
def subscriptions(alerts, tasks):
    # 告警归属独立于案件调度状态；同一告警实体保持稳定订阅身份。
    for aid, alert in alerts.items():
        if alert["status"] == "active":
            for node in sorted(set(alert["predicted_malicious_nodes"])):
                yield "alert:" + aid, alert["case_id"], {
                    "type": "entity_activity",
                    "node_uuid": node,
                }

    for tid, task in tasks.items():
        if task["state"] != "waiting":
            continue
        wake = task["wake"]
        if "after" in wake:

            predicate = {"type": "time_deadline", "review_at": utc_ns(wake["after"])}
        else:
            predicate = {"type": "entity_activity", "node_uuid": wake["node_uuid"]}
        yield "task:" + tid, task["case_id"], predicate
