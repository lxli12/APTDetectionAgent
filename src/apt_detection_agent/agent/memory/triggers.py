"""前瞻记忆投影：稳定订阅、反向索引与新窗口单次扫描。"""

from collections import Counter, defaultdict
from contextlib import ExitStack
import copy
import heapq
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from apt_detection_agent.agent.memory.records import RecordChanges, Trigger
from apt_detection_agent.environment.tools.feedback import ContractError, utc_ns
from apt_detection_agent.utils.configuration import agent_defaults
from apt_detection_agent.utils.storage import digest


class TriggerLimits(BaseModel):
    """管理前瞻订阅容量；空值表示不设数量上限。"""

    model_config = ConfigDict(extra="forbid")
    per_case: Optional[int] = Field(default_factory=lambda: agent_defaults()["memory"]["trigger_limits"]["per_case"], gt=0)
    per_run: Optional[int] = Field(default_factory=lambda: agent_defaults()["memory"]["trigger_limits"]["per_run"], gt=0)
    deadline_heap_rebuild_factor: float = Field(
        default_factory=lambda: agent_defaults()["memory"]["trigger_limits"]["deadline_heap_rebuild_factor"], gt=1
    )
    deadline_heap_rebuild_slack: int = Field(
        default_factory=lambda: agent_defaults()["memory"]["trigger_limits"]["deadline_heap_rebuild_slack"], ge=0
    )


class TriggerIndex:
    """维护实体反向索引和时间最小堆，对新窗口单次匹配。"""

    def __init__(self, records=None):
        """从持久订阅重建活动实体索引和期限堆。"""
        self.records = copy.deepcopy(records or {})
        self.entities = defaultdict(set)
        self.deadlines = []
        for key, row in self.records.items():
            if row["status"] == "active":
                self._index(key, row)

    def synchronize(self, desired, now, limits, observed_nodes):
        """独立使用索引时一次提交已验证的订阅变更。"""
        changes = self.prepare_sync(desired, now, limits, observed_nodes)
        with ExitStack() as undo:
            self.publish_sync(changes, undo)
            undo.pop_all()

    def prepare_sync(self, desired, now, limits, observed_nodes):
        """先验证来源、期限和配额，再应用订阅新增、取消及重新激活。"""
        limits = TriggerLimits.model_validate(limits)
        validated = {}
        for owner, case_id, predicate in desired:
            p = Trigger.model_validate(predicate).model_dump()
            if p["type"] == "entity_activity" and p["node_uuid"] not in observed_nodes:
                raise ContractError("trigger_entity_must_already_be_observed")
            key = "TRG-" + digest([owner, p])[7:27]
            old = self.records.get(key)
            if (not old or old["status"] == "cancelled") and p["type"] == "time_deadline" and p["review_at"] <= now:
                raise ContractError("new_trigger_deadline_must_be_in_the_future")
            validated[key] = {"trigger_id": key, "case_id": case_id, "owner": owner, "predicate": p}
        if limits.per_case is not None or limits.per_run is not None:
            counts = Counter(row["case_id"] for k, row in validated.items() if self.records.get(k, {}).get("status") != "matched")
            if (limits.per_run is not None and sum(counts.values()) > limits.per_run) or (
                limits.per_case is not None and any(n > limits.per_case for n in counts.values())
            ):
                raise ContractError("trigger_quota_exceeded_existing_subscriptions_are_retained")
        records = RecordChanges(self.records)
        entities = RecordChanges(self.entities)
        additions = []
        for key, old in self.records.items():
            if old["status"] == "active" and key not in validated:
                row = records[key] = copy.deepcopy(old)
                self._transition(row, "cancelled", now)
                predicate = row["predicate"]
                if predicate["type"] == "entity_activity":
                    node = predicate["node_uuid"]
                    entities[node] = entities[node] - {key}
        for key, value in validated.items():
            old = self.records.get(key)
            if old is None:
                records[key] = {**value, "status": "active", "activated_at": now, "version": 1}
            elif old["status"] == "cancelled":
                row = records[key] = copy.deepcopy(old)
                self._transition(row, "active", now)
                row["activated_at"] = now
            else:
                continue
            predicate = value["predicate"]
            if predicate["type"] == "entity_activity":
                node = predicate["node_uuid"]
                entities[node] = entities.get(node, set()) | {key}
            else:
                additions.append((predicate["review_at"], key))
        replacement = None
        if len(self.deadlines) + len(additions) > limits.deadline_heap_rebuild_factor * len(validated) + limits.deadline_heap_rebuild_slack:
            replacement = [
                (r["predicate"]["review_at"], k) for k, r in records.items()
                if r["status"] == "active" and r["predicate"]["type"] == "time_deadline"
            ]
            heapq.heapify(replacement)
        return records, entities, additions, replacement

    def publish_sync(self, changes, undo):
        """发布已验证的触发变更，并使其随记忆事务一起回滚。"""
        records, entities, additions, replacement = changes
        records.publish(undo)
        entities.publish(undo)
        if replacement is not None:
            undo.callback(setattr, self, "deadlines", self.deadlines)
            self.deadlines = replacement
        elif additions:
            inserted = []
            undo.callback(self._undo_deadlines, inserted)
            for entry in additions:
                heapq.heappush(self.deadlines, entry)
                inserted.append(entry)

    def _undo_deadlines(self, additions):
        """撤回本批追加的期限，恢复原有堆的排序约束。"""
        for entry in additions:
            self.deadlines.remove(entry)
        heapq.heapify(self.deadlines)

    def match(self, edges, now):
        """匹配到期时间或激活后的实体事件，每个订阅只触发一次。"""
        hits = defaultdict(set)
        while self.deadlines and self.deadlines[0][0] <= now:
            _, key = heapq.heappop(self.deadlines)
            if self.records[key]["status"] == "active":
                hits[key].add("deadline:" + str(self.records[key]["predicate"]["review_at"]))
        for edge in edges:
            for node in (edge.src_uuid, edge.dst_uuid):
                for key in self.entities.get(node, ()):
                    row = self.records[key]
                    if row["status"] == "active" and edge.event_ns >= row["activated_at"]:
                        hits[key].add(edge.edge_id)
        result = defaultdict(list)
        for key, refs in sorted(hits.items()):
            row = self.records[key]
            if row["owner"].startswith("alert:"):
                row["activated_at"] = now
            else:
                self._transition(row, "matched", now)
                if row["predicate"]["type"] == "entity_activity":
                    self.entities[row["predicate"]["node_uuid"]].discard(key)
            result[row["case_id"]].append(
                {"trigger_id": key, "wake_reason": row["predicate"]["type"], "node_uuid": row["predicate"].get("node_uuid"), "matched_count": len(refs), "matched_observation_refs": sorted(refs), "read_hint": "Use the supplied matched window bounds to review this activity or due task; matches are review leads, not evidence of maliciousness."}
            )
        return dict(result)
    def _index(self, key, row):
        """将活动订阅加入实体索引或时间堆。"""
        p = row["predicate"]
        if p["type"] == "entity_activity":
            self.entities[p["node_uuid"]].add(key)
        else:
            heapq.heappush(self.deadlines, (p["review_at"], key))

    @staticmethod
    def _transition(row, status, now):
        """保存订阅状态变化并推进版本和结束时间。"""
        row.setdefault("history", []).append({"status": row["status"], "version": row["version"], "until": now})
        row.update(status=status, ended_at=None if status == "active" else now, version=row["version"] + 1)


def wake_view(hit):
    """只向调查状态投影唤醒原因和实体定位，不展开全部事件ID。"""
    return {key: value for key, value in hit.items() if key != "matched_observation_refs"}


def subscriptions(alerts, tasks):
    # 告警归属独立于案件调度状态；同一告警实体保持稳定订阅身份。
    """从有效告警和等待任务生成身份稳定的前瞻订阅。"""
    for aid, alert in alerts.items():
        if alert["status"] == "active":
            for node in sorted(set(alert["predicted_malicious_nodes"])):
                yield "alert:" + aid, alert["case_id"], {"type": "entity_activity", "node_uuid": node}

    for tid, task in tasks.items():
        if task["state"] != "waiting":
            continue
        wake = task["wake"]
        if "after" in wake:
            predicate = {"type": "time_deadline", "review_at": utc_ns(wake["after"])}
        else:
            predicate = {"type": "entity_activity", "node_uuid": wake["node_uuid"]}
        yield "task:" + tid, task["case_id"], predicate
