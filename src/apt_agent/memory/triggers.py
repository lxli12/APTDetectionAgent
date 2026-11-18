"""前瞻记忆投影：稳定订阅、反向索引与新窗口单次扫描。"""

# 模块关系：任务／告警订阅 → 索引同步与限制校验 → 新窗口事件匹配 → 状态转换；命中仅唤醒调查，不自动产生恶意判断。

from collections import Counter, defaultdict
import copy
import heapq

from pydantic import BaseModel, ConfigDict, Field

from env.schemas import Trigger
from env.tools.feedback import ContractError
from storage import agent_defaults, digest


# 类型职责：限制触发订阅与实体数量的配置合同。
class TriggerLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # 字段：per_case — 每个案件允许的触发订阅数量上限。
    per_case: int = Field(
        default_factory=lambda: agent_defaults()["memory"]["trigger_limits"][
            "per_case"
        ],
        gt=0,
    )
    # 字段：per_run — 整次运行允许的触发订阅数量上限。
    per_run: int = Field(
        default_factory=lambda: agent_defaults()["memory"]["trigger_limits"]["per_run"],
        gt=0,
    )


# 类型职责：实体与时间触发索引；只产生复查命中，不替模型作恶意判断。
class TriggerIndex:
    # 用途：初始化 TriggerIndex 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：records：trigger_id 到订阅状态记录的映射；None 表示空索引，恢复时只为 active 订阅建立索引。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, records=None):
        self.records = copy.deepcopy(records or {})
        self.entities = defaultdict(set)
        self.deadlines = []
        for key, row in self.records.items():
            if row["status"] == "active":
                self._index(key, row)

    # 用途：建立当前记录的索引，供后续身份查询或触发匹配使用。
    # 输入：key：映射键或内容寻址身份。
    #       row：当前处理的一条记录或序列元素。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def _index(self, key, row):
        p = row["predicate"]
        if p["type"] == "entity_activity":
            self.entities[p["node_uuid"]].add(key)
        else:
            heapq.heappush(self.deadlines, (p["review_at"], key))

    # 用途：同步外部执行状态或订阅，完成后才继续依赖该状态的计算。
    # 输入：desired：由 (owner, case_id, predicate) 元组组成的目标订阅迭代器。
    #       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
    #       limits：对应模块的执行／分页／触发限制配置。
    #       observed_nodes：环境已经释放且可引用的实体集合。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：同步 records 和实体反向索引，按需清理 deadlines 堆中的失效订阅。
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

    # 用途：更新触发记录的状态和转换元数据，供唤醒审计与恢复使用。
    # 输入：row：当前处理的一条记录或序列元素。
    #       status：待写入的运行或记录状态。
    #       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：在本次释放的数据与截止时间上匹配触发条件，返回命中及更新后的触发记录。
    # 输入：edges：当前图窗口的事件边集合。
    #       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
    # 返回：case_id 到命中列表的字典；每项含 trigger_id、wake_reason、matched_observation_refs；命中订阅转为 matched。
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


# 用途：从有效告警与等待任务生成触发订阅，供窗口开放时的自动唤醒使用。
# 输入：alerts：已保存告警的当前状态或历史集合。
#       tasks：task_id 到当前调查任务的映射，仅 waiting 任务按 wake 条件生成订阅。
# 返回：迭代产出：('alert:' + aid, alert['case_id'], {'type': 'entity_activity', 'node_uuid':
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
            from apt_agent.validation import utc_ns

            predicate = {"type": "time_deadline", "review_at": utc_ns(wake["after"])}
        else:
            predicate = {"type": "entity_activity", "node_uuid": wake["node_uuid"]}
        yield "task:" + tid, task["case_id"], predicate
