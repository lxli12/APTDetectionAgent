"""调查状态：不可变知识存储、记忆查询、证据规则、原子事务、领域更新和生命周期。"""

# 延迟解析类型标注，避免类型声明造成运行时循环依赖。
from __future__ import annotations

# 创建独立记忆副本，避免试算修改真实状态。
import copy

# 引入 IncidentAlert, KnowledgeCard，供本模块下面的接口使用。
from env.schemas import (
    IncidentAlert,
    KnowledgeCard,
    TERMINAL_CASE_STATUSES,
    CLOSED_CASE_STATUSES,
)

# 引入 digest，供本模块下面的接口使用。
from storage import digest

# 提供不可变、读取时分离副本的知识卡存储。


# 限制知识记录修改并保持稳定的生产者关联。
class ImmutableKnowledgeStore(dict):
    # 校验并保存新知识卡，拒绝同一标识下的内容变化。
    def add(self, card):
        # 将row设为KnowledgeCard.model_validate 的返回值的结构化字段。
        row = KnowledgeCard.model_validate(card).model_dump()
        # 将key设为row['knowledge_id']。
        key = row["knowledge_id"]
        # 将上一状态设为dict中键self的值或默认值。
        prior = dict.get(self, key)
        # 满足以下条件时处理该分支：上一状态 不是 空值。
        if prior is not None:
            # 满足以下条件时处理该分支：上一状态 不同于 row。
            if prior != row:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("immutable knowledge card changed")
            # 返回假。
            return False
        # 调用 dict.__setitem__；目标为 dict。
        dict.__setitem__(self, key, copy.deepcopy(row))
        # 返回真。
        return True

    # 校验键与知识标识一致后通过不可变写入接口添加。
    def __setitem__(self, key, value):
        # 满足以下条件时处理该分支：key 不同于 value['knowledge_id']。
        if key != value["knowledge_id"]:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("knowledge key mismatch")
        # 纳入当前集合；目标为 self。
        self.add(value)

    # 返回指定知识卡的深拷贝。
    def __getitem__(self, key):
        # 返回dict.__getitem__ 的返回值的独立副本。
        return copy.deepcopy(dict.__getitem__(self, key))

    # 返回知识卡或默认值的深拷贝。
    def get(self, key, default=None):
        # 返回dict中键self的值或默认值的独立副本。
        return copy.deepcopy(dict.get(self, key, default))

    # 返回与内部存储分离的键值视图。
    def items(self):
        # 返回self的字典的独立副本的键值对。
        return copy.deepcopy(dict(self)).items()

    # 返回与内部存储分离的知识卡视图。
    def values(self):
        # 返回self的字典的独立副本的值集合。
        return copy.deepcopy(dict(self)).values()

    # 复制全部知识记录并保留不可变存储类型。
    def __deepcopy__(self, memo):
        # 将result设为type(self) 的返回值。
        result = type(self)()
        # 依次处理dict的值集合中的row。
        for row in dict.values(self):
            # 纳入当前集合；目标为 result。
            result.add(row)
        # 返回result。
        return result

    # 拒绝删除已有知识记录。
    def __delitem__(self, key):
        # 抛出 TypeError，具体失败原因保留在下面的英文消息中。
        raise TypeError("knowledge records are immutable")

    # 拒绝清空不可变知识存储。
    def clear(self):
        # 抛出 TypeError，具体失败原因保留在下面的英文消息中。
        raise TypeError("knowledge records are immutable")

    # 拒绝移除指定知识记录。
    def pop(self, *args):
        # 抛出 TypeError，具体失败原因保留在下面的英文消息中。
        raise TypeError("knowledge records are immutable")

    # 拒绝弹出知识记录。
    def popitem(self):
        # 抛出 TypeError，具体失败原因保留在下面的英文消息中。
        raise TypeError("knowledge records are immutable")

    # 逐项通过不可变写入规则添加知识卡。
    def update(self, *args, **kwargs):
        # 依次处理*args的字典的键值对中的key、value。
        for key, value in dict(*args, **kwargs).items():
            # 将self[key]设为value。
            self[key] = value

    # 仅在键不存在时校验并添加默认知识卡。
    def setdefault(self, key, default=None):
        # 满足以下条件时处理该分支：key 不属于 self。
        if key not in self:
            # 将self[key]设为default。
            self[key] = default
        # 返回self[key]。
        return self[key]

    # 通过受控更新实现字典合并赋值。
    def __ior__(self, other):
        # 合并当前状态；目标为 self。
        self.update(other)
        # 返回self。
        return self


# 以事务方式维护调查案件、假设、证据引用、告警与唤醒条件。


# 管理调查期间的结构化记忆与案件生命周期。
class MemoryController:
    # 初始化实例持有的配置和状态。
    def __init__(self, run_id, partition):
        # 将self.运行标识、self.数据分区设为运行标识、数据分区。
        self.run_id, self.partition = run_id, partition
        # 将self.已提交状态版本设为0。
        self.version = 0
        # 将self.当前焦点案件设为空值。
        self.focus = None
        # 将self.案件集合设为按字段组织的记录。
        self.cases = {}
        # 将self.候选线索设为按字段组织的记录。
        self.candidates = {}
        # 将self.调查假设设为按字段组织的记录。
        self.hypotheses = {}
        # 将self.待解缺口设为按字段组织的记录。
        self.gaps = {}
        # 将self.告警集合设为按字段组织的记录。
        self.alerts = {}
        # 将self.知识卡设为ImmutableKnowledgeStore 的返回值。
        self.knowledge = ImmutableKnowledgeStore()
        # 将self.原始证据卡设为按字段组织的记录。
        self.evidence = {}
        # 将self.异常卡设为按字段组织的记录。
        self.anomalies = {}
        # 将self.已观察实体设为按字段组织的记录。
        self.entities = {}
        # 将self.属性冲突设为空列表。
        self.conflicts = []
        # 将self.证据判断设为空列表。
        self.assessments = []
        # 将self.记忆变更历史设为空列表。
        self.history = []
        # 将self.告警生命周期历史设为空列表。
        self.alert_history = []
        # 将self.近期查询记录设为空列表。
        self.queries = []
        # 将self.检测器选择记录设为空列表。
        self.detector_choices = []
        # 将self.临时攻击判断快照设为空列表。
        self.provisional_snapshots = []

    # 深拷贝当前记忆以支持检查点和事务回滚。
    def snapshot(self):
        # 返回vars 的返回值的独立副本。
        return copy.deepcopy(vars(self))

    # 从快照恢复案件、卡片与告警状态。
    def restore(self, data):
        # 满足以下条件时处理该分支：data['run_id'] 不同于 self.运行标识 或 data['partition'] 不同于 self.数据分区。
        if data["run_id"] != self.run_id or data["partition"] != self.partition:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("cross-run memory restore")
        # 合并当前状态；目标为 self.__dict__。
        self.__dict__.update(copy.deepcopy(data))
        # 将self.知识卡设为ImmutableKnowledgeStore 的返回值。
        self.knowledge = ImmutableKnowledgeStore()
        # 依次处理data['knowledge']的值集合中的card。
        for card in data["knowledge"].values():
            # 纳入当前集合；目标为 self.知识卡。
            self.knowledge.add(card)

    # 记录已完成的查询；查询摘要、持久化与版本都由记忆模块管理。
    def record_query(self, decision, result, context, visible_until):
        # 查询历史仅保存实际动作、反馈和当时的数据可见上界。
        # 把 1 累计到 调查记忆.已提交状态版本。
        self.version += 1
        # 追加当前记录；目标为 调查记忆.近期查询记录。
        self.queries.append(
            {
                # 字段 decision_id：记录 条件成立时取 结构化决策.决策标识，否则取 空值。
                "decision_id": decision.decision_id if decision else None,
                # 查询历史按案件归属，跨窗口不会误当同一查询。
                "case_id": (
                    decision.focus_case_id if decision else context.get("focus_case_id")
                ),
                # 字段 tool：记录 条件成立时取 result.tool_name，否则取 空值。
                "tool": result.tool_name if result else None,
                # 字段 status：记录 条件成立时取 result.status，否则取 空值。
                "status": result.status if result else None,
                # 字段 arguments：记录 条件成立时取 结构化决策.next_action.arguments，否则取 按字段组织的记录。
                "arguments": decision.next_action.arguments if decision else {},
                # 字段 error：记录 条件成立时取 result.error，否则取 空值。
                "error": result.error if result else None,
                # 按下面的完整表达式计算或检查该状态。
                "card_refs": (
                    (
                        # 取值：result.evidence_card_ids。
                        result.evidence_card_ids
                        # 取值：result.anomaly_card_ids。
                        + result.anomaly_card_ids
                        # 取值：result.knowledge_card_ids。
                        + result.knowledge_card_ids
                        + [
                            c[k]
                            for c in result.payload.get("cards", [])
                            for k in ("evidence_id", "anomaly_id", "knowledge_id")
                            if k in c
                        ]
                    )
                    # 继续限定当前结果的迭代或筛选条件：if result。
                    if result
                    # 取值：空列表。
                    else []
                ),
                # 字段 page：记录 条件成立时取 result.page，否则取 空值。
                "page": result.page if result else None,
                # 字段 visible_until_exclusive：记录 env.observe 的返回值['visible_until_exclusive']。
                "visible_until_exclusive": visible_until,
                # 字段 workflow_phase：记录 条件成立时取 结构化决策.next_action.workflow_phase，否则取 空值。
                "workflow_phase": (
                    # 取值：条件成立时取 结构化决策.next_action.workflow_phase，否则取 空值。
                    decision.next_action.workflow_phase
                    # 继续限定当前分支或筛选项，条件以本行表达式为准。
                    if decision
                    # 未满足条件时明确记录缺失值。
                    else None
                ),
            }
        )

    # ── 查询接口：按案件与数据时间汇总已执行的查询 ──
    def query_summary(self, case_id, visible_until, limit=12):
        # 同参数、同数据前缀的查询合并计数，卡片正文仍只保存在证据存储。
        groups = {}
        for row in self.queries:
            if (
                row.get("case_id") != case_id
                or row.get("visible_until_exclusive") != visible_until
            ):
                continue
            # 不合并不同页、不同工具或不同时间范围。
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
            # 成功计数与返回记录表示查询进度，不表示攻击判断成立。
            item["attempts"] += 1
            item["successful_calls"] += row.get("status") == "ok"
            item["last_status"] = row.get("status")
            item["last_error"] = row.get("error")
            item["card_refs"] = sorted(
                set(item["card_refs"]) | set(row.get("card_refs", []))
            )
        # 反复执行的查询优先展示，避免其在近期操作截断后完全消失。
        return sorted(groups.values(), key=lambda item: item["attempts"], reverse=True)[
            :limit
        ]

    # 汇总可被调查操作引用的记录标识。
    def record_ids(self):
        # 按下面的完整表达式计算或检查该状态。
        return (
            # 取值：self.案件集合的去重集合。
            set(self.cases)
            # 取值：self.候选线索的去重集合。
            | set(self.candidates)
            # 取值：self.调查假设的去重集合。
            | set(self.hypotheses)
            # 取值：self.待解缺口的去重集合。
            | set(self.gaps)
            # 取值：self.告警集合的去重集合。
            | set(self.alerts)
            # 取值：self.原始证据卡的去重集合。
            | set(self.evidence)
            # 取值：self.异常卡的去重集合。
            | set(self.anomalies)
            # 取值：self.已观察实体的去重集合。
            | set(self.entities)
            # 取值：self.知识卡的去重集合。
            | set(self.knowledge)
        )

    # 吸收环境已公开的证据、异常和知识卡。
    def ingest(self, env):
        # 将状态变化标记设为假。
        changed = False
        # 依次处理交互环境.知识卡的值集合中的card。
        for card in env.knowledge.values():
            # 将状态变化标记设为self.knowledge.add 的返回值 或 状态变化标记。
            changed = self.knowledge.add(card.model_dump()) or changed
        # 接收新证据和异常卡，并检查已有记录的生产者身份。
        for kind in ("evidence", "anomalies"):
            # 将store设为getattr 的返回值。
            store = getattr(self, kind)
            # 依次处理getattr 的返回值的键值对中的key、card。
            for key, card in getattr(env, kind).items():
                # 满足以下条件时处理该分支：key 属于 store。
                if key in store:
                    # 跳过当前项，继续处理下一项。
                    continue
                # 将状态变化标记设为真。
                changed = True
                # 将store[key]设为card的结构化字段。
                store[key] = card.model_dump()
                # 依次处理card.节点标识中的uuid。
                for uuid in card.node_uuids:
                    # 将node设为env.adapter.node 的返回值的结构化字段。
                    node = env.adapter.node(uuid, env.replay.visible).model_dump()
                    # 将entity设为self.entities.setdefault 的返回值。
                    entity = self.entities.setdefault(
                        # 取值：uuid。
                        uuid,
                        {
                            # 字段 node_uuid：记录 uuid。
                            "node_uuid": uuid,
                            # 字段 node_type：记录 node['node_type']。
                            "node_type": node["node_type"],
                            # 字段 attribute_observations：记录 按字段组织的记录。
                            "attribute_observations": {},
                            # 字段 first_seen_event_time：记录 card.event_time_min。
                            "first_seen_event_time": card.event_time_min,
                            # 字段 last_seen_event_time：记录 card.event_time_max。
                            "last_seen_event_time": card.event_time_max,
                            # 字段 first_observed_at：记录 交互环境.replay.当前数据可见上界.event_ns。
                            "first_observed_at": env.replay.visible.event_ns,
                            # 字段 last_observed_at：记录 交互环境.replay.当前数据可见上界.event_ns。
                            "last_observed_at": env.replay.visible.event_ns,
                            # 字段 evidence_refs：记录 空列表。
                            "evidence_refs": [],
                            # 字段 anomaly_refs：记录 空列表。
                            "anomaly_refs": [],
                            # 字段 coverage：记录 空列表。
                            "coverage": [],
                        },
                    )
                    # 将entity['first_seen_event_time']设为按以下迭代与筛选条件收集的结果的最小值。
                    entity["first_seen_event_time"] = min(
                        (
                            # 取值：v。
                            v
                            # 继续限定当前结果的迭代或筛选条件：for v in (。
                            for v in (
                                # 取值：entity['first_seen_event_time']。
                                entity["first_seen_event_time"],
                                # 取值：card.event_time_min。
                                card.event_time_min,
                            )
                            # 继续限定当前结果的迭代或筛选条件：if v is not None。
                            if v is not None
                        ),
                        # 参数 default：使用 空值。
                        default=None,
                    )
                    # 将entity['last_seen_event_time']设为按以下迭代与筛选条件收集的结果的最大值。
                    entity["last_seen_event_time"] = max(
                        (
                            # 取值：v。
                            v
                            # 继续限定当前结果的迭代或筛选条件：for v in (。
                            for v in (
                                # 取值：entity['last_seen_event_time']。
                                entity["last_seen_event_time"],
                                # 取值：card.event_time_max。
                                card.event_time_max,
                            )
                            # 继续限定当前结果的迭代或筛选条件：if v is not None。
                            if v is not None
                        ),
                        # 参数 default：使用 空值。
                        default=None,
                    )
                    # 将entity['last_observed_at']设为交互环境.replay.当前数据可见上界.event_ns。
                    entity["last_observed_at"] = env.replay.visible.event_ns
                    # 追加当前记录；目标为 entity[条件成立时取 'evidence_refs'，否则取 'anomaly_refs']。
                    entity[
                        # 取值：条件成立时取 'evidence_refs'，否则取 'anomaly_refs'。
                        "evidence_refs" if kind == "evidence" else "anomaly_refs"
                        # 取值：key。
                    ].append(key)
                    # 满足以下条件时处理该分支：kind 等于 'evidence'。
                    if kind == "evidence":
                        # 追加当前记录；目标为 entity['coverage']。
                        entity["coverage"].append(card.coverage)
                    # 依次处理node['attributes']的键值对中的attr、value。
                    for attr, value in node["attributes"].items():
                        # 将observations设为entity['attribute_observations'].setdefault 的返回值。
                        observations = entity["attribute_observations"].setdefault(
                            # 取值：attr。
                            attr,
                            [],
                        )
                        # 满足以下条件时处理该分支：不满足（以下条件至少一项成立）。
                        if not any(x["value"] == value for x in observations):
                            # 满足以下条件时处理该分支：observations。
                            if observations:
                                # 追加当前记录；目标为 self.属性冲突。
                                self.conflicts.append(
                                    {
                                        # 字段 subject：记录 uuid。
                                        "subject": uuid,
                                        # 字段 attribute：记录 attr。
                                        "attribute": attr,
                                        # 字段 claims：记录 按以下迭代与筛选条件收集的结果 加上 key。
                                        "claims": [x["source"] for x in observations]
                                        # 取值：key。
                                        + [key],
                                        # 字段 status：记录 'unresolved'。
                                        "status": "unresolved",
                                    }
                                )
                            # 追加当前记录；目标为 observations。
                            observations.append(
                                {
                                    # 字段 value：记录 value。
                                    "value": value,
                                    # 字段 source：记录 key。
                                    "source": key,
                                    # 字段 observed_at：记录 交互环境.replay.当前数据可见上界.event_ns。
                                    "observed_at": env.replay.visible.event_ns,
                                }
                            )
        # 满足以下条件时处理该分支：状态变化标记。
        if changed:
            # 把 1 累计到 self.已提交状态版本。
            self.version += 1

    # 取得指定案件并校验其存在性。
    def _case(self, case_id):
        # 满足以下条件时处理该分支：case_id 不属于 self.案件集合。
        if case_id not in self.cases:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unknown case")
        # 返回self.案件集合[case_id]。
        return self.cases[case_id]

    # ── 证据与结论：卡片是观察，假设状态是模型解释 ──
    def _require_conclusive_evidence(self, refs):
        # 比较卡的确定性可用性必须先满足，语义真假仍由证据审阅与独立评价判定。
        for ref in refs:
            # 原始图证据和统计比较采用各自的可用性条件。
            observation = self.evidence[ref]["observation"]
            # 统计比较必须拥有完整的参考结果；空字典也表示未完成。
            if "reference" in observation and (
                not observation["reference"]
                or any(
                    not item.get("comparison_complete", False)
                    for item in observation["reference"].values()
                )
            ):
                # 允许将这类卡记录为 unresolved，但不能据此提交支持或反驳结论。
                raise ValueError("incomplete comparison cannot establish conclusion")

    def _benign_reviewed(self, case):
        # 告警前检查正常解释；被反驳的正常假设满足审阅条件，但不满足正常结案。
        return any(
            h["case_id"] == case["case_id"]
            and h["kind"] == "benign"
            and h["status"] in ("supported", "weakened", "rejected")
            and (h["supporting_evidence"] or h["refuting_evidence"])
            for h in self.hypotheses.values()
        )

    def _benign_supported(self, case):
        # 仅受支持且有原始证据的正常假设满足正常结案条件。
        return any(
            h["case_id"] == case["case_id"]
            and h["kind"] == "benign"
            and h["status"] == "supported"
            and h["supporting_evidence"]
            for h in self.hypotheses.values()
        )

    def _close_case(self, case, arguments):
        # 先验证结案条件，再一次性写入状态，避免出现半完成的结案。
        outcome = arguments["outcome"]
        # 活跃告警必须通过告警操作处理，结案不能暗中清除告警语义。
        if any(
            a["case_id"] == case["case_id"] and a["status"] == "active"
            for a in self.alerts.values()
        ):
            raise ValueError("closure requires resolved active alerts")
        # 正常结案需要支持的正常解释，且不能留下受支持的攻击解释。
        if outcome == "benign":
            if not self._benign_supported(case):
                raise ValueError("benign closure requires supported explanation")
            # 对已有结论也复核卡片，避免把历史不完整比较继续用于结案。
            for hypothesis in self.hypotheses.values():
                if hypothesis["case_id"] != case["case_id"]:
                    continue
                if hypothesis["status"] == "supported":
                    if hypothesis["kind"] == "attack":
                        raise ValueError("closure has conflicting supported attack")
                    self._require_conclusive_evidence(hypothesis["supporting_evidence"])
        # 保存解释来源与证据边界，独立评价不会把停止调查等同于 GT 正常。
        case.update(
            status="closed_benign" if outcome == "benign" else "closed_inconclusive",
            temperature="cold",
            provisional_malicious_nodes=[],
            provisional_incident_status=(
                "likely_benign" if outcome == "benign" else "unresolved"
            ),
            closure={**arguments, "source": "model"},
        )

    # 核验告警所需证据、节点与调查条件。
    def _alert_ready(self, case):
        # 将调查假设设为按以下迭代与筛选条件收集的结果。
        hypotheses = [
            # 取值：h。
            h
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for h in self.hypotheses.values()
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            if h["case_id"] == case["case_id"]
        ]
        # 将attack设为以下条件至少一项成立。
        attack = any(
            # 取值：h['kind'] 等于 'attack'。
            h["kind"] == "attack"
            # 继续限定当前结果的迭代或筛选条件：and h["status"] == "supported"。
            and h["status"] == "supported"
            # 继续限定当前结果的迭代或筛选条件：and h["supporting_evidence"]。
            and h["supporting_evidence"]
            # 继续限定当前结果的迭代或筛选条件：for h in hypotheses。
            for h in hypotheses
        )
        # 将benign设为以下条件至少一项成立。
        benign = any(
            # 取值：h['kind'] 等于 'benign'。
            h["kind"] == "benign"
            # 继续限定当前结果的迭代或筛选条件：and h["status"] in ("rejected", "weakened")。
            and h["status"] in ("rejected", "weakened")
            # 继续限定当前结果的迭代或筛选条件：and h["refuting_evidence"]。
            and h["refuting_evidence"]
            # 继续限定当前结果的迭代或筛选条件：for h in hypotheses。
            for h in hypotheses
        )
        # 返回attack 且 benign。
        return attack and benign

    # 检查记忆操作引用的卡片是否合法且可见。
    def _refs(self, op, context_ids):
        # 满足以下条件时处理该分支：不满足（记忆操作.证据引用的去重集合 不大于 self.原始证据卡的去重集合） 或 不满足（记忆操作.异常引用的去重集合 不大于 self.异常卡的去重集合）。
        if not set(op.evidence_refs) <= set(self.evidence) or not set(
            # 取值：记忆操作.异常引用。
            op.anomaly_refs
            # 取值：self.异常卡的去重集合。
        ) <= set(self.anomalies):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unobserved evidence or anomaly")
        # 满足以下条件时处理该分支：不满足（记忆操作.知识引用的去重集合 不大于 self.知识卡的键集合）。
        if not set(op.knowledge_refs) <= self.knowledge.keys():
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unobserved knowledge")
        # 满足以下条件时处理该分支：不满足（记忆操作.证据引用的去重集合 与之取并集 记忆操作.异常引用的去重集合 与之取并集 记忆操作.知识引用的去重集合 不大于 本轮可见记录标识）。
        if (
            # 取值：记忆操作.证据引用的去重集合 与之取并集 记忆操作.异常引用的去重集合 与之取并集 记忆操作.知识引用的去重集合。
            not (set(op.evidence_refs) | set(op.anomaly_refs) | set(op.knowledge_refs))
            # 取值：本轮可见记录标识。
            <= context_ids
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("memory reference absent from current context")

    # 原子应用一组记忆操作，失败时恢复先前状态。
    def transaction(
        # 参数 self：由调用方传入，供下面逻辑使用。
        self,
        # 待原子应用的记忆操作序列。
        operations,
        # 提供当前已释放数据与工具契约的环境。
        env,
        # 本轮策略实际看到的记录标识。
        context_ids,
        # 产生本次操作的决策标识。
        decision_id,
        # 可选的决策序号；未给出时按当前环境计数计算。
        decision_index=None,
    ):
        # 将事务前快照设为self.snapshot 的返回值。
        before = self.snapshot()
        # 在临时事务状态应用操作，任一步失败即回滚。
        try:
            # 依次处理operations中的记忆操作。
            for op in operations:
                # 调用 self._refs；目标为 self。
                self._refs(op, context_ids)
                # 调用 self._apply；目标为 self。
                self._apply(op, env)
                # 把 1 累计到 self.已提交状态版本。
                self.version += 1
                # 追加当前记录；目标为 self.记忆变更历史。
                self.history.append(
                    {
                        # 字段 version：记录 self.已提交状态版本。
                        "version": self.version,
                        # 字段 decision_id：记录 决策标识。
                        "decision_id": decision_id,
                        # 字段 operation：记录 记忆操作的结构化字段。
                        "operation": op.model_dump(),
                        # 字段 state_hash：记录 按字段组织的记录的内容指纹。
                        "state_hash": digest(
                            {
                                # 字段 cases：记录 self.案件集合。
                                "cases": self.cases,
                                # 字段 hypotheses：记录 self.调查假设。
                                "hypotheses": self.hypotheses,
                                # 字段 gaps：记录 self.待解缺口。
                                "gaps": self.gaps,
                                # 字段 alerts：记录 self.告警集合。
                                "alerts": self.alerts,
                            }
                        ),
                    }
                )
            # 满足以下条件时处理该分支：operations。
            if operations:
                # 追加当前记录；目标为 self.临时攻击判断快照。
                self.provisional_snapshots.append(
                    {
                        # 字段 rollout_id：记录 self.运行标识。
                        "rollout_id": self.run_id,
                        # 字段 decision_index：记录 条件成立时取 交互环境.决策记录 减去 1，否则取 决策序号。
                        "decision_index": (
                            # 取值：交互环境.决策记录 减去 1。
                            env.decisions - 1
                            # 继续限定当前结果的迭代或筛选条件：if decision_index is None。
                            if decision_index is None
                            # 取值：决策序号。
                            else decision_index
                        ),
                        # 字段 decision_id：记录 决策标识。
                        "decision_id": decision_id,
                        # 字段 call_id：记录 f'CALL-{env.calls + 1:06}'。
                        "call_id": f"CALL-{env.calls+1:06}",
                        # 字段 event_time：记录 交互环境.replay.当前数据可见上界.event_ns。
                        "event_time": env.replay.visible.event_ns,
                        # 字段 predicted_incidents：记录 按以下迭代与筛选条件收集的结果。
                        "predicted_incidents": [
                            # 取值：c['provisional_malicious_nodes']的有序结果。
                            sorted(c["provisional_malicious_nodes"])
                            # 继续限定当前结果的迭代或筛选条件：for c in self.cases.values()。
                            for c in self.cases.values()
                            # 继续限定当前结果的迭代或筛选条件：if c["status"] not in TERMINAL_CASE_STATUSES。
                            if c["status"] not in TERMINAL_CASE_STATUSES
                            # 继续限定当前结果的迭代或筛选条件：and c["provisional_malicious_nodes"]。
                            and c["provisional_malicious_nodes"]
                        ],
                        # 字段 evidence_refs_by_case：记录 按以下迭代与筛选条件收集的结果。
                        "evidence_refs_by_case": {
                            # 取值：k。
                            k: c["supporting_evidence"]
                            # 逐项遍历下面的集合，保持结果与来源记录对齐。
                            for k, c in self.cases.items()
                        },
                        # 字段 anomaly_refs_by_case：记录 按以下迭代与筛选条件收集的结果。
                        "anomaly_refs_by_case": {
                            # 取值：k。
                            k: c["anomaly_refs"]
                            # 逐项遍历下面的集合，保持结果与来源记录对齐。
                            for k, c in self.cases.items()
                        },
                        # 字段 state_hash：记录 self.案件集合的内容指纹。
                        "state_hash": digest(self.cases),
                    }
                )
        # 捕获此类失败，按下面规则恢复或拒绝继续。
        except Exception:
            # 恢复已保存状态；目标为 self。
            self.restore(before)
            # 将原异常继续交给调用方，保留失败原因。
            raise

    # 分派单个记忆操作并更新案件或告警记录。
    def _apply(self, op, env):
        # 将name设为记忆操作.记忆操作。
        name = op.op
        # 将当前记忆操作参数设为记忆操作.arguments的结构化字段。
        a = op.arguments.model_dump()
        # 将当前已释放事件时间设为交互环境.replay.当前数据可见上界.event_ns。
        now = env.replay.visible.event_ns
        # 将原始证据卡设为记忆操作.证据引用的去重集合。
        evidence = set(op.evidence_refs)
        # 将异常卡设为记忆操作.异常引用的去重集合。
        anomalies = set(op.anomaly_refs)
        # 将知识卡设为记忆操作.知识引用的去重集合。
        knowledge = set(op.knowledge_refs)
        # 按下面的完整表达式计算或检查该状态。
        if knowledge and name not in (
            # 取值：'attach_knowledge'。
            "attach_knowledge",
            # 取值：'create_hypothesis'。
            "create_hypothesis",
            # 取值：'revise_hypothesis'。
            "revise_hypothesis",
            # 取值：'add_benign_alternative'。
            "add_benign_alternative",
            # 取值：'add_causal_gap'。
            "add_causal_gap",
            # 取值：'add_or_resolve_causal_gap'。
            "add_or_resolve_causal_gap",
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            # 交由独立的领域方法执行，并沿用外层事务回滚。
            raise ValueError("knowledge cannot establish raw fact")
        # 满足以下条件时处理该分支：name 等于 'record_detector_choice'。
        if name == "record_detector_choice":
            # 追加当前记录；目标为 self.检测器选择记录。
            self.detector_choices.append(a)
            # 返回空值。
            return
        # 处理候选创建、关联、忽略及延后操作。
        if name in (
            # 取值：'create_candidate'。
            "create_candidate",
            # 取值：'ignore_candidate'。
            "ignore_candidate",
            # 取值：'defer_candidate'。
            "defer_candidate",
            # 取值：'attach_candidate'。
            "attach_candidate",
        ):
            # 将案件标识设为当前记忆操作参数['candidate_id']。
            # 将该领域操作交给专用方法。
            return self._apply_candidate(env, name, a, now, evidence, anomalies)
        # 将案件标识设为当前记忆操作参数['case_id']。
        cid = a["case_id"]
        # 建立新案件并初始化证据、假设与生命周期字段。
        if name == "open_case":
            # 按下面的完整表达式计算或检查该状态。
            # 将该领域操作交给专用方法。
            return self._open_case(env, a, now, evidence, anomalies, cid)
        # 将当前案件设为self._case 的返回值。
        case = self._case(cid)
        # 将当前案件['event_time_start']设为当前案件['event_time_start'] 加上 按以下迭代与筛选条件收集的结果 加上 按以下迭代与筛选条件收集的结果的最小值。
        case["event_time_start"] = min(
            # 取值：当前案件['event_time_start']。
            [case["event_time_start"]]
            + [
                # 取值：self.原始证据卡[r]['event_time_min']。
                self.evidence[r]["event_time_min"]
                # 继续限定当前结果的迭代或筛选条件：for r in evidence。
                for r in evidence
                # 继续限定当前结果的迭代或筛选条件：if self.evidence[r]["event_time_min"] is not None。
                if self.evidence[r]["event_time_min"] is not None
            ]
            # 取值：按以下迭代与筛选条件收集的结果。
            + [self.anomalies[r]["event_time_min"] for r in anomalies]
        )
        # 把 1 累计到 当前案件['version']。
        case["version"] += 1
        # 将当前案件['last_review']设为当前已释放事件时间。
        case["last_review"] = now
        # 满足以下条件时处理该分支：name 等于 'attach_knowledge'。
        if name == "attach_knowledge":
            # 满足以下条件时处理该分支：不满足（知识卡）。
            if not knowledge:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("attach_knowledge requires known knowledge refs")
            # 将当前案件['knowledge_refs']设为当前案件['knowledge_refs']的去重集合 与之取并集 知识卡的有序结果。
            case["knowledge_refs"] = sorted(set(case["knowledge_refs"]) | knowledge)
            # 返回空值。
            return
        # 校验叙事关系的真实端点、方向或显式推断依据。
        if name == "append_story_edge":
            # 满足以下条件时处理该分支：不满足（原始证据卡）。
            # 将该领域操作交给专用方法。
            return self._append_story_edge(env, a, evidence, cid, case)
        # 满足以下条件时处理该分支：name 等于 'resolve_conflict'。
        if name == "resolve_conflict":
            # 满足以下条件时处理该分支：不满足（原始证据卡） 或 当前记忆操作参数['conflict_index'] 不小于 self.属性冲突的数量。
            if not evidence or a["conflict_index"] >= len(self.conflicts):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("invalid conflict resolution")
            # 合并当前状态；目标为 self.属性冲突[当前记忆操作参数['conflict_index']]。
            self.conflicts[a["conflict_index"]].update(
                # 参数 status：使用 'resolved'。
                status="resolved",
                # 参数 resolution_evidence：使用 原始证据卡的有序结果。
                resolution_evidence=sorted(evidence),
                # 参数 resolution：使用 当前记忆操作参数['resolution']。
                resolution=a["resolution"],
            )
            # 返回空值。
            return
        # 满足以下条件时处理该分支：name 等于 'set_focus_case'。
        if name == "set_focus_case":
            # 将self.当前焦点案件设为案件标识。
            self.focus = cid
            # 返回空值。
            return
        # 创建或修订攻击假设及正常解释。
        if name in ("create_hypothesis", "revise_hypothesis", "add_benign_alternative"):
            # 将假设标识设为当前记忆操作参数['hypothesis_id']。
            # 交由独立的领域方法执行，并沿用外层事务回滚。
            return self._apply_hypothesis(
                name, a, evidence, anomalies, knowledge, cid, case
            )
        # 记录信息缺口、待查实体和唤醒条件。
        if name in (
            # 取值：'add_causal_gap'。
            "add_causal_gap",
            # 取值：'resolve_causal_gap'。
            "resolve_causal_gap",
            # 取值：'add_or_resolve_causal_gap'。
            "add_or_resolve_causal_gap",
        ):
            # 满足以下条件时处理该分支：不满足（当前记忆操作参数['frontier_entities']的去重集合 不大于 交互环境.observed_nodes）。
            # 交由独立的领域方法执行，并沿用外层事务回滚。
            return self._apply_gap(env, name, a, evidence, knowledge, cid)
        # 把异常与原始证据评估关联到案件判断。
        if name in ("record_anomaly_assessment", "record_evidence_assessment"):
            # 按下面的完整表达式计算或检查该状态。
            # 交由独立的领域方法执行，并沿用外层事务回滚。
            return self._apply_assessment(name, a, evidence, anomalies, case)
        # 满足以下条件时处理该分支：name 属于 'update_case_assessment'、'add_or_remove_provisional_node'。
        if name in ("update_case_assessment", "add_or_remove_provisional_node"):
            # 将节点集合设为当前记忆操作参数['provisional_malicious_nodes']的去重集合。
            # 交由独立的领域方法执行，并沿用外层事务回滚。
            return self._apply_case_assessment(env, name, a, evidence, anomalies, case)
        # 校验支撑证据后发布、更新或撤回告警并保留历史。
        if name in ("emit_alert", "update_alert", "retract_alert"):
            # 将告警标识设为当前记忆操作参数['alert_id']。
            # 交由独立的领域方法执行，并沿用外层事务回滚。
            return self._apply_alert(env, name, a, now, evidence, cid, case)
        # 合并案件状态、引用与继承关系。
        if name == "merge_cases":
            # 将other设为self._case 的返回值。
            # 交由独立的领域方法执行，并沿用外层事务回滚。
            return self._merge_cases(name, a, evidence, cid, case)
        # 拆分案件实体归属并维护原有事实关联。
        if name == "split_case":
            # 将分离的节点集合设为当前记忆操作参数['node_uuids']的去重集合。
            # 交由独立的领域方法执行，并沿用外层事务回滚。
            return self._split_case(name, a, evidence, cid, case)
        # 满足以下条件时处理该分支：name 属于 'defer_case'、'set_wake_trigger'、'set_review_at'。
        if name in ("defer_case", "set_wake_trigger", "set_review_at"):
            # 按下面的完整表达式计算或检查该状态。
            if not a["wake_triggers"] and (
                # 取值：当前记忆操作参数['review_at'] 是 空值 或 当前记忆操作参数['review_at'] 不大于 当前已释放事件时间。
                a["review_at"] is None
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                or a["review_at"] <= now
            ):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("defer requires future trigger")
            # 合并当前状态；目标为 当前案件。
            case.update(wake_triggers=a["wake_triggers"], review_at=a["review_at"])
            # 满足以下条件时处理该分支：name 等于 'defer_case'。
            if name == "defer_case":
                # 合并当前状态；目标为 当前案件。
                case.update(status="deferred", temperature="warm")
            # 返回空值。
            return
        # 生命周期转换使用独立规则，避免与其他记忆分支混在一起。
        if name == "close_case":
            # 结案只使用已提交或本事务前序操作建立的证据与假设。
            self._close_case(case, a)
            return
        # 满足以下条件时处理该分支：name 属于 'resume_case'、'reopen_case'。
        if name in ("resume_case", "reopen_case"):
            # 将允许的取值或字段设为条件成立时取 'ready_for_review'、'deferred'，否则取 'closed_benign'。
            allowed = (
                # 取值：'ready_for_review'、'deferred'。
                ("ready_for_review", "deferred")
                # 继续限定当前结果的迭代或筛选条件：if name == "resume_case"。
                if name == "resume_case"
                # 取值：'closed_benign'。
                else CLOSED_CASE_STATUSES
            )
            # 满足以下条件时处理该分支：当前案件['status'] 不属于 允许的取值或字段。
            if case["status"] not in allowed:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("invalid case recovery")
            # 合并当前状态；目标为 当前案件。
            case.update(status="investigating", temperature="hot")
            # 返回空值。
            return
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("unsupported memory operation")

    # 候选线索：创建、忽略、延后与挂接案件。
    def _apply_candidate(self, env, name, a, now, evidence, anomalies):
        cid = a["candidate_id"]
        # 满足以下条件时处理该分支：name 等于 'create_candidate'。
        if name == "create_candidate":
            # 满足以下条件时处理该分支：案件标识 属于 self.候选线索 或 不满足（当前记忆操作参数['node_uuids']） 或 不满足（原始证据卡 或 异常卡）。
            if (
                # 取值：案件标识 属于 self.候选线索。
                cid in self.candidates
                # 继续限定当前结果的迭代或筛选条件：or not a["node_uuids"]。
                or not a["node_uuids"]
                # 继续限定当前结果的迭代或筛选条件：or not (evidence or anomalies)。
                or not (evidence or anomalies)
            ):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("candidate requires observed source")
            # 满足以下条件时处理该分支：不满足（当前记忆操作参数['node_uuids']的去重集合 不大于 交互环境.observed_nodes）。
            if not set(a["node_uuids"]) <= env.observed_nodes:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("unobserved candidate node")
            # 将self.候选线索[案件标识]设为按字段组织的记录。
            self.candidates[cid] = {
                # 取值：当前记忆操作参数。
                **a,
                # 字段 evidence_refs：记录 原始证据卡的列表。
                "evidence_refs": list(evidence),
                # 字段 anomaly_refs：记录 异常卡的列表。
                "anomaly_refs": list(anomalies),
                # 字段 status：记录 'candidate'。
                "status": "candidate",
            }
        # 其余情况使用下面的替代路径。
        else:
            # 满足以下条件时处理该分支：案件标识 不属于 self.候选线索。
            if cid not in self.candidates:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("unknown candidate")
            # 满足以下条件时处理该分支：name 等于 'defer_candidate' 且 当前记忆操作参数['review_at'] 是 空值 或 当前记忆操作参数['review_at'] 不大于 当前已释放事件时间。
            if name == "defer_candidate" and (
                # 取值：当前记忆操作参数['review_at'] 是 空值 或 当前记忆操作参数['review_at'] 不大于 当前已释放事件时间。
                a["review_at"] is None
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                or a["review_at"] <= now
            ):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("defer requires future review")
            # 满足以下条件时处理该分支：name 等于 'attach_candidate'。
            if name == "attach_candidate":
                # 追加当前记录；目标为 self._case 的返回值['candidate_ids']。
                self._case(a["case_id"])["candidate_ids"].append(cid)
            # 合并当前状态；目标为 self.候选线索[案件标识]。
            self.candidates[cid].update(a, status=name.removesuffix("_candidate"))
        # 返回空值。
        return

    # 案件创建：从可观察线索建立初始调查状态。
    def _open_case(self, env, a, now, evidence, anomalies, cid):
        if (
            # 取值：案件标识 属于 self.案件集合。
            cid in self.cases
            # 继续限定当前结果的迭代或筛选条件：or not a["seed_entities"]。
            or not a["seed_entities"]
            # 继续限定当前结果的迭代或筛选条件：or not set(a["seed_entities"]) <= env.observed_nodes。
            or not set(a["seed_entities"]) <= env.observed_nodes
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("invalid case seeds")
        # 满足以下条件时处理该分支：不满足（原始证据卡 或 异常卡 或 当前记忆操作参数['candidate_id'] 属于 self.候选线索）。
        if not (evidence or anomalies or a["candidate_id"] in self.candidates):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("case requires source")
        # 将self.案件集合[案件标识]设为按字段组织的记录。
        self.cases[cid] = {
            # 取值：当前记忆操作参数。
            **a,
            # 字段 status：记录 'open'。
            "status": "open",
            # 字段 temperature：记录 'hot'。
            "temperature": "hot",
            # 字段 version：记录 1。
            "version": 1,
            # 字段 frontier：记录 当前记忆操作参数['seed_entities']。
            "frontier": a["seed_entities"],
            # 字段 candidate_ids：记录 条件成立时取 当前记忆操作参数['candidate_id']，否则取 空列表。
            "candidate_ids": [a["candidate_id"]] if a["candidate_id"] else [],
            # 字段 anomaly_refs：记录 异常卡的有序结果。
            "anomaly_refs": sorted(anomalies),
            # 字段 supporting_evidence：记录 空列表。
            "supporting_evidence": [],
            # 字段 refuting_evidence：记录 空列表。
            "refuting_evidence": [],
            # 字段 conflicting_evidence：记录 空列表。
            "conflicting_evidence": [],
            # 字段 provisional_malicious_nodes：记录 空列表。
            "provisional_malicious_nodes": [],
            # 字段 provisional_incident_status：记录 'unresolved'。
            "provisional_incident_status": "unresolved",
            # 字段 wake_triggers：记录 空列表。
            "wake_triggers": [],
            # 字段 review_at：记录 空值。
            "review_at": None,
            # 字段 opened_at：记录 当前已释放事件时间。
            "opened_at": now,
            # 字段 event_time_start：记录 按以下迭代与筛选条件收集的结果 加上 按以下迭代与筛选条件收集的结果 或 当前已释放事件时间的最小值。
            "event_time_start": min(
                [
                    # 取值：self.原始证据卡[r]['event_time_min']。
                    self.evidence[r]["event_time_min"]
                    # 继续限定当前结果的迭代或筛选条件：for r in evidence。
                    for r in evidence
                    # 继续限定当前结果的迭代或筛选条件：if self.evidence[r]["event_time_min"] is not None。
                    if self.evidence[r]["event_time_min"] is not None
                ]
                # 取值：按以下迭代与筛选条件收集的结果。
                + [self.anomalies[r]["event_time_min"] for r in anomalies]
                # 继续限定当前结果的迭代或筛选条件：or [now]。
                or [now]
            ),
            # 字段 last_review：记录 当前已释放事件时间。
            "last_review": now,
            # 字段 wake_reasons：记录 空列表。
            "wake_reasons": [],
            # 字段 storyline：记录 空列表。
            "storyline": [],
            # 字段 knowledge_refs：记录 空列表。
            "knowledge_refs": [],
        }
        # 将self.当前焦点案件设为案件标识。
        self.focus = cid
        # 返回空值。
        return

    # 故事边：区分原始因果边与仍待验证的推断。
    def _append_story_edge(self, env, a, evidence, cid, case):
        if not evidence:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("story edge requires original evidence")
        # 将known设为self.record_ids 的返回值 与之取并集 交互环境.observed_edges。
        known = self.record_ids() | env.observed_edges
        # 把 self.知识卡的去重集合 累计到 known。
        known -= set(self.knowledge)
        # 满足以下条件时处理该分支：当前记忆操作参数['source_ref'] 不属于 known 或 当前记忆操作参数['target_ref'] 不属于 known。
        if a["source_ref"] not in known or a["target_ref"] not in known:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unobserved storyline endpoint")
        # 满足以下条件时处理该分支：当前记忆操作参数['inferred']。
        if a["inferred"]:
            # 将gap设为self.待解缺口中键当前记忆操作参数['unresolved_gap_id']的值或默认值。
            gap = self.gaps.get(a["unresolved_gap_id"])
            # 满足以下条件时处理该分支：gap 是 空值 或 gap['case_id'] 不同于 案件标识 或 gap['status'] 不同于 'open'。
            if gap is None or gap["case_id"] != cid or gap["status"] != "open":
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("inference requires unresolved causal gap")
        # 满足以下条件时处理该分支：当前记忆操作参数['edge_id']。
        elif a["edge_id"]:
            # 满足以下条件时处理该分支：不满足（以下条件至少一项成立）。
            if not any(
                # 取值：当前记忆操作参数['edge_id'] 属于 self.原始证据卡[r]['edge_ids']。
                a["edge_id"] in self.evidence[r]["edge_ids"]
                # 逐项遍历下面的集合，保持结果与来源记录对齐。
                for r in evidence
            ):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("story edge not grounded")
            # 将edge设为env.adapter.edge 的返回值。
            edge = env.adapter.edge(a["edge_id"], env.replay.visible)
            # 满足以下条件时处理该分支：edge 是 空值 或 edge.src_uuid、edge.dst_uuid 不同于 当前记忆操作参数['source_ref']、当前记忆操作参数['target_ref']。
            if edge is None or (edge.src_uuid, edge.dst_uuid) != (
                # 取值：当前记忆操作参数['source_ref']。
                a["source_ref"],
                # 取值：当前记忆操作参数['target_ref']。
                a["target_ref"],
            ):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("story direction differs from raw edge")
            # 将损失目标与屏蔽标记设为按字段组织的记录。
            labels = {
                # 字段 executed：记录 'execute'、'exec'、'start'。
                "executed": {"execute", "exec", "start"},
                # 字段 read：记录 'read'、'recvfrom'、'recvmsg'。
                "read": {"read", "recvfrom", "recvmsg"},
                # 字段 wrote：记录 'write'、'sendto'、'sendmsg'、'modify'。
                "wrote": {"write", "sendto", "sendmsg", "modify"},
                # 字段 connected：记录 'connect'、'message'。
                "connected": {"connect", "message"},
            }
            # 将raw_relation设为edge.relation.lower().removeprefix 的返回值。
            raw_relation = edge.relation.lower().removeprefix("event_")
            # 满足以下条件时处理该分支：当前记忆操作参数['relation'] 属于 损失目标与屏蔽标记 且 raw_relation 不属于 损失目标与屏蔽标记[当前记忆操作参数['relation']]。
            if (
                # 取值：当前记忆操作参数['relation'] 属于 损失目标与屏蔽标记。
                a["relation"] in labels
                # 继续限定当前结果的迭代或筛选条件：and raw_relation not in labels[a["relation"]]。
                and raw_relation not in labels[a["relation"]]
            ):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("story relation contradicts raw edge")
        # 满足以下条件时处理该分支：当前记忆操作参数['relation'] 不同于 'supports'。
        elif a["relation"] != "supports":
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("observed story relation requires raw edge")
        # 满足以下条件时处理该分支：以下条件至少一项成立。
        if any(x["story_edge_id"] == a["story_edge_id"] for x in case["storyline"]):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("duplicate story edge")
        # 追加当前记录；目标为 当前案件['storyline']。
        case["storyline"].append({**a, "evidence_refs": sorted(evidence)})
        # 返回空值。
        return

    # ── 假设创建与修订 ──
    def _apply_hypothesis(self, name, a, evidence, anomalies, knowledge, cid, case):
        hid = a["hypothesis_id"]
        # 将上一状态设为self.调查假设中键假设标识的值或默认值。
        prior = self.hypotheses.get(hid)
        # 满足以下条件时处理该分支：name 等于 'revise_hypothesis' 且 上一状态 是 空值 或 上一状态['case_id'] 不同于 案件标识。
        if name == "revise_hypothesis" and (
            # 取值：上一状态 是 空值 或 上一状态['case_id'] 不同于 案件标识。
            prior is None
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            or prior["case_id"] != cid
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unknown hypothesis")
        # 满足以下条件时处理该分支：name 不同于 'revise_hypothesis' 且 上一状态。
        if name != "revise_hypothesis" and prior:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("duplicate hypothesis")
        # 满足以下条件时处理该分支：name 等于 'add_benign_alternative' 且 当前记忆操作参数['kind'] 不同于 'benign'。
        if name == "add_benign_alternative" and a["kind"] != "benign":
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("normal alternative must be benign")
        # 满足以下条件时处理该分支：当前记忆操作参数['status'] 属于 'supported'、'rejected'、'weakened' 且 不满足（原始证据卡）。
        if a["status"] in ("supported", "rejected", "weakened") and not evidence:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("hypothesis verdict requires raw evidence")
        # 将self.调查假设[假设标识]设为按字段组织的记录。
        # 提交确定性结论前核验统计证据的可用性。
        if a["status"] in ("supported", "rejected", "weakened"):
            self._require_conclusive_evidence(evidence)
        self.hypotheses[hid] = {
            # 取值：当前记忆操作参数。
            **a,
            # 字段 version：记录 条件成立时取 上一状态['version'] 加上 1，否则取 1。
            # 假设是模型解释，和不可变的原始观察分开保存。
            "source": "model",
            "version": (prior["version"] + 1 if prior else 1),
            # 字段 supporting_evidence：记录 条件成立时取 原始证据卡的有序结果，否则取 空列表。
            "supporting_evidence": (
                # 取值：条件成立时取 原始证据卡的有序结果，否则取 空列表。
                sorted(evidence)
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                if a["status"] == "supported"
                # 条件不成立时不关联此类记录。
                else []
            ),
            # 字段 refuting_evidence：记录 条件成立时取 原始证据卡的有序结果，否则取 空列表。
            "refuting_evidence": (
                # 取值：条件成立时取 原始证据卡的有序结果，否则取 空列表。
                sorted(evidence)
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                if a["status"] in ("rejected", "weakened")
                # 条件不成立时不关联此类记录。
                else []
            ),
            # 字段 anomaly_refs：记录 异常卡的有序结果。
            "anomaly_refs": sorted(anomalies),
            # 字段 knowledge_refs：记录 知识卡的有序结果。
            "knowledge_refs": sorted(knowledge),
            # 字段 supersedes：记录 上一状态。
            "supersedes": prior,
        }
        # 将当前案件['status']设为'investigating'。
        case["status"] = "investigating"
        # 返回空值。
        return

    # ── 信息缺口与后续唤醒条件 ──
    def _apply_gap(self, env, name, a, evidence, knowledge, cid):
        if not set(a["frontier_entities"]) <= env.observed_nodes:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unobserved frontier")
        # 满足以下条件时处理该分支：name 等于 'resolve_causal_gap'。
        if name == "resolve_causal_gap":
            # 按下面的完整表达式计算或检查该状态。
            if (
                # 取值：当前记忆操作参数['gap_id'] 不属于 self.待解缺口。
                a["gap_id"] not in self.gaps
                # 继续限定当前结果的迭代或筛选条件：or self.gaps[a["gap_id"]]["case_id"] != cid。
                or self.gaps[a["gap_id"]]["case_id"] != cid
                # 继续限定当前结果的迭代或筛选条件：or not evidence。
                or not evidence
            ):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("gap resolution requires evidence")
            # 将当前记忆操作参数设为按字段组织的记录。
            a = {**self.gaps[a["gap_id"]], **a, "status": "resolved"}
        # 满足以下条件时处理该分支：不满足（当前记忆操作参数['question']）。
        elif not a["question"]:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("gap requires question")
        # 满足以下条件时处理该分支：当前记忆操作参数['gap_id'] 属于 self.待解缺口 且 self.待解缺口[当前记忆操作参数['gap_id']]['case_id'] 不同于 案件标识。
        if a["gap_id"] in self.gaps and self.gaps[a["gap_id"]]["case_id"] != cid:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("cross-case gap mutation")
        # 满足以下条件时处理该分支：当前记忆操作参数['status'] 等于 'resolved' 且 不满足（原始证据卡）。
        if a["status"] == "resolved" and not evidence:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("gap resolution requires raw evidence")
        # 将self.待解缺口[当前记忆操作参数['gap_id']]设为按字段组织的记录。
        self.gaps[a["gap_id"]] = {
            # 取值：当前记忆操作参数。
            **a,
            # 字段 evidence_refs：记录 原始证据卡的有序结果。
            "evidence_refs": sorted(evidence),
            # 字段 knowledge_refs：记录 知识卡的有序结果。
            "knowledge_refs": sorted(knowledge),
        }
        # 返回空值。
        return

    # ── 证据解释与异常线索评价 ──
    def _apply_assessment(self, name, a, evidence, anomalies, case):
        if name == "record_anomaly_assessment" and (
            # 取值：不满足（异常卡）。
            not anomalies
            # 继续限定当前结果的迭代或筛选条件：or a["relation"]。
            or a["relation"]
            # 取值：'relevant'、'irrelevant'、'needs_corroboration'。
            not in ("relevant", "irrelevant", "needs_corroboration")
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("anomaly cannot establish fact")
        # 满足以下条件时处理该分支：name 等于 'record_evidence_assessment' 且 不满足（原始证据卡）。
        if name == "record_evidence_assessment" and not evidence:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("assessment requires raw evidence")
        # 追加当前记录；目标为 self.证据判断。

        # 支持、反驳和冲突判断只接收可用于结论的证据。
        if a["relation"] in ("supporting", "refuting", "conflicting"):
            self._require_conclusive_evidence(evidence)
        self.assessments.append(
            {
                # 取值：当前记忆操作参数。
                **a,
                # 字段 evidence_refs：记录 原始证据卡的有序结果。
                "source": "model",
                "evidence_refs": sorted(evidence),
                # 字段 anomaly_refs：记录 异常卡的有序结果。
                "anomaly_refs": sorted(anomalies),
                # 字段 version：记录 self.已提交状态版本 加上 1。
                "version": self.version + 1,
            }
        )
        # 将field设为当前记忆操作参数['relation'] 加上 '_evidence'。
        field = a["relation"] + "_evidence"
        # 满足以下条件时处理该分支：field 属于 当前案件。
        if field in case:
            # 将当前案件[field]设为当前案件[field]的去重集合 与之取并集 原始证据卡的有序结果。
            case[field] = sorted(set(case[field]) | evidence)
        # 返回空值。
        return

    # ── 案件临时判断 ──
    def _apply_case_assessment(self, env, name, a, evidence, anomalies, case):
        nodes = set(a["provisional_malicious_nodes"])
        # 满足以下条件时处理该分支：不满足（节点集合 不大于 交互环境.observed_nodes）。
        if not nodes <= env.observed_nodes:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unobserved provisional node")
        # 将原始证据支撑节点设为按以下迭代与筛选条件收集的结果。
        support = {n for ref in evidence for n in self.evidence[ref]["node_uuids"]}
        # 按下面的完整表达式计算或检查该状态。
        if a["provisional_incident_status"] == "ready_to_alert" and (
            # 取值：不满足（原始证据卡）。
            not evidence
            # 继续限定当前结果的迭代或筛选条件：or not nodes。
            or not nodes
            # 继续限定当前结果的迭代或筛选条件：or not nodes <= support。
            or not nodes <= support
            # 继续限定当前结果的迭代或筛选条件：or not self._benign_reviewed(case)。
            or not self._benign_reviewed(case)
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("every ready node requires raw evidence")
        # 合并当前状态；目标为 当前案件。
        case.update(a)
        # 将当前案件['supporting_evidence']设为原始证据卡的有序结果。
        case["supporting_evidence"] = sorted(evidence)
        # 将当前案件['anomaly_refs']设为异常卡的有序结果。
        case["anomaly_refs"] = sorted(anomalies)
        # 返回空值。
        return

    # ── 告警发布与更新 ──
    def _apply_alert(self, env, name, a, now, evidence, cid, case):
        aid = a["alert_id"]
        # 将上一状态设为self.告警集合中键告警标识的值或默认值。
        prior = self.alerts.get(aid)
        # 按下面的完整表达式计算或检查该状态。
        if (name == "emit_alert" and prior) or (
            # 取值：name 不同于 'emit_alert'。
            name != "emit_alert"
            # 继续限定当前结果的迭代或筛选条件：and (。
            and (
                # 取值：不满足（上一状态） 或 上一状态['case_id'] 不同于 案件标识 或 上一状态['status'] 不同于 'active'。
                not prior
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                or prior["case_id"] != cid
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                or prior["status"] != "active"
            )
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("invalid alert transition")
        # 满足以下条件时处理该分支：不满足（原始证据卡） 或 name 不同于 'retract_alert' 且 不满足（self._alert_ready 的返回值）。
        if not evidence or (
            # 取值：name 不同于 'retract_alert' 且 不满足（self._alert_ready 的返回值）。
            name != "retract_alert"
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            and not self._alert_ready(case)
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError(
                # 取值：'alert requires supported attack and checked competing benign explanation'。
                "alert requires supported attack and checked competing benign explanation"
            )
        # 将节点集合设为当前记忆操作参数['predicted_malicious_nodes']的去重集合。
        nodes = set(a["predicted_malicious_nodes"])
        # 将证据覆盖节点设为按以下迭代与筛选条件收集的结果。
        supported = {
            # 取值：n。
            n
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for ref in evidence
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for n in self.evidence[ref]["node_uuids"]
        }
        # 满足以下条件时处理该分支：name 不同于 'retract_alert' 且 不满足（节点集合） 或 不满足（节点集合 不大于 交互环境.observed_nodes） 或 不满足（节点集合 不大于 证据覆盖节点）。
        if name != "retract_alert" and (
            # 取值：不满足（节点集合） 或 不满足（节点集合 不大于 交互环境.observed_nodes） 或 不满足（节点集合 不大于 证据覆盖节点）。
            not nodes
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            or not nodes <= env.observed_nodes
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            or not nodes <= supported
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("alert node lacks observed evidence")
        # 将原始事件边标识设为当前记忆操作参数['evidence_edge_ids']的去重集合。
        edge_ids = set(a["evidence_edge_ids"])
        # 满足以下条件时处理该分支：不满足（原始事件边标识 不大于 按以下迭代与筛选条件收集的结果）。
        if not edge_ids <= {
            # 取值：e。
            e
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for ref in evidence
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for e in self.evidence[ref]["edge_ids"]
        }:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("alert edge not in evidence")
        # 将原始事件边设为按以下迭代与筛选条件收集的结果。
        edges = [
            # 取值：env.adapter.edge 的返回值。
            env.adapter.edge(e, env.replay.visible)
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for e in a["evidence_edge_ids"]
        ]
        # 满足以下条件时处理该分支：以下条件至少一项成立。
        if any(e is None for e in edges):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("invalid or future alert edge")
        # 满足以下条件时处理该分支：不满足（当前记忆操作参数['anchor_nodes']的去重集合 不大于 节点集合）。
        if not set(a["anchor_nodes"]) <= nodes:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("anchor outside alert")
        # 将alert设为IncidentAlert 的返回值的结构化字段。
        alert = IncidentAlert(
            # 参数 alert_id：使用 告警标识。
            alert_id=aid,
            # 参数 case_id：使用 案件标识。
            case_id=cid,
            # 参数 status：使用 条件成立时取 'retracted'，否则取 'active'。
            status="retracted" if name == "retract_alert" else "active",
            # 参数 dataset：使用 self.数据分区。
            dataset=self.partition,
            # 参数 emitted_at：使用 条件成立时取 上一状态['emitted_at']，否则取 当前已释放事件时间。
            emitted_at=prior["emitted_at"] if prior else now,
            # 参数 updated_at：使用 当前已释放事件时间。
            updated_at=now,
            # 参数 predicted_malicious_nodes：使用 当前记忆操作参数['predicted_malicious_nodes']。
            predicted_malicious_nodes=a["predicted_malicious_nodes"],
            # 参数 evidence_edges：使用 原始事件边。
            evidence_edges=edges,
            # 参数 anchor_nodes：使用 当前记忆操作参数['anchor_nodes']。
            anchor_nodes=a["anchor_nodes"],
            # 参数 evidence_refs：证据引用。
            evidence_refs=sorted(evidence),
            # 参数 affected_host：使用 交互环境.调查任务.host。
            affected_host=env.task.host,
            # 参数 summary：使用 当前记忆操作参数['summary']。
            summary=a["summary"],
            # 参数 techniques：使用 当前记忆操作参数['techniques']。
            techniques=a["techniques"],
            # 参数 version：已提交状态版本。
            version=prior["version"] + 1 if prior else 1,
            # 按下面的完整表达式计算或检查该状态。
        ).model_dump()
        # 将self.告警集合[告警标识]设为alert。
        self.alerts[aid] = alert
        # 追加当前记录；目标为 self.告警生命周期历史。
        self.alert_history.append(alert)
        # 将当前案件['status']设为条件成立时取 'alerted'，否则取 'investigating'。
        case["status"] = (
            # 取值：条件成立时取 'alerted'，否则取 'investigating'。
            "alerted"
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            if alert["status"] == "active"
            # 告警撤回后案件回到调查状态。
            else "investigating"
        )
        # 将当前案件['provisional_malicious_nodes']设为条件成立时取 当前记忆操作参数['predicted_malicious_nodes']，否则取 空列表。
        case["provisional_malicious_nodes"] = (
            # 取值：条件成立时取 当前记忆操作参数['predicted_malicious_nodes']，否则取 空列表。
            a["predicted_malicious_nodes"]
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            if alert["status"] == "active"
            # 条件不成立时不关联此类记录。
            else []
        )
        # 返回空值。
        return

    # ── 关联案件合并 ──
    def _merge_cases(self, name, a, evidence, cid, case):
        other = self._case(a["other_case_id"])
        # 将shared设为当前案件['frontier']的去重集合 与之取交集 other['frontier']的去重集合。
        shared = set(case["frontier"]) & set(other["frontier"])
        # 将bridge设为以下条件至少一项成立。
        bridge = any(
            # 取值：self.原始证据卡[r]['node_uuids']的去重集合 与之取交集 当前案件['frontier']的去重集合。
            set(self.evidence[r]["node_uuids"]) & set(case["frontier"])
            # 继续限定当前结果的迭代或筛选条件：and set(self.evidence[r]["node_uuids"]) & set(other["frontier"])。
            and set(self.evidence[r]["node_uuids"]) & set(other["frontier"])
            # 继续限定当前结果的迭代或筛选条件：for r in evidence。
            for r in evidence
        )
        # 满足以下条件时处理该分支：不满足（shared） 且 不满足（bridge）。
        if not shared and not bridge:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("merge requires observed relation")
        # 依次处理'frontier'、'supporting_evidence'、'anomaly_refs'、'knowledge_refs'、'provisional_malicious_nodes'中的field。
        for field in (
            # 取值：'frontier'。
            "frontier",
            # 取值：'supporting_evidence'。
            "supporting_evidence",
            # 取值：'anomaly_refs'。
            "anomaly_refs",
            # 取值：'knowledge_refs'。
            "knowledge_refs",
            # 取值：'provisional_malicious_nodes'。
            "provisional_malicious_nodes",
        ):
            # 将当前案件[field]设为当前案件[field]的去重集合 与之取并集 other[field]的去重集合的有序结果。
            case[field] = sorted(set(case[field]) | set(other[field]))
        # 将当前案件['event_time_start']设为当前案件['event_time_start']的最小值。
        case["event_time_start"] = min(
            # 取值：当前案件['event_time_start']。
            case["event_time_start"],
            # 将另一案件的最早证据时间纳入合并边界。
            other["event_time_start"],
        )
        # 将other['status']设为'merged'。
        other["status"] = "merged"
        # 将other['merged_into']设为案件标识。
        other["merged_into"] = cid
        # 把 1 累计到 other['version']。
        other["version"] += 1
        # 追加当前记录；目标为 case.setdefault 的返回值。
        case.setdefault("related_case_ids", []).append(other["case_id"])
        # 依次处理self.调查假设的值集合的列表 加上 self.待解缺口的值集合的列表中的record。
        for record in list(self.hypotheses.values()) + list(self.gaps.values()):
            # 满足以下条件时处理该分支：record['case_id'] 等于 other['case_id']。
            if record["case_id"] == other["case_id"]:
                # 将record['previous_case_id']设为other['case_id']。
                record["previous_case_id"] = other["case_id"]
                # 将record['case_id']设为案件标识。
                record["case_id"] = cid
        # 把 other['storyline']的独立副本 累计到 当前案件['storyline']。
        case["storyline"] += copy.deepcopy(other["storyline"])
        # 返回空值。
        return

    # ── 案件拆分与记录归属 ──
    def _split_case(self, name, a, evidence, cid, case):
        subset = set(a["node_uuids"])
        # 将保留的节点集合设为当前案件['frontier']的去重集合 减去 分离的节点集合。
        rest = set(case["frontier"]) - subset
        # 按下面的完整表达式计算或检查该状态。
        if (
            # 取值：不满足（分离的节点集合）。
            not subset
            # 继续限定当前结果的迭代或筛选条件：or not rest。
            or not rest
            # 继续限定当前结果的迭代或筛选条件：or not subset <= set(case["frontier"])。
            or not subset <= set(case["frontier"])
            # 继续限定当前结果的迭代或筛选条件：or a["new_case_id"] in self.cases。
            or a["new_case_id"] in self.cases
            # 继续限定当前结果的迭代或筛选条件：or not evidence。
            or not evidence
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("invalid split")
        # 依次处理原始证据卡中的ref。
        for ref in evidence:
            # 依次处理self.原始证据卡[ref]['observation']中键'edges'的值或默认值中的edge。
            for edge in self.evidence[ref]["observation"].get("edges", []):
                # 按下面的完整表达式计算或检查该状态。
                if {edge["src_uuid"], edge["dst_uuid"]} & subset and {
                    # 取值：edge['src_uuid']。
                    edge["src_uuid"],
                    # 取值：edge['dst_uuid']。
                    edge["dst_uuid"],
                    # 取值：保留的节点集合。
                } & rest:
                    # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                    raise ValueError("split evidence connects components")
        # 将拆分出的新案件设为当前案件的独立副本。
        new = copy.deepcopy(case)
        # 合并当前状态；目标为 拆分出的新案件。
        new.update(case_id=a["new_case_id"], frontier=sorted(subset), version=1)
        # 将拆分出的新案件['provisional_malicious_nodes']设为当前案件['provisional_malicious_nodes']的去重集合 与之取交集 分离的节点集合的有序结果。
        new["provisional_malicious_nodes"] = sorted(
            # 取值：当前案件['provisional_malicious_nodes']的去重集合 与之取交集 分离的节点集合。
            set(case["provisional_malicious_nodes"])
            # 仅保留属于拆分节点集合的成员。
            & subset
        )
        # 将当前案件['frontier']设为保留的节点集合的有序结果。
        case["frontier"] = sorted(rest)
        # 将当前案件['provisional_malicious_nodes']设为当前案件['provisional_malicious_nodes']的去重集合 减去 分离的节点集合的有序结果。
        case["provisional_malicious_nodes"] = sorted(
            # 取值：当前案件['provisional_malicious_nodes']的去重集合 减去 分离的节点集合。
            set(case["provisional_malicious_nodes"])
            # 从原案件移除已经划给新案件的节点。
            - subset
        )
        # 将拆分出的新案件['related_case_ids']设为案件标识。
        new["related_case_ids"] = [cid]
        # 追加当前记录；目标为 case.setdefault 的返回值。
        case.setdefault("related_case_ids", []).append(a["new_case_id"])
        # 将拆分出的新案件['storyline']设为按以下迭代与筛选条件收集的结果。
        new["storyline"] = [
            # 取值：s。
            s
            # 继续限定当前结果的迭代或筛选条件：for s in new["storyline"]。
            for s in new["storyline"]
            # 继续限定当前结果的迭代或筛选条件：if s["source_ref"] in subset or s["target_ref"] in subset。
            if s["source_ref"] in subset or s["target_ref"] in subset
        ]
        # 将当前案件['storyline']设为按以下迭代与筛选条件收集的结果。
        case["storyline"] = [
            # 取值：s。
            s
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for s in case["storyline"]
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            if s not in new["storyline"]
        ]
        # 依次处理self.待解缺口的值集合中的gap。
        for gap in self.gaps.values():
            # 满足以下条件时处理该分支：gap['case_id'] 等于 案件标识 且 gap['frontier_entities']的去重集合 不大于 分离的节点集合。
            if gap["case_id"] == cid and set(gap["frontier_entities"]) <= subset:
                # 将gap['previous_case_id']设为案件标识。
                gap["previous_case_id"] = cid
                # 将gap['case_id']设为当前记忆操作参数['new_case_id']。
                gap["case_id"] = a["new_case_id"]
        # 将self.案件集合[当前记忆操作参数['new_case_id']]设为拆分出的新案件。
        self.cases[a["new_case_id"]] = new
        # 返回空值。
        return

    # 根据新事件与复查时间唤醒等待中的案件。
    def wake(self, env):
        # 满足以下条件时处理该分支：hasattr 的返回值。
        if hasattr(env, "match_wake"):
            # 将唤醒匹配结果设为env.match_wake 的返回值。
            matches = env.match_wake(
                # 取值：self.案件集合的值集合的列表。
                list(self.cases.values()),
                # 传入所有缺口，匹配其等待与唤醒条件。
                list(self.gaps.values()),
            )
            # 依次处理唤醒匹配结果的键值对中的案件标识、reasons。
            for cid, reasons in matches.items():
                # 合并当前状态；目标为 self.案件集合[案件标识]。
                self.cases[cid].update(
                    # 参数 status：使用 'ready_for_review'。
                    status="ready_for_review",
                    # 保存本次唤醒原因。
                    wake_reasons=reasons,
                    # 把案件恢复到可供复查的驻留级别。
                    temperature="warm",
                )
                # 把 1 累计到 self.已提交状态版本。
                self.version += 1
            # 返回唤醒匹配结果。
            return matches
        # 将当前已释放事件时间设为交互环境.replay.当前数据可见上界.event_ns。
        now = env.replay.visible.event_ns
        # 将batch设为交互环境.replay.batch。
        batch = env.replay.batch
        # 将唤醒匹配结果设为按字段组织的记录。
        matches = {}
        # 逐案件匹配新活动和复查期限以唤醒等待调查。
        for case in self.cases.values():
            # 将reasons设为空列表。
            reasons = []
            # 满足以下条件时处理该分支：当前案件['review_at'] 不是 空值 且 当前已释放事件时间 不小于 当前案件['review_at']。
            if case["review_at"] is not None and now >= case["review_at"]:
                # 追加当前记录；目标为 reasons。
                reasons.append("review_deadline")
            # 将triggers设为当前案件['wake_triggers'] 加上 按以下迭代与筛选条件收集的结果。
            triggers = case["wake_triggers"] + [
                # 取值：t。
                t
                # 继续限定当前结果的迭代或筛选条件：for g in self.gaps.values()。
                for g in self.gaps.values()
                # 继续限定当前结果的迭代或筛选条件：if g["case_id"] == case["case_id"] and g["status"] == "open"。
                if g["case_id"] == case["case_id"] and g["status"] == "open"
                # 继续限定当前结果的迭代或筛选条件：for t in g["wake_triggers"]。
                for t in g["wake_triggers"]
            ]
            # 依次处理triggers中的trigger。
            for trigger in triggers:
                # 按下面的完整表达式计算或检查该状态。
                if (
                    # 取值：trigger['type'] 等于 'time_deadline'。
                    trigger["type"] == "time_deadline"
                    # 继续限定当前结果的迭代或筛选条件：and trigger.get("review_at") is not None。
                    and trigger.get("review_at") is not None
                    # 继续限定当前结果的迭代或筛选条件：and now >= trigger["review_at"]。
                    and now >= trigger["review_at"]
                ):
                    # 追加当前记录；目标为 reasons。
                    reasons.append("time_deadline")
                # 依次处理batch中的edge。
                for edge in batch:
                    # 满足以下条件时处理该分支：trigger['type'] 等于 'entity_activity' 且 trigger['node_uuid'] 属于 edge.src_uuid、edge.dst_uuid。
                    if trigger["type"] == "entity_activity" and trigger[
                        # 取值：'node_uuid'。
                        "node_uuid"
                        # 取值：edge.src_uuid、edge.dst_uuid。
                    ] in (edge.src_uuid, edge.dst_uuid):
                        # 追加当前记录；目标为 reasons。
                        reasons.append("entity_activity")
                    # 按下面的完整表达式计算或检查该状态。
                    if (
                        # 取值：trigger['type'] 等于 'relation'。
                        trigger["type"] == "relation"
                        # 继续限定当前结果的迭代或筛选条件：and edge.relation == trigger["relation"]。
                        and edge.relation == trigger["relation"]
                        # 继续限定当前结果的迭代或筛选条件：and (。
                        and (
                            # 取值：不满足（trigger中键'node_uuid'的值或默认值）。
                            not trigger.get("node_uuid")
                            # 继续限定当前结果的迭代或筛选条件：or trigger["node_uuid"] in (edge.src_uuid, edge.dst_uuid)。
                            or trigger["node_uuid"] in (edge.src_uuid, edge.dst_uuid)
                        )
                    ):
                        # 追加当前记录；目标为 reasons。
                        reasons.append("relation")
                    # 满足以下条件时处理该分支：trigger['type'] 等于 'attribute_match'。
                    if trigger["type"] == "attribute_match":
                        # 依次处理edge.src_uuid、edge.dst_uuid中的n。
                        for n in (edge.src_uuid, edge.dst_uuid):
                            # 将value设为env.adapter.node 的返回值.attributes中键trigger['field']的值或默认值。
                            value = env.adapter.node(
                                # 取值：n。
                                n,
                                # 查询严格使用当前数据可见边界。
                                env.replay.visible,
                                # 取值：trigger['field']。
                            ).attributes.get(trigger["field"])
                            # 满足以下条件时处理该分支：value的内容指纹 等于 trigger['value_hash']。
                            if digest(value) == trigger["value_hash"]:
                                # 追加当前记录；目标为 reasons。
                                reasons.append("attribute_match")
            # 满足以下条件时处理该分支：当前案件['status'] 等于 'alerted' 且 以下条件至少一项成立。
            if case["status"] == "alerted" and any(
                # 取值：e.src_uuid、e.dst_uuid的去重集合 与之取交集 当前案件['frontier']的去重集合。
                set((e.src_uuid, e.dst_uuid)) & set(case["frontier"])
                # 逐项遍历下面的集合，保持结果与来源记录对齐。
                for e in batch
            ):
                # 追加当前记录；目标为 reasons。
                reasons.append("alert_activity")
            # 满足以下条件时处理该分支：reasons。
            if reasons:
                # 合并当前状态；目标为 当前案件。
                case.update(
                    # 参数 status：使用 'ready_for_review'。
                    status="ready_for_review",
                    # 参数 wake_reasons：唤醒原因。
                    wake_reasons=sorted(set(reasons)),
                    # 参数 temperature：使用 'warm'。
                    temperature="warm",
                )
                # 把 1 累计到 self.已提交状态版本。
                self.version += 1
                # 将唤醒匹配结果[当前案件['case_id']]设为当前案件['wake_reasons']。
                matches[case["case_id"]] = case["wake_reasons"]
        # 返回唤醒匹配结果。
        return matches

    # 返回当前尚未撤回的有效告警。
    def active_alerts(self):
        # 返回按以下迭代与筛选条件收集的结果。
        return [
            # 取值：当前记忆操作参数的独立副本。
            copy.deepcopy(a)
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for a in self.alerts.values()
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            if a["status"] == "active"
        ]

    # 更新记忆驻留状态并保留事实与案件历史。
    def maintain_lifecycle(
        # 参数 self：由调用方传入，供下面逻辑使用。
        self,
        # 当前已释放的事件时间。
        now,
        # 缺省降温时长为一小时；调用方可覆盖。
        cold_after_ns=3_600_000_000_000,
        # 缺省归档时长为一天；调用方可覆盖。
        archive_after_ns=86_400_000_000_000,
    ):
        """驻留时长只调整记忆温度，保留事实和案件历史。"""
        # 更新上下文驻留级别，保留案件事实与历史记录。
        for case in self.cases.values():
            # 将距上次审查的时间设为当前已释放事件时间 减去 当前案件['last_review']。
            age = now - case["last_review"]
            # 将原驻留温度设为当前案件['temperature']。
            old = case["temperature"]
            # 满足以下条件时处理该分支：当前案件['status'] 属于 'ready_for_review'、'alerted'。
            if case["status"] in ("ready_for_review", "alerted"):
                # 跳过当前项，继续处理下一项。
                continue
            # 满足以下条件时处理该分支：当前案件['status'] 属于 'closed_benign'、'merged'。
            if case["status"] in TERMINAL_CASE_STATUSES:
                # 将当前案件['temperature']设为条件成立时取 'archived'，否则取 'cold'。
                case["temperature"] = "archived" if age >= archive_after_ns else "cold"
            # 满足以下条件时处理该分支：当前案件['status'] 等于 'deferred'。
            elif case["status"] == "deferred":
                # 将当前案件['temperature']设为条件成立时取 'cold'，否则取 'warm'。
                case["temperature"] = "cold" if age >= cold_after_ns else "warm"
            # 满足以下条件时处理该分支：当前案件['case_id'] 不同于 self.当前焦点案件 且 距上次审查的时间 不小于 cold_after_ns。
            elif case["case_id"] != self.focus and age >= cold_after_ns:
                # 将当前案件['temperature']设为'warm'。
                case["temperature"] = "warm"
            # 满足以下条件时处理该分支：原驻留温度 不同于 当前案件['temperature']。
            if old != case["temperature"]:
                # 把 1 累计到 self.已提交状态版本。
                self.version += 1
                # 追加当前记录；目标为 self.记忆变更历史。
                self.history.append(
                    {
                        # 字段 version：记录 self.已提交状态版本。
                        "version": self.version,
                        # 字段 operation：记录 按字段组织的记录。
                        "operation": {
                            # 字段 op：记录 'deterministic_residency'。
                            "op": "deterministic_residency",
                            # 字段 case_id：记录 当前案件['case_id']。
                            "case_id": case["case_id"],
                            # 字段 from：记录 原驻留温度。
                            "from": old,
                            # 字段 to：记录 当前案件['temperature']。
                            "to": case["temperature"],
                        },
                        # 字段 event_time：记录 当前已释放事件时间。
                        "event_time": now,
                    }
                )
