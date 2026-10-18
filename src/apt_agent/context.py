"""模型输入：案件调度、卡片选择与查询摘要、消息呈现、预算裁剪和模型容量解析。"""

# 延迟解析类型标注，避免类型声明造成运行时循环依赖。
from __future__ import annotations

# 创建独立记忆副本，避免试算修改真实状态。
import copy

# 读写结构化配置和轨迹记录。
import json

# 读取环境变量及执行文件系统原子操作。
import os

# 发送模型 API 请求。
import urllib.request

# 引入记忆操作合同、决策格式与卡片展示函数。
from env.schemas import OP_ARGS, DecisionEnvelope, card_view, TERMINAL_CASE_STATUSES

# 引入 resource_root，供本模块下面的接口使用。
from config import resource_root

# 引入 canonical, digest，供本模块下面的接口使用。
from storage import canonical, digest

# 上下文构建和案件调度共同决定本轮策略输入，集中在一个模块；案件状态仍由 memory 管理。
# 调度活跃案件并在上下文预算内组织策略输入。


# 加载版本控制的共享提示词。
def load_policy_prompt():
    """从版本控制的文本模板读取提示词，安装后也不依赖当前目录。"""
    # 返回(resource_root() / 'prompts/agent.txt').read_text().rstrip 的返回值。
    return (resource_root() / "prompts/agent.txt").read_text().rstrip("\n")


# 按照案件状态与调查优先级选择当前关注案件。
class Scheduler:
    # 从案件记忆中选择本轮需要处理的案件。
    def select(self, memory, now):
        # 将案件集合设为按以下迭代与筛选条件收集的结果。
        cases = [
            # 取值：c。
            c
            # 继续限定当前结果的迭代或筛选条件：for c in memory.cases.values()。
            for c in memory.cases.values()
            # 继续限定当前结果的迭代或筛选条件：if c["status"] not in TERMINAL_CASE_STATUSES。
            if c["status"] not in TERMINAL_CASE_STATUSES
        ]

        # 计算案件排序依据以稳定选择调查焦点。
        def rank(c):
            # 将gap设为按以下迭代与筛选条件收集的结果的总和。
            gap = sum(
                # 取值：g['case_id'] 等于 c['case_id']。
                g["case_id"] == c["case_id"]
                # 继续限定当前结果的迭代或筛选条件：and g["status"] == "open"。
                and g["status"] == "open"
                # 继续限定当前结果的迭代或筛选条件：and (g["wait_until"] is None or now >= g["wait_until"])。
                and (g["wait_until"] is None or now >= g["wait_until"])
                # 继续限定当前结果的迭代或筛选条件：for g in memory.gaps.values()。
                for g in memory.gaps.values()
            )
            # 按下面的完整表达式计算或检查该状态。
            return (
                # 取值：-bool(c['wake_reasons'])。
                -bool(c["wake_reasons"]),
                # 取值：-('alert_activity' in c['wake_reasons'])。
                -("alert_activity" in c["wake_reasons"]),
                # 取值：-gap。
                -gap,
                # 取值：-c['priority']。
                -c["priority"],
                # 取值：c['last_review']。
                c["last_review"],
                # 取值：c['case_id']。
                c["case_id"],
            )

        # 返回条件成立时取 案件集合的最小值['case_id']，否则取 空值。
        return min(cases, key=rank)["case_id"] if cases else None


# 将任务、观测和案件记忆整理为策略消息。
class ContextBudgetExceeded(ValueError):
    """必需上下文超过预算；与实现错误分开处理。"""


# 压缩展示标题并保留接口校验约束。
def compact_schema(value):
    """去掉 schema 自动生成的展示标题；保留类型、说明和所有校验约束。"""
    # 满足以下条件时处理该分支：isinstance 的返回值。
    if isinstance(value, dict):
        # 返回按以下迭代与筛选条件收集的结果。
        return {
            # 取值：k。
            k: (
                # 取值：按以下迭代与筛选条件收集的结果。
                {name: compact_schema(schema) for name, schema in v.items()}
                # 继续限定当前结果的迭代或筛选条件：if k in ("properties", "$defs")。
                if k in ("properties", "$defs")
                # 取值：compact_schema 的返回值。
                else compact_schema(v)
            )
            # 继续限定当前结果的迭代或筛选条件：for k, v in value.items()。
            for k, v in value.items()
            # 继续限定当前结果的迭代或筛选条件：if k != "title"。
            if k != "title"
        }
    # 满足以下条件时处理该分支：isinstance 的返回值。
    if isinstance(value, list):
        # 返回按以下迭代与筛选条件收集的结果。
        return [compact_schema(v) for v in value]
    # 返回value。
    return value


# 策略输入选择、分页与令牌预算。
class ContextBuilder:
    # 初始化实例持有的配置和状态。
    def __init__(
        # 参数 self：由调用方传入，供下面逻辑使用。
        self,
        # 参数 token_budget：输入令牌预算。
        token_budget=16384,
        # 参数 token_counter：文本计数器。
        token_counter=None,
        # 参数 limits：各类记录呈现上限。
        limits=None,
        # 参数 message_counter：对话模板计数器。
        message_counter=None,
        # 参数 model_context：模型上下文元数据。
        model_context=None,
    ):
        # 将self.各类记录呈现上限设为按字段组织的记录。
        self.limits = {
            # 字段 cases：记录 20。
            "cases": 20,
            # 字段 cards：记录 30。
            "cards": 30,
            # 字段 entities：记录 40。
            "entities": 40,
            # 字段 alerts：记录 20。
            "alerts": 20,
            # 字段 candidates：记录 20。
            "candidates": 20,
            # 字段 hypotheses：记录 4。
            "hypotheses": 4,
            # 字段 recent_actions：记录 12。
            "recent_actions": 12,
            # 字段 card_page_size：记录 20。
            "card_page_size": 20,
        }
        # 将supplied设为各类记录呈现上限 或 按字段组织的记录。
        supplied = limits or {}
        # 满足以下条件时处理该分支：supplied的去重集合 减去 self.各类记录呈现上限的键集合 或 以下条件至少一项成立。
        if set(supplied) - self.limits.keys() or any(
            # 取值：v的类型 不是 int 或 v 不大于 0。
            type(v) is not int or v <= 0
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for v in supplied.values()
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("context limits must be known positive integers")
        # 满足以下条件时处理该分支：输入令牌预算的类型 不是 int 或 输入令牌预算 不大于 0。
        if type(token_budget) is not int or token_budget <= 0:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("context token budget must be a positive integer")
        # 合并当前状态；目标为 self.各类记录呈现上限。
        self.limits.update(supplied)
        # 将self.输入令牌预算设为输入令牌预算。
        self.token_budget = token_budget
        # 将self.模型上下文元数据设为模型上下文元数据 或 按字段组织的记录。
        self.model_context = model_context or {
            # 字段 count_method：记录 'utf8_bytes_fixture_only'。
            "count_method": "utf8_bytes_fixture_only"
        }
        # 将self.对话模板计数器设为对话模板计数器。
        self.message_counter = message_counter
        # 仅兼容离线 fixture；正式入口必须通过 resolve_context 提供消息计数器。
        self.count = token_counter or (lambda text: len(text.encode("utf-8")))

    # ── 构建入口：记忆视图 → 卡片选择 → 消息组装 → 预算裁剪 → 身份封装 ──
    def build(self, observation, memory, registry):
        # 消融只作用于本轮视图，不修改持久记忆。
        memory = self._memory_view(observation, memory)
        # 使用同一焦点选择后续卡片、假设与案件状态。
        focus = (
            Scheduler().select(memory, observation["visible_until_exclusive"])
            or memory.focus
        )
        # 案件正文允许在本轮预算裁剪时压缩，因此先复制。
        case = copy.deepcopy(memory.cases.get(focus))
        # 保留卡片来源及必须呈现的本轮取回记录。
        cards, refs, fresh_refs, case_refs, required_refs = self._select_cards(
            observation, memory, case
        )
        # 组装模型可见状态，不在这里执行工具或更新记忆。
        body, hypotheses, gaps = self._assemble_body(
            observation, memory, focus, case, cards, fresh_refs
        )
        # 裁剪只作用于该上下文视图，返回实际送入策略的消息。
        actual, messages = self._fit_budget(
            body, registry, fresh_refs, case_refs, required_refs
        )
        # 依据最终呈现内容计算引用集合和上下文身份。
        return self._package_context(
            observation, memory, focus, body, refs, hypotheses, gaps, actual, messages
        )

    # 记忆视图：只筛选当前消融配置需要的状态。
    def _memory_view(self, observation, memory):
        # 为禁用记忆的消融配置构造不依赖案件状态的上下文。
        if getattr(self, "disable_memory", False):
            # 将调查记忆设为调查记忆的独立副本。
            memory = copy.deepcopy(memory)
            # 将当前窗口起点设为环境公开观测中键'window'的值或默认值 或 按字段组织的记录中键'window_start'的值或默认值。
            start = (observation.get("window") or {}).get(
                # 取值：'window_start'。
                "window_start",
                # 窗口缺失时采用公开的数据可见上界。
                observation["visible_until_exclusive"],
            )
            # 将调查记忆.案件集合设为按以下迭代与筛选条件收集的结果。
            memory.cases = {
                # 取值：k。
                k: c
                # 逐项遍历下面的集合，保持结果与来源记录对齐。
                for k, c in memory.cases.items()
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                if c["last_review"] > start
            }
            # 将调查记忆.当前焦点案件设为条件成立时取 调查记忆.当前焦点案件，否则取 空值。
            memory.focus = memory.focus if memory.focus in memory.cases else None
            # 将调查记忆.调查假设设为按以下迭代与筛选条件收集的结果。
            memory.hypotheses = {
                # 取值：k。
                k: h
                # 继续限定当前结果的迭代或筛选条件：for k, h in memory.hypotheses.items()。
                for k, h in memory.hypotheses.items()
                # 继续限定当前结果的迭代或筛选条件：if h["case_id"] in memory.cases。
                if h["case_id"] in memory.cases
            }
            # 将调查记忆.待解缺口设为按以下迭代与筛选条件收集的结果。
            memory.gaps = {
                # 取值：k。
                k: g
                # 逐项遍历下面的集合，保持结果与来源记录对齐。
                for k, g in memory.gaps.items()
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                if g["case_id"] in memory.cases
            }
            # 将调查记忆.告警集合设为按以下迭代与筛选条件收集的结果。
            memory.alerts = {
                # 取值：k。
                k: a
                # 逐项遍历下面的集合，保持结果与来源记录对齐。
                for k, a in memory.alerts.items()
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                if a["case_id"] in memory.cases
            }
            # 将调查记忆.近期查询记录设为空列表。
            memory.queries = []
        # 共享原记忆或返回隔离的消融视图。
        return memory

    # 卡片选择：焦点案件引用、本轮返回卡与指定分页。
    def _select_cards(self, observation, memory, case):
        # 将最近工具结果设为环境公开观测中键'last_result'的值或默认值 或 按字段组织的记录。
        fresh = observation.get("last_result") or {}
        # fetch 返回既有卡片，不生成新卡 ID；按实际返回的卡片恢复本轮可见内容。
        fetched_refs = [
            # 取值：card[key]。
            card[key]
            # 继续限定当前结果的迭代或筛选条件：for card in fresh.get("payload", {}).get("cards", [])。
            for card in fresh.get("payload", {}).get("cards", [])
            # 继续限定当前结果的迭代或筛选条件：for key in ("anomaly_id", "evidence_id", "knowledge_id")。
            for key in ("anomaly_id", "evidence_id", "knowledge_id")
            # 继续限定当前结果的迭代或筛选条件：if key in card。
            if key in card
        ]
        # 将必须保留正文的取回卡片设为按以下迭代与筛选条件收集的结果。
        required_retrieval_refs = {
            # 取值：card[key]。
            card[key]
            # 继续限定当前结果的迭代或筛选条件：for card in fresh.get("payload", {}).get("cards", [])。
            for card in fresh.get("payload", {}).get("cards", [])
            # 继续限定当前结果的迭代或筛选条件：for key in ("evidence_id", "knowledge_id")。
            for key in ("evidence_id", "knowledge_id")
            # 继续限定当前结果的迭代或筛选条件：if key in card。
            if key in card
        }
        # 按下面的完整表达式计算或检查该状态。
        refs = set(
            # 取值：显式取回的卡片标识。
            fetched_refs
            # 取值：最近工具结果中键'evidence_card_ids'的值或默认值。
            + fresh.get("evidence_card_ids", [])
            # 取值：最近工具结果中键'anomaly_card_ids'的值或默认值。
            + fresh.get("anomaly_card_ids", [])
            # 取值：最近工具结果中键'knowledge_card_ids'的值或默认值。
            + fresh.get("knowledge_card_ids", [])
        )
        # 将案件关联卡片设为空去重集合。
        case_refs = set()
        # 满足以下条件时处理该分支：当前案件。
        if case:
            # 合并当前状态；目标为 案件关联卡片。
            case_refs.update(
                # 取值：当前案件['supporting_evidence']。
                case["supporting_evidence"]
                # 取值：当前案件['refuting_evidence']。
                + case["refuting_evidence"]
                # 取值：当前案件['conflicting_evidence']。
                + case["conflicting_evidence"]
                # 取值：当前案件['anomaly_refs']。
                + case["anomaly_refs"]
                # 取值：当前案件['knowledge_refs']。
                + case["knowledge_refs"]
            )
        # 合并当前状态；目标为 关联记录标识。
        refs.update(case_refs)
        # 案件关联证据保留；新查询按返回顺序展开有限张卡，其余仍通过稳定 ID 检索。
        fresh_refs = list(
            # 取值：dict.fromkeys。
            dict.fromkeys(
                # 取值：显式取回的卡片标识。
                fetched_refs
                # 取值：最近工具结果中键'anomaly_card_ids'的值或默认值。
                + fresh.get("anomaly_card_ids", [])
                # 取值：最近工具结果中键'evidence_card_ids'的值或默认值。
                + fresh.get("evidence_card_ids", [])
                # 取值：最近工具结果中键'knowledge_card_ids'的值或默认值。
                + fresh.get("knowledge_card_ids", [])
            )
        )
        # 将选入上下文的卡片标识设为案件关联卡片的有序结果 加上 按以下迭代与筛选条件收集的结果[:self.limits['cards']]。
        selected_refs = (
            # 取值：案件关联卡片的有序结果。
            sorted(case_refs)
            # 取值：按以下迭代与筛选条件收集的结果。
            + [key for key in fresh_refs if key not in case_refs][
                # 取值：:self.limits['cards']。
                : self.limits["cards"]
            ]
        )
        # 将上下文卡片正文设为按以下迭代与筛选条件收集的结果。
        cards = {
            # 取值：key。
            key: copy.deepcopy(
                # 取值：调查记忆.原始证据卡.get。
                memory.evidence.get(
                    # 取值：key。
                    key,
                    # 证据卡未命中时再查异常卡和知识卡。
                    memory.anomalies.get(key, memory.knowledge.get(key)),
                )
            )
            # 继续限定当前结果的迭代或筛选条件：for key in selected_refs。
            for key in selected_refs
        }
        # 显式 fetch 的当前页优先于 memory 中的完整卡，禁止重新展开整张卡。
        fetched = {
            # 取值：c中键'evidence_id'的值或默认值。
            c.get("evidence_id", c.get("anomaly_id", c.get("knowledge_id"))): c
            # 继续限定当前结果的迭代或筛选条件：for c in fresh.get("payload", {}).get("cards", [])。
            for c in fresh.get("payload", {}).get("cards", [])
        }
        # 将上下文卡片正文设为按以下迭代与筛选条件收集的结果。
        cards = {
            # 取值：key。
            key: (
                # 取值：取回卡片的当前页[key]的独立副本。
                copy.deepcopy(fetched[key])
                # 继续限定当前结果的迭代或筛选条件：if key in fetched and "page" in fetched[key]。
                if key in fetched and "page" in fetched[key]
                # 取值：条件成立时取 取回卡片的当前页[key]的独立副本，否则取 条件成立时取 card_view 的返回值，否则取 value。
                else (
                    # 参数 limit：使用 self.各类记录呈现上限['card_page_size']。
                    card_view(value, limit=self.limits["card_page_size"])
                    # 继续限定当前结果的迭代或筛选条件：if value。
                    if value
                    # 取值：value。
                    else value
                )
            )
            # 继续限定当前结果的迭代或筛选条件：for key, value in cards.items()。
            for key, value in cards.items()
        }
        # 选择结果同时携带裁剪所需的来源集合。
        return cards, refs, fresh_refs, case_refs, required_retrieval_refs

    # 上下文正文：固定能力说明、工作记忆与历史记录索引。
    def _assemble_body(self, observation, memory, focus, case, cards, fresh_refs):
        # 将调查假设设为按以下迭代与筛选条件收集的结果。
        hypotheses = [
            # 取值：h的独立副本。
            copy.deepcopy(h)
            # 继续限定当前结果的迭代或筛选条件：for h in memory.hypotheses.values()。
            for h in memory.hypotheses.values()
            # 继续限定当前结果的迭代或筛选条件：if h["case_id"] == focus。
            if h["case_id"] == focus
        ]
        # 依次处理调查假设中的h。
        for h in hypotheses:
            # 移除所选项；目标为 h。
            h.pop("supersedes", None)
        # 将待解缺口设为按以下迭代与筛选条件收集的结果。
        gaps = [
            # 取值：g的独立副本。
            copy.deepcopy(g)
            # 继续限定当前结果的迭代或筛选条件：for g in memory.gaps.values()。
            for g in memory.gaps.values()
            # 继续限定当前结果的迭代或筛选条件：if g["case_id"] == focus and g["status"] == "open"。
            if g["case_id"] == focus and g["status"] == "open"
        ]
        # 索引只展示受数量限制的最近记录；早期记录仍可通过稳定标识
        # 取回，不因上下文裁剪而从记忆中物理删除。
        index = {
            # 字段 cases：记录 按以下迭代与筛选条件收集的结果[:self.limits['cases']]。
            "cases": [
                # 取值：按以下迭代与筛选条件收集的结果。
                {k: c[k] for k in ("case_id", "status", "priority", "temperature")}
                # 继续限定当前结果的迭代或筛选条件：for c in sorted(。
                for c in sorted(
                    # 取值：调查记忆.案件集合的值集合。
                    memory.cases.values(),
                    # 参数 key：使用 lambda c: (c['last_review'], c['case_id'])。
                    key=lambda c: (c["last_review"], c["case_id"]),
                    # 参数 reverse：使用 真。
                    reverse=True,
                )
                # 继续限定当前结果的迭代或筛选条件：if c["case_id"] != focus。
                if c["case_id"] != focus
                # 取值：:self.limits['cases']。
            ][: self.limits["cases"]],
            # 字段 knowledge_ids：记录 调查记忆.知识卡的列表[-self.limits['cards']:]。
            "knowledge_ids": list(memory.knowledge)[-self.limits["cards"] :],
            # 字段 evidence_ids：记录 调查记忆.原始证据卡的列表[-self.limits['cards']:]。
            "evidence_ids": list(memory.evidence)[-self.limits["cards"] :],
            # 字段 anomaly_ids：记录 调查记忆.异常卡的列表[-self.limits['cards']:]。
            "anomaly_ids": list(memory.anomalies)[-self.limits["cards"] :],
            # 字段 entity_ids：记录 调查记忆.已观察实体的列表[-self.limits['entities']:]。
            "entity_ids": list(memory.entities)[-self.limits["entities"] :],
            # 字段 alert_ids：记录 调查记忆.告警集合的列表[-self.limits['alerts']:]。
            "alert_ids": list(memory.alerts)[-self.limits["alerts"] :],
            # 字段 candidate_ids：记录 调查记忆.候选线索的列表[-self.limits['candidates']:]。
            "candidate_ids": list(memory.candidates)[-self.limits["candidates"] :],
        }
        # 满足以下条件时处理该分支：getattr 的返回值。
        if getattr(self, "disable_memory", False):
            # 将受容量限制的记忆索引设为按以下迭代与筛选条件收集的结果。
            index = {key: [] for key in index}
        # 将当前工作记忆视图设为按字段组织的记录。
        working = {
            # 字段 observation：记录 环境公开观测的独立副本。
            "observation": copy.deepcopy(observation),
            # 字段 focus_case：记录 当前案件。
            "focus_case": case,
            # 字段 hypotheses：记录 调查假设[:self.limits['hypotheses']]。
            "hypotheses": hypotheses[: self.limits["hypotheses"]],
            # 字段 gaps：记录 待解缺口。
            "gaps": gaps,
            # 字段 cards：记录 上下文卡片正文。
            "cards": cards,
            # 字段 active_alerts：记录 memory.active_alerts 的返回值。
            "active_alerts": memory.active_alerts(),
            # 字段 recent_actions：记录 调查记忆.近期查询记录[-self.limits['recent_actions']:]。
            "recent_actions": memory.queries[-self.limits["recent_actions"] :],
            # 摘要保留本案件当前时间前缀内重复查询的计数和结果引用。
            "query_summary": memory.query_summary(
                focus,
                observation["visible_until_exclusive"],
                self.limits["recent_actions"],
            ),
        }
        # 静态目录/规则只保留在 L0；observation 仅提供动态窗口和最近结果。
        for key in (
            # 取值：'schema'。
            "schema",
            # 取值：'catalog'。
            "catalog",
            # 取值：'detector_processing'。
            "detector_processing",
            # 取值：'knowledge_manifest_hash'。
            "knowledge_manifest_hash",
            # 取值：'tool_limits'。
            "tool_limits",
            # 取值：'short_horizon_ns'。
            "short_horizon_ns",
        ):
            # 移除所选项；目标为 当前工作记忆视图['observation']。
            working["observation"].pop(key, None)
        # 工具结果中的卡片正文只在 cards 出现一次；错误和非卡片查询结果仍保留。
        last = working["observation"].get("last_result")
        # 满足以下条件时处理该分支：last 且 本轮新返回卡片标识 或 显式取回的卡片标识。
        if last and fresh_refs:
            # 将last['payload']设为按字段组织的记录。
            last["payload"] = {"retrievable_by_id": True}
        # 将待序列化内容设为按字段组织的记录。
        body = {
            # 字段 L0：记录 按字段组织的记录。
            "L0": {
                # 列出可用记忆操作；每类操作独立校验其证据和状态前置条件。
                "memory_operations": sorted(OP_ARGS),
                # 工作流阶段由执行层按工具推导，记忆操作使用各自领域前置条件。
                "short_horizon_ns": observation.get("short_horizon_ns"),
                # 字段 schema：记录 环境公开观测中键'schema'的值或默认值。
                "schema": observation.get("schema", {}),
                # 字段 detector_catalog：记录 环境公开观测中键'catalog'的值或默认值。
                "detector_catalog": observation.get("catalog", []),
                # 字段 detector_processing：记录 环境公开观测中键'detector_processing'的值或默认值。
                "detector_processing": observation.get("detector_processing", {}),
                # 字段 knowledge_manifest_hash：记录 环境公开观测中键'knowledge_manifest_hash'的值或默认值。
                "knowledge_manifest_hash": observation.get("knowledge_manifest_hash"),
                # 字段 tool_limits：记录 环境公开观测中键'tool_limits'的值或默认值。
                "tool_limits": observation.get("tool_limits", {}),
            },
            # 字段 L1：记录 当前工作记忆视图。
            "L1": working,
            # 字段 L2：记录 受容量限制的记忆索引。
            "L2": index,
        }
        # 返回正文与完整候选集合，以便统计省略数量。
        return body, hypotheses, gaps

    # 预算控制：先裁旧操作，再压缩历史正文，保留本轮必需取证。
    def _fit_budget(
        self, body, registry, fresh_refs, case_refs, required_retrieval_refs
    ):
        # 这些引用均指向本轮正文，裁剪不会写回持久记忆。
        working, index = body["L1"], body["L2"]
        # 卡片与案件按同一顺序接受预算压缩。
        cards, case = working["cards"], working["focus_case"]
        # 将系统提示与决策格式设为load_policy_prompt 的返回值 加上 '\nDecision schema: ' 加上 canonical 的返回值。
        system = (
            # 取值：load_policy_prompt 的返回值。
            load_policy_prompt()
            # 取值：'\nDecision schema: '。
            + "\nDecision schema: "
            # 取值：canonical 的返回值。
            + canonical(compact_schema(DecisionEnvelope.model_json_schema()))
        )

        # 将可用工具描述设为按以下迭代与筛选条件收集的结果。
        tools = [
            {
                # 取值：compact_schema 的返回值。
                **compact_schema(spec.descriptor()),
                # 字段 allowed_phases：记录 工具契约.allowed_phases。
                "allowed_phases": spec.allowed_phases,
                # 字段 target_levels：记录 工具契约.target_levels。
                "target_levels": spec.target_levels,
                # 字段 temporal_scopes：记录 工具契约.temporal_scopes。
                "temporal_scopes": spec.temporal_scopes,
            }
            # 继续限定当前结果的迭代或筛选条件：for spec in registry.specs.values()。
            for spec in registry.specs.values()
        ]

        # 将当前选中的上下文内容封装为对话消息。
        def messages():
            # 返回按字段组织的记录、按字段组织的记录。
            return [
                # 字段 role：记录 'system'。
                {"role": "system", "content": system},
                {
                    # 字段 role：记录 'user'。
                    "role": "user",
                    # 字段 content：记录 canonical 的返回值。
                    "content": canonical({"context": body, "tools": tools}),
                },
            ]

        # 使用当前消息计数方式计算输入长度。
        def count():
            # 返回条件成立时取 self.message_counter 的返回值，否则取 self.count 的返回值。
            return (
                # 取值：self.message_counter 的返回值。
                self.message_counter(messages())
                # 继续限定当前结果的迭代或筛选条件：if self.message_counter。
                if self.message_counter
                # 取值：self.count 的返回值。
                else self.count(canonical(messages()))
            )

        # 首先淘汰最早历史动作，始终保留最新一条用于错误恢复与重复查询识别。
        while count() > self.token_budget and len(working["recent_actions"]) > 1:
            # 移除所选项；目标为 当前工作记忆视图['recent_actions']。
            working["recent_actions"].pop(0)
        # 满足以下条件时处理该分支：count 的返回值 大于 self.输入令牌预算。
        if count() > self.token_budget:
            # 依次处理上下文卡片正文的键值对中的key、card。
            for key, card in cards.items():
                # 满足以下条件时处理该分支：count 的返回值 不大于 self.输入令牌预算。
                if count() <= self.token_budget:
                    # 结束当前循环，不再继续本轮迭代。
                    break
                # 本轮主动取回/查询的正文必须可见；否则会陷入“取回后再取回”。
                if key in fresh_refs:
                    # 跳过当前项，继续处理下一项。
                    continue
                # 满足以下条件时处理该分支：card 且 'knowledge_id' 属于 card。
                if card and "knowledge_id" in card:
                    # 将card['description']设为'retrievable_by_id'。
                    card["description"] = "retrievable_by_id"
                # 满足以下条件时处理该分支：card 且 isinstance 的返回值。
                if card and isinstance(card.get("observation"), dict):
                    # 将card['observation']设为按字段组织的记录。
                    card["observation"] = {"retrievable_by_id": True}
            # 满足以下条件时处理该分支：当前工作记忆视图['observation']中键'last_result'的值或默认值。
            if working["observation"].get("last_result"):
                # 将当前工作记忆视图['observation']['last_result']['payload']设为按字段组织的记录。
                working["observation"]["last_result"]["payload"] = {
                    # 字段 retrievable_by_id：记录 真。
                    "retrievable_by_id": True
                }
            # 满足以下条件时处理该分支：当前案件。
            if case:
                # 将当前案件['storyline']设为按以下迭代与筛选条件收集的结果。
                case["storyline"] = [
                    # 取值：按以下迭代与筛选条件收集的结果。
                    {k: v for k, v in edge.items() if k not in ("summary", "claim")}
                    # 继续限定当前结果的迭代或筛选条件：for edge in case["storyline"]。
                    for edge in case["storyline"]
                ]
        # 新查询卡可按需重新取回，不能让批量返回挤掉案件关系、缺口和触发条件。
        optional_cards = [
            # 取值：key。
            key
            # 继续限定当前结果的迭代或筛选条件：for key in cards。
            for key in cards
            # 继续限定当前结果的迭代或筛选条件：if key not in case_refs and key not in required_retrieval_refs。
            if key not in case_refs and key not in required_retrieval_refs
        ]
        # 条件成立期间继续处理：count 的返回值 大于 self.输入令牌预算 且 可从本轮上下文移除的卡片。
        while count() > self.token_budget and optional_cards:
            # 移除所选项；目标为 上下文卡片正文。
            cards.pop(optional_cards.pop(0))
        # 先裁剪索引条目，保留案件证据关系、缺口和触发条件。
        while count() > self.token_budget and any(index.values()):
            # 将key设为受容量限制的记忆索引的最大值。
            key = max(index, key=lambda k: len(index[k]))
            # 满足以下条件时处理该分支：受容量限制的记忆索引[key]。
            if index[key]:
                # 移除所选项；目标为 受容量限制的记忆索引[key]。
                index[key].pop(-1 if key == "cases" else 0)
        # 将实际计数或文件清单设为count 的返回值。
        actual = count()
        # 满足以下条件时处理该分支：实际计数或文件清单 大于 self.输入令牌预算。
        if actual > self.token_budget:
            # 抛出 ContextBudgetExceeded，具体失败原因保留在下面的英文消息中。
            raise ContextBudgetExceeded(
                # 取值：'context structural minimum exceeds token budget'。
                "context structural minimum exceeds token budget"
            )
        # 再次渲染最终正文，与实际计数保持一致。
        return actual, messages()

    # 上下文身份：引用可见性、预算记录与消息内容一致。
    def _package_context(
        self, observation, memory, focus, body, refs, hypotheses, gaps, actual, messages
    ):
        # 这些引用均指向本轮正文，裁剪不会写回持久记忆。
        working, index = body["L1"], body["L2"]
        # 卡片与案件按同一顺序接受预算压缩。
        cards, case = working["cards"], working["focus_case"]
        # 将本轮可引用记录设为上下文卡片正文的去重集合。
        included = set(cards)
        # 满足以下条件时处理该分支：当前案件。
        if case:
            # 纳入当前集合；目标为 本轮可引用记录。
            included.add(case["case_id"])
            # 合并当前状态；目标为 本轮可引用记录。
            included.update(case["frontier"])
        # 合并当前状态；目标为 本轮可引用记录。
        included.update(
            # 取值：h['hypothesis_id']。
            h["hypothesis_id"]
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for h in hypotheses[: self.limits["hypotheses"]]
        )
        # 合并当前状态；目标为 本轮可引用记录。
        included.update(g["gap_id"] for g in gaps)
        # 依次处理受容量限制的记忆索引的键值对中的key、items。
        for key, items in index.items():
            # 满足以下条件时处理该分支：key 等于 'cases'。
            if key == "cases":
                # 合并当前状态；目标为 本轮可引用记录。
                included.update(c["case_id"] for c in items)
            # 其余情况使用下面的替代路径。
            else:
                # 合并当前状态；目标为 本轮可引用记录。
                included.update(items)
        # 合并当前状态；目标为 本轮可引用记录。
        included.update(a["alert_id"] for a in working["active_alerts"])
        # 依次处理上下文卡片正文的值集合中的card。
        for card in cards.values():
            # 满足以下条件时处理该分支：card。
            if card:
                # 合并当前状态；目标为 本轮可引用记录。
                included.update(card.get("node_uuids", []))
                # 合并当前状态；目标为 本轮可引用记录。
                included.update(card.get("edge_ids", []))
        # 将当前策略上下文设为按字段组织的记录。
        context = {
            # 字段 memory_version：记录 调查记忆.已提交状态版本。
            "memory_version": memory.version,
            # 字段 visible_until_exclusive：记录 环境公开观测['visible_until_exclusive']。
            "visible_until_exclusive": observation["visible_until_exclusive"],
            # 字段 focus_case_id：记录 当前焦点案件。
            "focus_case_id": focus,
            # 字段 included_record_ids：记录 本轮可引用记录的有序结果。
            "included_record_ids": sorted(included),
            # 字段 omitted_record_counts：记录 按字段组织的记录。
            "omitted_record_counts": {
                # 字段 cards：记录 关联记录标识的数量 减去 上下文卡片正文的数量。
                "cards": len(refs) - len(cards),
                # 字段 knowledge：记录 调查记忆.知识卡的数量 减去 受容量限制的记忆索引['knowledge_ids']的数量。
                "knowledge": len(memory.knowledge) - len(index["knowledge_ids"]),
                # 字段 hypotheses：记录 0的最大值。
                "hypotheses": max(0, len(hypotheses) - self.limits["hypotheses"]),
                # 字段 evidence：记录 调查记忆.原始证据卡的数量 减去 受容量限制的记忆索引['evidence_ids']的数量。
                "evidence": len(memory.evidence) - len(index["evidence_ids"]),
                # 字段 anomalies：记录 调查记忆.异常卡的数量 减去 受容量限制的记忆索引['anomaly_ids']的数量。
                "anomalies": len(memory.anomalies) - len(index["anomaly_ids"]),
            },
            # 字段 model_context：记录 self.模型上下文元数据。
            "model_context": self.model_context,
            # 字段 token_budget：记录 self.输入令牌预算。
            "token_budget": self.token_budget,
            # 字段 selection_limits：记录 self.各类记录呈现上限。
            "selection_limits": self.limits,
            # 字段 serialized_token_count：记录 实际计数或文件清单。
            "serialized_token_count": actual,
            # 字段 body：记录 待序列化内容。
            "body": body,
            # 字段 messages：记录 messages 的返回值。
            "messages": messages,
        }
        # 将当前策略上下文['context_hash']设为当前策略上下文的内容指纹。
        context["context_hash"] = digest(context)
        # 将当前策略上下文['context_id']设为'CTX-' 加上 当前策略上下文['context_hash'][7:27]。
        context["context_id"] = "CTX-" + context["context_hash"][7:27]
        # 返回当前策略上下文。
        return context


# 解析模型容量、输出上限与分词器。
def resolve_context(config, policy_config, tokenizer=None, model=None):
    """解析模型元数据与实验覆盖值，返回 builder 和实际输出上限。

    API /models 不保证提供容量字段；缺失时要求配置 model_info，绝不猜容量。
    本地按实际 chat template 计数；API 可使用独立 tokenizer 并记录计数方式。
    """
    # 将上下文配置设为有效实验配置中键'context'的值或默认值的字典。
    options = dict(config.get("context", {}))
    # 将允许的取值或字段设为'max_input_tokens'、'max_output_tokens'、'model_info'、'tokenizer'、'safety_margin_tokens'、'limits'。
    allowed = {
        # 取值：'max_input_tokens'。
        "max_input_tokens",
        # 取值：'max_output_tokens'。
        "max_output_tokens",
        # 取值：'model_info'。
        "model_info",
        # 取值：'tokenizer'。
        "tokenizer",
        # 取值：'safety_margin_tokens'。
        "safety_margin_tokens",
        # 取值：'limits'。
        "limits",
    }
    # 满足以下条件时处理该分支：上下文配置的去重集合 减去 允许的取值或字段。
    if set(options) - allowed:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("unknown context configuration fields")
    # 将模型容量元数据设为上下文配置中键'model_info'的值或默认值 或 按字段组织的记录的字典。
    info = dict(options.get("model_info") or {})
    # 将source设为'config.model_info'。
    source = "config.model_info"
    # 满足以下条件时处理该分支：不满足（模型容量元数据）。
    if not info:
        # 满足以下条件时处理该分支：语言模型 不是 空值。
        if model is not None:
            # 将model_config设为语言模型.有效实验配置。
            model_config = model.config
            # 将text_config设为getattr 的返回值。
            text_config = getattr(model_config, "text_config", model_config)
            # 将模型容量元数据设为按字段组织的记录。
            info = {
                # 字段 context_window：记录 getattr 的返回值。
                "context_window": getattr(text_config, "max_position_embeddings", None)
            }
            # 将source设为'model.config'。
            source = "model.config"
        # 其余情况使用下面的替代路径。
        else:
            # 将url设为policy_config['base_url'].rstrip 的返回值 加上 '/models'。
            url = policy_config["base_url"].rstrip("/") + "/models"
            # 将HTTP 请求设为urllib.request.Request 的返回值。
            request = urllib.request.Request(
                # 取值：url。
                url,
                # 参数 headers：使用 按字段组织的记录。
                headers={
                    # 字段 Authorization：记录 'Bearer ' 加上 os.environ[policy_config['api_key_env']]。
                    "Authorization": "Bearer "
                    # 取值：os.environ[policy_config['api_key_env']]。
                    + os.environ[policy_config["api_key_env"]]
                },
            )
            # 在受控作用域中使用urllib.request.urlopen(request, timeout=30)。
            with urllib.request.urlopen(request, timeout=30) as response:
                # 将records设为json.load 的返回值['data']。
                records = json.load(response)["data"]
            # 将name设为policy_config中键'wire_model'的值或默认值 或 policy_config中键'snapshot'的值或默认值 或 policy_config['model']。
            name = (
                # 取值：policy_config中键'wire_model'的值或默认值。
                policy_config.get("wire_model")
                # 继续限定当前结果的迭代或筛选条件：or policy_config.get("snapshot")。
                or policy_config.get("snapshot")
                # 继续限定当前结果的迭代或筛选条件：or policy_config["model"]。
                or policy_config["model"]
            )
            # 将模型容量元数据设为首个匹配项，缺失时采用指定默认值。
            info = next((row for row in records if row["id"] == name), {})
            # 将source设为url。
            source = url
    # 将模型总上下文容量设为模型容量元数据中键'context_window'的值或默认值。
    capacity = info.get("context_window")
    # 将输出令牌上限设为上下文配置中键'max_output_tokens'的值或默认值。
    output = options.get("max_output_tokens")
    # 满足以下条件时处理该分支：输出令牌上限 是 空值。
    if output is None:
        # 将输出令牌上限设为policy_config中键'max_tokens'的值或默认值。
        output = policy_config.get("max_tokens", policy_config.get("max_new_tokens"))
    # 满足以下条件时处理该分支：输出令牌上限 是 空值。
    if output is None:
        # 将输出令牌上限设为模型容量元数据中键'max_output_tokens'的值或默认值。
        output = info.get("max_output_tokens")
    # 将预留安全令牌设为上下文配置中键'safety_margin_tokens'的值或默认值。
    margin = options.get("safety_margin_tokens", 256)
    # 满足以下条件时处理该分支：模型总上下文容量的类型 不是 int 或 模型总上下文容量 不大于 0。
    if type(capacity) is not int or capacity <= 0:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'model context window unavailable; configure context.model_info.context_window'。
            "model context window unavailable; configure context.model_info.context_window"
        )
    # 满足以下条件时处理该分支：输出令牌上限的类型 不是 int 或 输出令牌上限 不大于 0。
    if type(output) is not int or output <= 0:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'model output limit unavailable; configure context.max_output_tokens'。
            "model output limit unavailable; configure context.max_output_tokens"
        )
    # 满足以下条件时处理该分支：预留安全令牌的类型 不是 int 或 预留安全令牌 小于 0。
    if type(margin) is not int or margin < 0:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("safety_margin_tokens must be nonnegative")
    # 满足以下条件时处理该分支：模型容量元数据中键'max_output_tokens'的值或默认值 且 输出令牌上限 大于 模型容量元数据['max_output_tokens']。
    if info.get("max_output_tokens") and output > info["max_output_tokens"]:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("output override exceeds model limit")
    # 将扣除输出与余量后的输入容量设为模型总上下文容量 减去 输出令牌上限 减去 预留安全令牌。
    available = capacity - output - margin
    # 将实际输入令牌上限设为上下文配置中键'max_input_tokens'的值或默认值。
    input_limit = options.get("max_input_tokens")
    # 满足以下条件时处理该分支：实际输入令牌上限 是 空值。
    if input_limit is None:
        # 将实际输入令牌上限设为有效实验配置中键'context_budget'的值或默认值。
        input_limit = config.get("context_budget", available)
    # 满足以下条件时处理该分支：实际输入令牌上限的类型 不是 int 或 不满足（0 小于 实际输入令牌上限 不大于 扣除输出与余量后的输入容量）。
    if type(input_limit) is not int or not 0 < input_limit <= available:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("input + output + safety margin exceeds model context window")
    # 将分词器配置设为上下文配置中键'tokenizer'的值或默认值 或 按字段组织的记录的字典。
    token_options = dict(options.get("tokenizer") or {})
    # 将分词后端设为分词器配置中键'backend'的值或默认值。
    backend = token_options.get("backend", "huggingface")
    # 满足以下条件时处理该分支：分词器配置的去重集合 减去 'backend'、'name'、'revision'、'chat_template_kwargs'。
    if set(token_options) - {"backend", "name", "revision", "chat_template_kwargs"}:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("unknown tokenizer configuration fields")
    # 满足以下条件时处理该分支：语言模型 不是 空值 且 分词后端 不同于 'huggingface' 或 分词器配置中键'name'的值或默认值 且 分词器配置['name'] 不同于 getattr 的返回值。
    if model is not None and (
        # 取值：分词后端 不同于 'huggingface'。
        backend != "huggingface"
        # 继续限定当前结果的迭代或筛选条件：or (。
        or (
            # 取值：分词器配置中键'name'的值或默认值。
            token_options.get("name")
            # 继续限定当前结果的迭代或筛选条件：and token_options["name"] != getattr(tokenizer, "name_or_path", None)。
            and token_options["name"] != getattr(tokenizer, "name_or_path", None)
        )
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("local context must use the actual policy/training tokenizer")
    # 满足以下条件时处理该分支：分词后端 等于 'huggingface'。
    if backend == "huggingface":
        # 满足以下条件时处理该分支：分词器 是 空值 或 语言模型 是 空值 且 分词器配置中键'name'的值或默认值。
        if tokenizer is None or (model is None and token_options.get("name")):
            # 加载与模型对应的分词器。
            from transformers import AutoTokenizer

            # 将name设为分词器配置中键'name'的值或默认值 或 policy_config中键'model_path'的值或默认值。
            name = token_options.get("name") or policy_config.get("model_path")
            # 满足以下条件时处理该分支：不满足（name）。
            if not name:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("API context requires an explicit tokenizer.name")
            # 将分词器设为AutoTokenizer.from_pretrained 的返回值。
            tokenizer = AutoTokenizer.from_pretrained(
                # 参数 revision：使用 分词器配置中键'revision'的值或默认值。
                name,
                # 使用配置指定的分词器版本。
                revision=token_options.get("revision"),
                # 加载分词器时不执行远程仓库的自定义代码。
                trust_remote_code=False,
            )
        # 将name设为getattr 的返回值。
        name = getattr(tokenizer, "name_or_path", token_options.get("name", "local"))
        # 将对话模板参数设为分词器配置中键'chat_template_kwargs'的值或默认值。
        kwargs = token_options.get("chat_template_kwargs", {"enable_thinking": False})
        # 满足以下条件时处理该分支：语言模型 不是 空值 且 对话模板参数 不同于 按字段组织的记录。
        if model is not None and kwargs != {"enable_thinking": False}:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError(
                # 取值：'local context template must match LocalPolicy/SFT enable_thinking=False'。
                "local context template must match LocalPolicy/SFT enable_thinking=False"
            )
        # 满足以下条件时处理该分支：getattr 的返回值。
        if getattr(tokenizer, "chat_template", None):

            # 计算对话模板或内容估计的令牌数量。
            def counter(messages):
                # 返回tokenizer.apply_chat_template 的返回值的数量。
                return len(
                    # 取值：分词器.apply_chat_template。
                    tokenizer.apply_chat_template(
                        # 参数 tokenize：使用 真。
                        messages,
                        # 按实际模板生成令牌用于计数。
                        tokenize=True,
                        # 加入助手生成起始标记，与推理保持一致。
                        add_generation_prompt=True,
                        # 传入已经核验的对话模板参数。
                        **kwargs,
                    )
                )

            # 将method设为'huggingface_chat_template'。
            method = "huggingface_chat_template"
        # 其余情况使用下面的替代路径。
        else:
            # 满足以下条件时处理该分支：语言模型 不是 空值。
            if model is not None:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("local tokenizer has no chat template")

            # 计算对话模板或内容估计的令牌数量。
            def counter(messages):
                # 返回按以下迭代与筛选条件收集的结果的总和 加上 3。
                return (
                    # 取值：sum。
                    sum(
                        # 参数 add_special_tokens：使用 假。
                        len(tokenizer.encode(m["content"], add_special_tokens=False))
                        # 取值：4。
                        + 4
                        # 继续限定当前结果的迭代或筛选条件：for m in messages。
                        for m in messages
                    )
                    # 取值：3。
                    + 3
                )

            # 将method设为'huggingface_content_estimate'。
            method = "huggingface_content_estimate"
    # 满足以下条件时处理该分支：分词后端 等于 'tiktoken'。
    elif backend == "tiktoken":
        # 按需加载 tiktoken，未使用该后端时无需初始化重依赖。
        import tiktoken

        # 将name设为分词器配置中键'name'的值或默认值。
        name = token_options.get("name")
        # 满足以下条件时处理该分支：不满足（name）。
        if not name:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("tiktoken requires an explicit encoding name")
        # 将编码器设为tiktoken.get_encoding 的返回值。
        encoder = tiktoken.get_encoding(name)

        # 计算对话模板或内容估计的令牌数量。
        def counter(messages):
            # 返回按以下迭代与筛选条件收集的结果的总和 加上 3。
            return (
                # 取值：sum。
                sum(
                    # 参数 disallowed_special：使用 空列表。
                    len(encoder.encode(m["content"], disallowed_special=())) + 4
                    # 继续限定当前结果的迭代或筛选条件：for m in messages。
                    for m in messages
                )
                # 取值：3。
                + 3
            )

        # 将method设为'tiktoken_content_estimate'。
        method = "tiktoken_content_estimate"
    # 其余情况使用下面的替代路径。
    else:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("tokenizer backend must be huggingface or tiktoken")
    # 将解析后的配置设为按字段组织的记录。
    resolved = {
        # 字段 context_window：记录 模型总上下文容量。
        "context_window": capacity,
        # 字段 max_input_tokens：记录 实际输入令牌上限。
        "max_input_tokens": input_limit,
        # 字段 max_output_tokens：记录 输出令牌上限。
        "max_output_tokens": output,
        # 字段 safety_margin_tokens：记录 预留安全令牌。
        "safety_margin_tokens": margin,
        # 字段 metadata_source：记录 source。
        "metadata_source": source,
        # 字段 tokenizer：记录 name。
        "tokenizer": name,
        # 字段 tokenizer_revision：记录 分词器配置中键'revision'的值或默认值。
        "tokenizer_revision": token_options.get("revision"),
        # 字段 count_method：记录 method。
        "count_method": method,
        # 字段 chat_template_kwargs：记录 分词器配置中键'chat_template_kwargs'的值或默认值。
        "chat_template_kwargs": token_options.get(
            # 字段 enable_thinking：记录 假。
            "chat_template_kwargs",
            # 没有覆盖时沿用不展开思考区段的模板设置。
            {"enable_thinking": False},
        ),
    }
    # 返回ContextBuilder 的返回值、输出令牌上限。
    return (
        # 取值：ContextBuilder。
        ContextBuilder(
            # 取值：实际输入令牌上限。
            input_limit,
            # 参数 limits：各类记录呈现上限。
            limits=options.get("limits", config.get("context_limits")),
            # 参数 message_counter：对话模板计数器。
            message_counter=counter,
            # 参数 model_context：模型上下文元数据。
            model_context=resolved,
        ),
        # 取值：输出令牌上限。
        output,
    )
