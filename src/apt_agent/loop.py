"""调查执行：ActionValidator 解析与校验动作；AgentRunner 编排调用、记录和检查点。"""

# 延迟解析类型标注，避免类型声明造成运行时循环依赖。
from __future__ import annotations

# 将运行依赖集中为类型化状态，供初始化、单步执行和收尾共享。
from dataclasses import dataclass

# 以路径对象处理资源和产物位置。
from pathlib import Path

# 创建独立记忆副本，避免试算修改真实状态。
import copy

# 读写结构化配置和轨迹记录。
import json

# 使用单调时钟记录实际耗时。
import time

# 识别 HTTP 服务错误，仅记录数值状态码，不记录 URL、响应正文或凭据。
from urllib.error import HTTPError

# 引入 ValidationError，供本模块下面的接口使用。
from jsonschema import ValidationError as ToolValidationError

# 引入 ContextBuilder, ContextBudgetExceeded，供本模块下面的接口使用。
from apt_agent.context import ContextBuilder, ContextBudgetExceeded

# 引入 MemoryController，供本模块下面的接口使用。
from apt_agent.memory import MemoryController

# 交互数据合同与具体执行逻辑分离。
from env.schemas import DecisionEnvelope, TERMINAL_CASE_STATUSES

# 引入 PHASE_TOOLS, ToolRegistry, public_validation_error，供本模块下面的接口使用。
from env.tools import PHASE_TOOLS, ToolRegistry, public_validation_error

# 引入 TraceRecorder, load_checkpoint，供本模块下面的接口使用。
from env.trace import TraceRecorder, load_checkpoint

# 引入 ResourceMeter，供本模块下面的接口使用。
from runtime_metrics import ResourceMeter

# 引入内容指纹工具。
from storage import digest

# 推断调查动作对应的工作流阶段。

# 将__all__设为'PHASE_TOOLS'、'phase'。
__all__ = ["PHASE_TOOLS", "phase"]


# 结合工具和案件状态确定当前调查阶段。
def phase(memory, env):
    # 将当前案件设为调查记忆.案件集合中键调查记忆.当前焦点案件的值或默认值。
    case = memory.cases.get(memory.focus)
    # 满足以下条件时处理该分支：当前案件。
    if case:
        # 满足以下条件时处理该分支：当前案件['status'] 属于 'deferred'、'closed_benign'、'merged'。
        if case["status"] in TERMINAL_CASE_STATUSES | {"deferred"}:
            # 返回'WAIT'。
            return "WAIT"
        # 满足以下条件时处理该分支：当前案件['provisional_incident_status'] 等于 'ready_to_alert'。
        if case["provisional_incident_status"] == "ready_to_alert":
            # 返回'DECIDE'。
            return "DECIDE"
        # 满足以下条件时处理该分支：当前案件['supporting_evidence']。
        if case["supporting_evidence"]:
            # 返回'CORROBORATE'。
            return "CORROBORATE"
        # 返回'INVESTIGATE'。
        return "INVESTIGATE"
    # 满足以下条件时处理该分支：以下条件至少一项成立。
    if any(c["status"] == "candidate" for c in memory.candidates.values()):
        # 返回'TRIAGE'。
        return "TRIAGE"
    # 返回'MONITOR'。
    return "MONITOR"


# 记忆操作解释决策前上下文；WAIT 允许先完成案件处置，
# 再由同一决策推进到下一数据窗口。
# 限定各调查阶段允许执行的记忆操作。


# 校验策略动作与环境、记忆和工作流约束的一致性。


# 集中检查结构化动作的合法性。
class ActionValidator:
    """解析可推导的调用元数据，并校验可见性、证据和状态转换。"""

    # ── 参数解析：只补缺省值，显式提供的参数保持原样 ──
    def resolve(self, response, context, memory, env):
        # 先执行结构校验，拼错字段不会被自动吞掉。
        decision = DecisionEnvelope.model_validate(response).model_copy(deep=True)
        # 决策编号是执行层元数据，模型可省略。
        if not decision.decision_id:
            decision.decision_id = f"DECISION-{env.decisions:06}"
        # 单一案件可以由记忆操作确定；多个案件仍由后续校验拒绝。
        cases = {
            getattr(op.arguments, "case_id", None) for op in decision.memory_ops
        } - {None}
        # 焦点仅从本轮操作或已呈现的案件中补齐。
        if decision.focus_case_id is None:
            decision.focus_case_id = (
                next(iter(cases)) if len(cases) == 1 else context.get("focus_case_id")
            )
        # 注册表决定工具能力，未知工具不能进入默认分派。
        action = decision.next_action
        if action.tool_name not in env.registry.specs:
            raise ValueError("unknown tool")
        spec = env.registry.specs[action.tool_name]
        # 根据工具用途选阶段，显式阶段仍必须属于工具允许的阶段。
        if action.workflow_phase is None:
            if action.tool_name == "advance_time":
                selected = "WAIT"
            elif spec.category == "knowledge" or action.tool_name == "fetch_knowledge":
                selected = "EXPLAIN"
            elif action.tool_name == "describe_detector":
                selected = "BOOTSTRAP"
            elif (
                decision.focus_case_id
                and "INVESTIGATE" in PHASE_TOOLS
                and action.tool_name in PHASE_TOOLS["INVESTIGATE"]
            ):
                selected = "INVESTIGATE"
            else:
                selected = "MONITOR"
            # 无默认阶段的工具优先采用注册表允许的阶段。
            if action.tool_name not in PHASE_TOOLS.get(selected, set()):
                selected = next(
                    k for k, names in PHASE_TOOLS.items() if action.tool_name in names
                )
            action.workflow_phase = selected.lower()
        # 目标层级从明确的实体参数或查询目标数推导。
        if action.target_level is None:
            targets = action.arguments.get("target_refs", [])
            if "node_uuid" in action.arguments and "entity" in spec.target_levels:
                action.target_level = "entity"
            elif targets and "candidate_set" in spec.target_levels:
                action.target_level = "entity" if len(targets) == 1 else "candidate_set"
            elif (
                spec.target_levels[0] == "case"
                and not decision.focus_case_id
                and "entity" in spec.target_levels
            ):
                action.target_level = "entity"
            else:
                action.target_level = spec.target_levels[0]
        # 时间范围由实际请求区间推导，之后继续验证窗口和案件边界。
        if action.temporal_scope is None:
            tr = action.arguments.get("time_range")
            window = context["body"]["L1"]["observation"].get("window") or {}
            if action.tool_name == "compare_baseline":
                action.temporal_scope = "normal_baseline"
            elif not tr or tr["start"] >= window.get("window_start", env.task.start_ns):
                action.temporal_scope = "current_window"
            elif (
                context["visible_until_exclusive"] - tr["start"]
                <= env.task.short_horizon_ns
            ):
                action.temporal_scope = "short_horizon"
            else:
                action.temporal_scope = "case_lifetime"
        # 普通图工具没有知识层级；知识查询的具体层级由调用者指定。
        if action.knowledge_level is None:
            action.knowledge_level = "none"
        # 返回独立副本，原始模型输出留在轨迹中用于审查。
        return decision

    # ── 执行前校验：引用、领域事务、工具边界 ──
    # 核验动作范围、阶段与证据条件后交由环境验证。
    def validate(self, response, context, memory, env):
        # 将结构化决策设为DecisionEnvelope.model_validate 的返回值。
        decision = self.resolve(response, context, memory, env)
        # 将本轮上下文包含的记录标识设为当前策略上下文['included_record_ids']的去重集合。
        ids = set(context["included_record_ids"])
        # 满足以下条件时处理该分支：以下条件至少一项成立。
        if any(q.get("decision_id") == decision.decision_id for q in memory.queries):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("duplicate decision id")
        # 满足以下条件时处理该分支：当前策略上下文['memory_version'] 不同于 调查记忆.已提交状态版本。
        if context["memory_version"] != memory.version:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("stale context")
        # 满足以下条件时处理该分支：不满足（结构化决策.next_action.工具动作依据的去重集合 不大于 本轮上下文包含的记录标识）。
        if not set(decision.next_action.basis_refs) <= ids:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("basis ref outside context")
        # 满足以下条件时处理该分支：结构化决策.focus_case_id 且 结构化决策.focus_case_id 不属于 调查记忆.案件集合 且 不满足（以下条件至少一项成立）。
        if (
            # 取值：结构化决策.focus_case_id。
            decision.focus_case_id
            # 继续限定当前结果的迭代或筛选条件：and decision.focus_case_id not in memory.cases。
            and decision.focus_case_id not in memory.cases
            # 继续限定当前结果的迭代或筛选条件：and not any(。
            and not any(
                # 取值：记忆操作.记忆操作 等于 'open_case' 且 记忆操作.arguments.case_id 等于 结构化决策.focus_case_id。
                op.op == "open_case" and op.arguments.case_id == decision.focus_case_id
                # 继续限定当前结果的迭代或筛选条件：for op in decision.memory_ops。
                for op in decision.memory_ops
            )
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unknown focus case")
        # 满足以下条件时处理该分支：getattr 的返回值中键'disable_memory'的值或默认值。
        if getattr(env, "ablations", {}).get("disable_memory"):
            # 将fresh_cases设为条件成立时取 结构化决策.focus_case_id，否则取 空去重集合。
            fresh_cases = (
                # 取值：结构化决策.focus_case_id。
                {decision.focus_case_id}
                # 继续限定当前结果的迭代或筛选条件：if any(o.op == "open_case" for o in decision.memory_ops)。
                if any(o.op == "open_case" for o in decision.memory_ops)
                # 取值：空去重集合。
                else set()
            )
            # 满足以下条件时处理该分支：结构化决策.focus_case_id 且 结构化决策.focus_case_id 不属于 本轮上下文包含的记录标识 与之取并集 fresh_cases。
            if (
                # 取值：结构化决策.focus_case_id。
                decision.focus_case_id
                # 继续限定当前结果的迭代或筛选条件：and decision.focus_case_id not in ids | fresh_cases。
                and decision.focus_case_id not in ids | fresh_cases
            ):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("case outside current-window ablation context")
        # 依次处理结构化决策.memory_ops中的记忆操作。
        for op in decision.memory_ops:
            # 将案件标识设为getattr 的返回值。
            cid = getattr(op.arguments, "case_id", None)
            # 满足以下条件时处理该分支：案件标识 且 结构化决策.focus_case_id 不同于 案件标识。
            if cid and decision.focus_case_id != cid:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("one focus case per decision")
        # 调用 env.validate；目标为 交互环境。
        env.validate(decision.next_action)

        # 将拟执行工具动作设为结构化决策.next_action。
        action = decision.next_action
        # 将动作声明的工作流阶段设为action.workflow_phase.upper 的返回值。
        selected = action.workflow_phase.upper()
        # 工作流阶段描述工具动作；记忆更新单独由其类型与领域前置条件校验。
        # 满足以下条件时处理该分支：拟执行工具动作.tool_name 不属于 PHASE_TOOLS[动作声明的工作流阶段]。
        if action.tool_name not in PHASE_TOOLS[selected]:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("tool unavailable in current phase")
        # 先用决策前上下文试算记忆事务，再校验工具动作的前置条件；
        # 此处仅修改记忆副本，不提交真实调查状态。

        # 将试算后的记忆副本设为调查记忆的独立副本。
        projected = copy.deepcopy(memory)
        # 提交本次记忆事务；目标为 试算后的记忆副本。
        projected.transaction(decision.memory_ops, env, ids, decision.decision_id)
        # 将案件标识设为结构化决策.focus_case_id 或 当前策略上下文['focus_case_id']。
        cid = decision.focus_case_id or context["focus_case_id"]
        # 将当前案件设为试算后的记忆副本.案件集合中键案件标识的值或默认值。
        case = projected.cases.get(cid)
        # 满足以下条件时处理该分支：动作声明的工作流阶段 属于 'INVESTIGATE'、'EXPLAIN'、'CORROBORATE'、'DECIDE' 且 当前案件 是 空值。
        if (
            # 取值：动作声明的工作流阶段 属于 'INVESTIGATE'、'EXPLAIN'、'CORROBORATE'、'DECIDE'。
            selected in ("INVESTIGATE", "EXPLAIN", "CORROBORATE", "DECIDE")
            # 继续限定当前结果的迭代或筛选条件：and case is None。
            and case is None
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("phase requires a focus case")
        # 将工具契约设为交互环境.工具注册表.specs[拟执行工具动作.tool_name]。
        # 分别检查查询范围、知识依据和时间推进条件。
        self._validate_scope(action, context, env, case)
        self._validate_knowledge(action, selected, cid, ids, memory, env)
        self._validate_transition(
            decision, action, selected, cid, ids, projected, memory, env
        )
        return decision

    # ── 工具范围：实体、时间前缀及结果粒度 ──
    def _validate_scope(self, action, context, env, case):
        spec = env.registry.specs[action.tool_name]
        # 满足以下条件时处理该分支：拟执行工具动作.target_level 不属于 工具契约.target_levels。
        if action.target_level not in spec.target_levels:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("target level incompatible with tool")
        # 满足以下条件时处理该分支：拟执行工具动作.temporal_scope 不属于 工具契约.temporal_scopes。
        if action.temporal_scope not in spec.temporal_scopes:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("temporal scope incompatible with tool")
        # 满足以下条件时处理该分支：拟执行工具动作.target_level 等于 'case' 且 当前案件 是 空值 且 拟执行工具动作.tool_name 不属于 'describe_detector'。
        if (
            # 取值：拟执行工具动作.target_level 等于 'case'。
            action.target_level == "case"
            # 继续限定当前结果的迭代或筛选条件：and case is None。
            and case is None
            # 继续限定当前结果的迭代或筛选条件：and action.tool_name not in ("describe_detector",)。
            and action.tool_name not in ("describe_detector",)
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("case target requires focus case")
        # 按下面的完整表达式计算或检查该状态。
        if action.tool_name in (
            # 取值：'query_detector'。
            "query_detector",
            # 取值：'scan_statistical_anomalies'。
            "scan_statistical_anomalies",
            # 取值：拟执行工具动作.target_level 属于 'entity'、'local_subgraph'。
        ) and action.target_level in ("entity", "local_subgraph"):
            # 将targets设为拟执行工具动作.arguments中键'target_refs'的值或默认值。
            targets = action.arguments.get("target_refs", [])
            # 满足以下条件时处理该分支：不满足（targets） 或 拟执行工具动作.target_level 等于 'entity' 且 targets的数量 不同于 1。
            if not targets or (action.target_level == "entity" and len(targets) != 1):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError(
                    # 取值：'entity detector action requires one explicit observed target'。
                    "entity detector action requires one explicit observed target"
                )
            # 满足以下条件时处理该分支：拟执行工具动作.target_level 等于 'local_subgraph'。
            if action.target_level == "local_subgraph":
                # 将检测器能力目录设为当前策略上下文['body']['L0']['detector_catalog']。
                catalog = context["body"]["L0"]["detector_catalog"]
                # 满足以下条件时处理该分支：不满足（以下条件至少一项成立）。
                if not any(
                    # 取值：t['template_id'] 等于 拟执行工具动作.arguments['detector_id']。
                    t["template_id"] == action.arguments["detector_id"]
                    # 继续限定当前结果的迭代或筛选条件：and t["granularity"] == "local_subgraph"。
                    and t["granularity"] == "local_subgraph"
                    # 继续限定当前结果的迭代或筛选条件：for t in catalog。
                    for t in catalog
                ):
                    # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                    raise ValueError("detector does not produce local subgraphs")
        # 将查询时间范围设为拟执行工具动作.arguments中键'time_range'的值或默认值。
        tr = action.arguments.get("time_range")
        # 将当前已释放窗口设为当前策略上下文['body']['L1']['observation']中键'window'的值或默认值 或 按字段组织的记录。
        window = context["body"]["L1"]["observation"].get("window") or {}
        # 按下面的完整表达式计算或检查该状态。
        if (
            # 取值：查询时间范围。
            tr
            # 继续限定当前结果的迭代或筛选条件：and action.temporal_scope == "current_window"。
            and action.temporal_scope == "current_window"
            # 继续限定当前结果的迭代或筛选条件：and tr["start"] < window.get("window_start", env.task.start_ns)。
            and tr["start"] < window.get("window_start", env.task.start_ns)
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("current_window query crosses released window boundary")
        # 按下面的完整表达式计算或检查该状态。
        if (
            # 取值：查询时间范围。
            tr
            # 继续限定当前结果的迭代或筛选条件：and action.temporal_scope == "short_horizon"。
            and action.temporal_scope == "short_horizon"
            # 继续限定当前结果的迭代或筛选条件：and context["visible_until_exclusive"] - tr["start"]。
            and context["visible_until_exclusive"] - tr["start"]
            # 取值：交互环境.调查任务.short_horizon_ns。
            > env.task.short_horizon_ns
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("short_horizon query exceeds frozen task horizon")
        # 满足以下条件时处理该分支：拟执行工具动作.temporal_scope 等于 'case_lifetime'。
        if action.temporal_scope == "case_lifetime":
            # 满足以下条件时处理该分支：当前案件 是 空值。
            if case is None:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("case_lifetime requires focus case")
            # 满足以下条件时处理该分支：查询时间范围 且 查询时间范围['start'] 小于 当前案件['event_time_start']。
            if tr and tr["start"] < case["event_time_start"]:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("case_lifetime query precedes case evidence")
        # 将知识检索工具标记设为交互环境.工具注册表.specs[拟执行工具动作.tool_name].category 等于 'knowledge'。

    # ── 知识访问：已有观察与显式调查缺口 ──
    def _validate_knowledge(self, action, selected, cid, ids, memory, env):
        knowledge_tool = env.registry.specs[action.tool_name].category == "knowledge"
        # 满足以下条件时处理该分支：知识检索工具标记 且 动作声明的工作流阶段 不同于 'EXPLAIN' 或 拟执行工具动作.knowledge_level 等于 'none'。
        if knowledge_tool and (
            # 取值：动作声明的工作流阶段 不同于 'EXPLAIN' 或 拟执行工具动作.knowledge_level 等于 'none'。
            selected != "EXPLAIN"
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            or action.knowledge_level == "none"
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("knowledge lookup requires explicit explanation level")
        # 满足以下条件时处理该分支：不满足（知识检索工具标记） 且 拟执行工具动作.knowledge_level 不同于 'none' 且 拟执行工具动作.tool_name 不同于 'fetch_knowledge'。
        if (
            # 取值：不满足（知识检索工具标记）。
            not knowledge_tool
            # 继续限定当前结果的迭代或筛选条件：and action.knowledge_level != "none"。
            and action.knowledge_level != "none"
            # 继续限定当前结果的迭代或筛选条件：and action.tool_name != "fetch_knowledge"。
            and action.tool_name != "fetch_knowledge"
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("non-knowledge action must use knowledge_level none")
        # 知识解释动作必须具有合法调查依据与目标范围。
        if selected == "EXPLAIN":
            # 将已观察的证据引用设为拟执行工具动作.arguments中键'evidence_refs'的值或默认值的去重集合 与之取并集 拟执行工具动作.工具动作依据的去重集合 与之取交集 调查记忆.原始证据卡的键集合。
            observed = set(action.arguments.get("evidence_refs", [])) | (
                # 取值：拟执行工具动作.工具动作依据的去重集合 与之取交集 调查记忆.原始证据卡的键集合。
                set(action.basis_refs)
                # 只保留实际存在的原始证据引用。
                & memory.evidence.keys()
            )
            # 将显式知识缺口设为拟执行工具动作.arguments中键'knowledge_gap_id'的值或默认值。
            explicit_gap = action.arguments.get("knowledge_gap_id")
            # 将引用的缺口标识设为拟执行工具动作.工具动作依据的去重集合 与之取交集 调查记忆.待解缺口的键集合。
            gap_ids = set(action.basis_refs) & memory.gaps.keys()
            # 满足以下条件时处理该分支：显式知识缺口。
            if explicit_gap:
                # 纳入当前集合；目标为 引用的缺口标识。
                gap_ids.add(explicit_gap)
            # 将符合当前案件与上下文的缺口设为按以下迭代与筛选条件收集的结果。
            valid_gaps = {
                # 取值：key。
                key
                # 继续限定当前结果的迭代或筛选条件：for key in gap_ids。
                for key in gap_ids
                # 继续限定当前结果的迭代或筛选条件：if key in ids。
                if key in ids
                # 继续限定当前结果的迭代或筛选条件：and key in memory.gaps。
                and key in memory.gaps
                # 继续限定当前结果的迭代或筛选条件：and memory.gaps[key]["case_id"] == cid。
                and memory.gaps[key]["case_id"] == cid
                # 继续限定当前结果的迭代或筛选条件：and memory.gaps[key]["status"] == "open"。
                and memory.gaps[key]["status"] == "open"
            }
            # 满足以下条件时处理该分支：引用的缺口标识 减去 符合当前案件与上下文的缺口。
            if gap_ids - valid_gaps:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("knowledge gap outside context or focus case")
            # 满足以下条件时处理该分支：不满足（已观察的证据引用） 且 不满足（符合当前案件与上下文的缺口）。
            if not observed and not valid_gaps:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError(
                    # 取值：'EXPLAIN requires prior evidence or explicit knowledge gap'。
                    "EXPLAIN requires prior evidence or explicit knowledge gap"
                )
            # 满足以下条件时处理该分支：不满足（已观察的证据引用 不大于 调查记忆.原始证据卡的键集合） 或 不满足（已观察的证据引用 不大于 本轮上下文包含的记录标识）。
            if not observed <= memory.evidence.keys() or not observed <= ids:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("knowledge basis outside observed context")
        # 满足以下条件时处理该分支：拟执行工具动作.tool_name 等于 'expand_attack_relations' 且 不满足（以下条件至少一项成立）。
        if action.tool_name == "expand_attack_relations" and not any(
            # 取值：k 属于 本轮上下文包含的记录标识 且 c['attack_id'] 等于 拟执行工具动作.arguments['attack_id']。
            k in ids and c["attack_id"] == action.arguments["attack_id"]
            # 继续限定当前结果的迭代或筛选条件：for k, c in memory.knowledge.items()。
            for k, c in memory.knowledge.items()
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("knowledge expansion requires an observed ATT&CK object")
        # 满足以下条件时处理该分支：动作声明的工作流阶段 等于 'CORROBORATE' 且 不满足（以下条件至少一项成立）。

    # ── 生命周期：调查前置条件及数据时间推进 ──
    def _validate_transition(
        self, decision, action, selected, cid, ids, projected, memory, env
    ):
        if selected == "CORROBORATE" and not any(
            # 取值：h['case_id'] 等于 案件标识。
            h["case_id"] == cid
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for h in projected.hypotheses.values()
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("CORROBORATE requires a hypothesis")
        # 满足以下条件时处理该分支：拟执行工具动作.tool_name 等于 'advance_time' 且 动作声明的工作流阶段 不同于 'WAIT'。
        if action.tool_name == "advance_time" and selected != "WAIT":
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("time advance must declare WAIT")
        # 满足以下条件时处理该分支：拟执行工具动作.tool_name 等于 'compare_baseline' 且 拟执行工具动作.temporal_scope 不同于 'normal_baseline'。
        if (
            # 取值：拟执行工具动作.tool_name 等于 'compare_baseline'。
            action.tool_name == "compare_baseline"
            # 继续限定当前结果的迭代或筛选条件：and action.temporal_scope != "normal_baseline"。
            and action.temporal_scope != "normal_baseline"
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("baseline comparison must declare normal_baseline scope")
        # 满足以下条件时处理该分支：以下条件至少一项成立 且 动作声明的工作流阶段 不属于 'DECIDE'、'WAIT'。
        if decision.next_action.tool_name == "trace_provenance" and not (
            # 取值：结构化决策.focus_case_id 或 调查记忆.当前焦点案件。
            decision.focus_case_id
            # 没有本次显式焦点时沿用记忆中的焦点。
            or memory.focus
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("deep investigation requires focus case")
        # 按下面的完整表达式计算或检查该状态。
        if (
            # 取值：结构化决策.next_action.tool_name。
            decision.next_action.tool_name
            # 取值：'trace_provenance'、'get_entity_timeline'、'compare_baseline'。
            in ("trace_provenance", "get_entity_timeline", "compare_baseline")
            # 继续限定当前结果的迭代或筛选条件：and not decision.next_action.basis_refs。
            and not decision.next_action.basis_refs
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("investigation requires explicit basis")
        # 推进时间前校验案件等待状态及必要的处置条件。
        if decision.next_action.tool_name == "advance_time":
            # 允许等待未来事件的缺口；已可处理的高优先级问题必须在本次
            # 事务中明确延期或处置，才能推进数据时间。
            changed = {
                # 取值：getattr 的返回值。
                getattr(op.arguments, "case_id", None)
                # 继续限定当前结果的迭代或筛选条件：for op in decision.memory_ops。
                for op in decision.memory_ops
                # 继续限定当前结果的迭代或筛选条件：if op.op in ("defer_case", "close_case", "emit_alert")。
                if op.op in ("defer_case", "close_case", "emit_alert")
            }
            # 依次处理调查记忆.案件集合的值集合中的c。
            for c in memory.cases.values():
                # 满足以下条件时处理该分支：getattr 的返回值中键'disable_memory'的值或默认值 且 c['case_id'] 不属于 本轮上下文包含的记录标识。
                if (
                    # 取值：getattr 的返回值中键'disable_memory'的值或默认值。
                    getattr(env, "ablations", {}).get("disable_memory")
                    # 继续限定当前结果的迭代或筛选条件：and c["case_id"] not in ids。
                    and c["case_id"] not in ids
                ):
                    # 跳过当前项，继续处理下一项。
                    continue
                # 将仍待处理的问题设为按以下迭代与筛选条件收集的结果。
                pending = [
                    # 取值：g。
                    g
                    # 继续限定当前结果的迭代或筛选条件：for g in memory.gaps.values()。
                    for g in memory.gaps.values()
                    # 继续限定当前结果的迭代或筛选条件：if g["case_id"] == c["case_id"]。
                    if g["case_id"] == c["case_id"]
                    # 继续限定当前结果的迭代或筛选条件：and g["status"] == "open"。
                    and g["status"] == "open"
                    # 继续限定当前结果的迭代或筛选条件：and (。
                    and (
                        # 取值：g['wait_until'] 是 空值。
                        g["wait_until"] is None
                        # 继续限定当前结果的迭代或筛选条件：or g["wait_until"] <= env.replay.visible.event_ns。
                        or g["wait_until"] <= env.replay.visible.event_ns
                    )
                ]
                # 按下面的完整表达式计算或检查该状态。
                if (
                    # 取值：c['priority'] 不小于 8。
                    c["priority"] >= 8
                    # 继续限定当前结果的迭代或筛选条件：and c["status"] in ("open", "investigating", "ready_for_review")。
                    and c["status"] in ("open", "investigating", "ready_for_review")
                    # 继续限定当前结果的迭代或筛选条件：and pending。
                    and pending
                    # 继续限定当前结果的迭代或筛选条件：and c["case_id"] not in changed。
                    and c["case_id"] not in changed
                ):
                    # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                    raise ValueError("urgent actionable gap before time advance")
        # 返回结构化决策。


# 实现教师生成、策略评测和在线强化学习共用的调查执行循环。


# 协调上下文构建、策略决策、记忆事务和工具执行。
@dataclass
class RunState:
    """一次运行的依赖引用与最新观察；领域状态仍由 MemoryController 管理。"""

    # 环境负责数据可见范围与工具执行。
    env: object
    # 调查记忆是案件和证据的唯一状态源。
    memory: MemoryController
    # 轨迹写入器仅持久化本次执行。
    recorder: TraceRecorder
    # 记录本次运行的实际时间与资源。
    meter: ResourceMeter
    # 冻结的上下文和记忆选项。
    settings: dict
    # 续跑时已有的策略决策计数。
    initial_decisions: int
    # 最近一次工具执行产生的公开观察。
    observation: dict
    # 标识当前进程是否从检查点恢复，供耗时口径说明使用。
    resumed: bool


# 调查循环的具体实现，数据合同和运行依赖在前面分别声明。
class AgentRunner:
    """教师生成、策略测试和同策略强化学习共用的调查执行循环。"""

    # 初始化实例持有的配置和状态。
    def __init__(
        # 参数 self：由调用方传入，供下面逻辑使用。
        self,
        # 参数 env：交互环境。
        env,
        # 参数 policy：策略模型。
        policy,
        # 参数 output：策略调用返回值。
        output,
        # 参数 context_builder：由调用方传入，供下面逻辑使用。
        context_builder=None,
        # 参数 ablations：由调用方传入，供下面逻辑使用。
        ablations=None,
        # 参数 memory_lifecycle：由调用方传入，供下面逻辑使用。
        memory_lifecycle=None,
        # 显式保留历史状态以构造训练分支；默认仅保留最新状态。
        retain_checkpoints=False,
    ):
        # 将self.交互环境、self.策略模型、self.策略调用返回值设为交互环境、策略模型、策略调用返回值。
        self.env, self.policy, self.output = env, policy, output
        # 将self.builder设为context_builder 或 ContextBuilder 的返回值。
        self.builder = context_builder or ContextBuilder()
        # None 保持已有调用接口；新运行可显式关闭自动降温或配置时长。
        self.memory_lifecycle = memory_lifecycle
        # 校验存储选项，不改变调查动作和预算。
        if type(retain_checkpoints) is not bool:
            # 拒绝配置中的字符串等非布尔值。
            raise ValueError("retain_checkpoints must be boolean")
        # 保存检查点归档策略。
        self.retain_checkpoints = retain_checkpoints
        # 满足以下条件时处理该分支：memory_lifecycle 不是 空值。
        if memory_lifecycle is not None:
            # 满足以下条件时处理该分支：memory_lifecycle的去重集合 不同于 'cold_after_ns'、'archive_after_ns'。
            if set(memory_lifecycle) != {"cold_after_ns", "archive_after_ns"}:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("memory lifecycle requires both residency durations")
            # 将values设为memory_lifecycle的值集合的列表。
            values = list(memory_lifecycle.values())
            # 按下面的完整表达式计算或检查该状态。
            if not all(v is None for v in values) and (
                # 取值：以下条件至少一项成立。
                any(type(v) is not int or v <= 0 for v in values)
                # 继续限定当前结果的迭代或筛选条件：or memory_lifecycle["archive_after_ns"]。
                or memory_lifecycle["archive_after_ns"]
                # 取值：memory_lifecycle['cold_after_ns']。
                < memory_lifecycle["cold_after_ns"]
            ):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError(
                    # 取值：'memory residency durations must be ordered positive integers or both null'。
                    "memory residency durations must be ordered positive integers or both null"
                )
        # 将self.ablations设为按以下迭代与筛选条件收集的结果。
        self.ablations = {
            # 取值：name。
            name: False
            # 继续限定当前结果的迭代或筛选条件：for name in ("disable_knowledge", "disable_memory", "disable_detector")。
            for name in ("disable_knowledge", "disable_memory", "disable_detector")
        }
        # 将supplied设为ablations 或 按字段组织的记录。
        supplied = ablations or {}
        # 满足以下条件时处理该分支：supplied的去重集合 减去 self.ablations的键集合 或 以下条件至少一项成立。
        if set(supplied) - self.ablations.keys() or any(
            # 取值：v的类型 不是 bool。
            type(v) is not bool
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for v in supplied.values()
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unknown ablation settings")
        # 合并当前状态；目标为 self.ablations。
        self.ablations.update(supplied)
        # 将self.builder.disable_memory设为self.ablations['disable_memory']。
        self.builder.disable_memory = self.ablations["disable_memory"]

    # 将当前工具合同与可用能力配置给策略。
    def _configure_tools(self, env):
        # 将交互环境.工具注册表设为ToolRegistry 的返回值。
        env.registry = ToolRegistry(
            [
                # 取值：工具契约。
                spec
                # 继续限定当前结果的迭代或筛选条件：for spec in env.registry.specs.values()。
                for spec in env.registry.specs.values()
                # 继续限定当前结果的迭代或筛选条件：if not (。
                if not (
                    # 取值：self.ablations['disable_knowledge']。
                    self.ablations["disable_knowledge"]
                    # 继续限定当前结果的迭代或筛选条件：and (spec.category == "knowledge" or spec.name == "fetch_knowledge")。
                    and (spec.category == "knowledge" or spec.name == "fetch_knowledge")
                    # 继续限定当前结果的迭代或筛选条件：or self.ablations["disable_detector"]。
                    or self.ablations["disable_detector"]
                    # 继续限定当前结果的迭代或筛选条件：and spec.category == "detector"。
                    and spec.category == "detector"
                    # 继续限定当前结果的迭代或筛选条件：or self.ablations["disable_memory"]。
                    or self.ablations["disable_memory"]
                    # 继续限定当前结果的迭代或筛选条件：and spec.category == "memory_read"。
                    and spec.category == "memory_read"
                )
            ]
        )

    # 运行或恢复完整调查并记录决策轨迹与检查点。
    def run(self, task, resume=False, source_checkpoint=None):
        # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
        try:
            # 返回self._run 的返回值。
            return self._run(task, resume, source_checkpoint)
        # 无论成功或失败，都执行资源清理。
        finally:
            # 满足以下条件时处理该分支：hasattr 的返回值。
            if hasattr(self.policy, "finalize"):
                # 调用 self.policy.finalize；目标为 self.策略模型。
                self.policy.finalize()

    # 恢复或启动调查循环并保存执行结果。
    def _run(self, task, resume, source_checkpoint):
        # 初始化或恢复一次运行所需的依赖与状态。
        state = self._initialize_run(task, resume, source_checkpoint)
        # 每步完成一次上下文、模型调用、执行与检查点提交。
        while not state.env.done:
            self._step(task, state)
        # 独立生成运行摘要；GT 评价仍由另一个命令执行。
        return self._finish_run(task, state)

    # ── 初始化与恢复：公开任务、工具状态、调查记忆和运行身份 ──
    def _initialize_run(self, task, resume, source_checkpoint):
        checkpoint = Path(self.output) / "state/checkpoint.json"
        # 旧实验只在续跑入口兼容历史检查点路径。
        if resume and not checkpoint.exists():
            # 定位历史检查点。
            checkpoint = Path(self.output) / "checkpoint.json"
        # 满足以下条件时处理该分支：resume 且 不满足（checkpoint.is_file 的返回值）。
        if resume and not checkpoint.is_file():
            # 抛出 FileNotFoundError，具体失败原因保留在下面的英文消息中。
            raise FileNotFoundError("resume requires an existing checkpoint.json")
        # 满足以下条件时处理该分支：resume 且 source_checkpoint。
        if resume and source_checkpoint:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("choose resume or source_checkpoint, not both")
        # 新调查要求空轨迹，续跑通过检查点恢复。
        if not resume and any(
            (Path(self.output) / name).exists()
            # 同时识别新旧轨迹文件。
            for name in ("trace.json", "spans.jsonl")
        ):
            # 保留已有调查，避免覆盖。
            raise ValueError("run output exists; use resume")
        # 将本次运行设置设为按字段组织的记录。
        settings = {
            # 决策语义升级后不把历史检查点当作相同合同直接续接。
            "decision_schema_version": "3",
            # 字段 context_budget：记录 self.builder.输入令牌预算。
            "context_budget": self.builder.token_budget,
            # 字段 context_limits：记录 self.builder.各类记录呈现上限。
            "context_limits": self.builder.limits,
            # 字段 model_context：记录 self.builder.模型上下文元数据。
            "model_context": self.builder.model_context,
            # 字段 memory_lifecycle：记录 self.memory_lifecycle。
            "memory_lifecycle": self.memory_lifecycle,
        }
        # 满足以下条件时处理该分支：resume。
        if resume:
            # 将检查点头信息设为json.loads 的返回值。
            header = json.loads(checkpoint.read_text())
            # 满足以下条件时处理该分支：检查点头信息['policy_hash'] 不同于 self.策略模型.实际策略内容身份。
            if header["policy_hash"] != self.policy.policy_hash:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("policy changed: cannot resume rollout")
            # 满足以下条件时处理该分支：检查点头信息中键'runner_settings'的值或默认值 不同于 本次运行设置。
            if header.get("runner_settings", settings) != settings:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("resume changes context or memory settings")
            # 满足以下条件时处理该分支：检查点头信息['environment']['task'] 不同于 调查任务的结构化字段。
            if header["environment"]["task"] != task.model_dump():
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("resume task mismatch")
        # 将资源计量器设为ResourceMeter 的返回值。
        meter = ResourceMeter()
        # 将交互环境设为self.交互环境。
        env = self.env
        # 将环境公开观测设为env.reset 的返回值。
        observation = env.reset(task)
        # 将资源计量器.window_started设为交互环境.window_started_monotonic。
        meter.window_started = env.window_started_monotonic
        # 将交互环境.ablations设为self.ablations。
        env.ablations = self.ablations
        # 调用 self._configure_tools；目标为 self。
        self._configure_tools(env)
        # 将调查记忆设为MemoryController 的返回值。
        memory = MemoryController(task.run_id, task.partition)

        # 将已提交轨迹序号设为空值。
        recover_sequence = None
        # 满足以下条件时处理该分支：resume 且 checkpoint.exists 的返回值。
        if resume and checkpoint.exists():
            # 将resume_header设为json.loads 的返回值。
            resume_header = json.loads(checkpoint.read_text())
            # 满足以下条件时处理该分支：resume_header中键'ablations'的值或默认值 不同于 self.ablations。
            if resume_header.get("ablations") != self.ablations:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("resume changes ablations")
            # 满足以下条件时处理该分支：resume_header['policy_hash'] 不同于 self.策略模型.实际策略内容身份。
            if resume_header["policy_hash"] != self.policy.policy_hash:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("policy changed: cannot resume rollout")
            # 将已提交轨迹序号设为resume_header['trace_sequence']。
            recover_sequence = resume_header["trace_sequence"]
        # 将轨迹记录器设为TraceRecorder 的返回值。
        recorder = TraceRecorder(
            # 取值：self.策略调用返回值。
            self.output,
            # 取值：调查任务.运行标识。
            task.run_id,
            {
                # 取值：调查任务.resource_hashes。
                **task.resource_hashes,
                # 字段 policy：记录 self.策略模型.实际策略内容身份。
                "policy": self.policy.policy_hash,
                # 字段 ablations：记录 self.ablations的内容指纹。
                "ablations": digest(self.ablations),
            },
            # 取值：已提交轨迹序号。
            recover_sequence,
        )
        # 满足以下条件时处理该分支：resume 且 checkpoint.exists 的返回值。
        if resume and checkpoint.exists():
            # 将state设为json.loads 的返回值。
            state = json.loads(checkpoint.read_text())
            # 满足以下条件时处理该分支：state['policy_hash'] 不同于 self.策略模型.实际策略内容身份。
            if state["policy_hash"] != self.policy.policy_hash:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("policy changed: cannot reuse on-policy rollout")
            # 恢复已保存状态；目标为 交互环境。
            env.restore(state["environment"], retry_policy_error=True)
            # 恢复已保存状态；目标为 调查记忆。
            memory.restore(state["memory"])
            # 将环境公开观测设为env.observe 的返回值。
            observation = env.observe()
            # 满足以下条件时处理该分支：轨迹记录器.sequence 不同于 state['trace_sequence']。
            if recorder.sequence != state["trace_sequence"]:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("uncommitted trace tail requires explicit recovery")
        # 满足以下条件时处理该分支：轨迹记录器.sequence。
        elif recorder.sequence:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("run output exists; use resume")
        # 将续跑继承的决策数设为0。
        initial_decisions = 0
        # 从公开检查点恢复调查前缀，并保留续跑来源。
        if source_checkpoint and not resume:
            # 将来源检查点包设为load_checkpoint 的返回值。
            bundle = load_checkpoint(source_checkpoint, task.source_checkpoint_hash)
            # 将state设为来源检查点包['state']。
            state = bundle["state"]
            # 满足以下条件时处理该分支：state中键'ablations'的值或默认值 不同于 self.ablations。
            if state.get("ablations") != self.ablations:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("continuation changes ablations")
            # 满足以下条件时处理该分支：state['memory']的内容指纹 不同于 调查任务.initial_memory_hash。
            if digest(state["memory"]) != task.initial_memory_hash:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("initial memory differs from task")
            # 将环境公开观测设为env.start_from_snapshot 的返回值。
            observation = env.start_from_snapshot(state["environment"], task)
            # 将上一状态设为state['memory']的独立副本。
            prior = copy.deepcopy(state["memory"])
            # 将上一状态['run_id']设为调查任务.运行标识。
            prior["run_id"] = task.run_id
            # 将上一状态['provisional_snapshots']设为空列表。
            prior["provisional_snapshots"] = []
            # 将上一状态['alert_history']设为空列表。
            prior["alert_history"] = []
            # 续跑继承的有效告警不是新检出；带告警的来源检查点必须
            # 保留完整告警历史，供独立评价区分既有和新增检出。
            prior["alert_history"] = copy.deepcopy(state["memory"]["alert_history"])
            # 恢复已保存状态；目标为 调查记忆。
            memory.restore(prior)
            # 将续跑继承的决策数设为交互环境.决策记录。
            initial_decisions = env.decisions
            # 追加当前记录；目标为 轨迹记录器。
            recorder.append(
                # 取值：'initial_state'。
                "initial_state",
                {
                    # 字段 source_checkpoint_hash：记录 调查任务.source_checkpoint_hash。
                    "source_checkpoint_hash": task.source_checkpoint_hash,
                    # 字段 source_span_hash：记录 来源检查点包['source_span_hash']。
                    "source_span_hash": bundle["source_span_hash"],
                    # 字段 source_memory_hash：记录 state['memory']的内容指纹。
                    "source_memory_hash": digest(state["memory"]),
                    # 字段 initial_memory_hash：记录 memory.snapshot 的返回值的内容指纹。
                    "initial_memory_hash": digest(memory.snapshot()),
                    # 字段 memory：记录 memory.snapshot 的返回值。
                    "memory": memory.snapshot(),
                    # 字段 visible_until_exclusive：记录 交互环境.replay.当前数据可见上界.event_ns。
                    "visible_until_exclusive": env.replay.visible.event_ns,
                    # 字段 initial_policy_decisions：记录 续跑继承的决策数。
                    "initial_policy_decisions": initial_decisions,
                    # 字段 initial_incidents：记录 按以下迭代与筛选条件收集的结果。
                    "initial_incidents": [
                        # 取值：c['provisional_malicious_nodes']。
                        c["provisional_malicious_nodes"]
                        # 继续限定当前结果的迭代或筛选条件：for c in memory.cases.values()。
                        for c in memory.cases.values()
                        # 继续限定当前结果的迭代或筛选条件：if c["provisional_malicious_nodes"]。
                        if c["provisional_malicious_nodes"]
                        # 继续限定当前结果的迭代或筛选条件：and c["status"] not in TERMINAL_CASE_STATUSES。
                        and c["status"] not in TERMINAL_CASE_STATUSES
                    ],
                },
            )
        # 满足以下条件时处理该分支：调查任务.source_checkpoint_hash 且 不满足（resume）。
        elif task.source_checkpoint_hash and not resume:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("source checkpoint required by task")
        # 满足以下条件时处理该分支：resume。
        elif resume:
            # 将续跑继承的决策数设为resume_header中键'initial_decisions'的值或默认值。
            initial_decisions = resume_header.get("initial_decisions", 0)
        # 调用 self._configure_tools；目标为 self。
        self._configure_tools(env)
        # 将交互环境.memory_reader设为lambda cid: memory.cases[cid]。
        env.memory_reader = lambda cid: memory.cases[cid]
        # 满足以下条件时处理该分支：hasattr 的返回值。
        if hasattr(self.policy, "reset"):
            # 重置本次运行状态；目标为 self.策略模型。
            self.policy.reset(task)
        # 满足以下条件时处理该分支：resume 且 hasattr 的返回值。
        if resume and hasattr(self.policy, "restore"):
            # 满足以下条件时处理该分支：不满足（state中键'policy_state'的值或默认值）。
            if not state.get("policy_state"):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("checkpoint lacks policy sampling state")
            # 恢复已保存状态；目标为 self.策略模型。
            self.policy.restore(state["policy_state"], recorder.read())
        # 重复构建上下文、调用策略、应用记忆事务并执行工具直到结束。
        # 只保存运行依赖，不另建第二份调查记忆。
        return RunState(
            env,
            memory,
            recorder,
            meter,
            settings,
            initial_decisions,
            observation,
            resume,
        )

    # ── 单步执行：观察 → 模型提议 → 校验 → 执行 → 记录 ──
    def _step(self, task, run):
        # 明确本轮依赖；环境和记忆对象由整个运行共享。
        env, memory, recorder, meter = run.env, run.memory, run.recorder, run.meter
        # 续跑计数和配置保持冻结；观察由上一轮实际工具结果给出。
        initial_decisions, observation = (
            run.initial_decisions,
            run.observation,
        )
        started = time.perf_counter()
        # 将推进前的数据窗口设为环境公开观测中键'window'的值或默认值。
        prior_window = observation.get("window")
        # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
        try:
            # 将当前策略上下文设为self.builder.build 的返回值。
            context = self.builder.build(observation, memory, env.registry)
        # 捕获此类失败，按下面规则恢复或拒绝继续。
        except ContextBudgetExceeded:
            # 调用 env.stop；目标为 交互环境。
            env.stop("context_budget", "token")
            # 结束当前循环，不再继续本轮迭代。
            return
        # 将上下文构建秒数设为time.perf_counter 的返回值 减去 计时起点。
        context_seconds = time.perf_counter() - started
        # 满足以下条件时处理该分支：不满足（env.invocation 的返回值）。
        if not env.invocation():
            # 结束当前循环，不再继续本轮迭代。
            return
        # 将当前决策的父轨迹标识设为recorder.append 的返回值。
        parent = recorder.append(
            # 取值：'decision_start'。
            "decision_start",
            {
                # 字段 context_hash：记录 当前策略上下文['context_hash']。
                "context_hash": context["context_hash"],
                # 保存调用前上下文，API 失败时仍可检查实际输入。
                "context": context,
                # 字段 memory_version：记录 调查记忆.已提交状态版本。
                "memory_version": memory.version,
            },
        )
        # 将策略或服务响应设为空值。
        response = None
        # 将结构化决策设为空值。
        decision = None
        # 将策略调用用量设为按字段组织的记录。
        policy_meta = {}
        # 将result设为空值。
        result = None
        # 将执行阶段设为'policy'。
        stage = "policy"
        # 将策略调用计时起点设为time.perf_counter 的返回值。
        policy_started = time.perf_counter()
        # 将策略调用秒数设为空值。
        policy_seconds = None
        # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
        try:
            # 满足以下条件时处理该分支：hasattr 的返回值。
            if hasattr(self.policy, "first_corrected_decision"):
                # 将策略调用返回值设为self.策略模型.first_corrected_decision。
                output = self.policy.first_corrected_decision
                # 删除本实例的临时状态：self.policy.first_corrected_decision。
                del self.policy.first_corrected_decision
            # 其余情况使用下面的替代路径。
            else:
                # 将策略调用返回值设为self.policy.act 的返回值。
                output = self.policy.act(context, env.registry.descriptors())
            # 将策略调用秒数设为time.perf_counter 的返回值 减去 策略调用计时起点。
            policy_seconds = time.perf_counter() - policy_started
            # 将策略或服务响应设为条件成立时取 策略调用返回值['decision']，否则取 策略调用返回值。
            response = (
                # 取值：策略调用返回值['decision']。
                output["decision"]
                # 继续限定当前结果的迭代或筛选条件：if isinstance(output, dict) and "decision" in output。
                if isinstance(output, dict) and "decision" in output
                # 取值：策略调用返回值。
                else output
            )
            # 将策略调用用量设为条件成立时取 策略调用返回值中键'usage'的值或默认值，否则取 按字段组织的记录。
            policy_meta = (
                # 取值：条件成立时取 策略调用返回值中键'usage'的值或默认值，否则取 按字段组织的记录。
                output.get("usage", {})
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                if isinstance(output, dict)
                # 未提供结构化记录时使用空映射。
                else {}
            )
            # 把 策略调用用量中键'input_tokens'的值或默认值 累计到 交互环境.input_tokens。
            env.input_tokens += policy_meta.get("input_tokens", 0)
            # 追加当前记录；目标为 轨迹记录器。
            recorder.append(
                # 取值：'llm'。
                "llm",
                {
                    # 字段 response：记录 策略或服务响应。
                    "response": response,
                    # 引用本轮 decision_start 中唯一保存的完整输入。
                    "context_ref": parent,
                    # 字段 usage：记录 策略调用用量。
                    "usage": policy_meta,
                    # 字段 provider_metadata：记录 条件成立时取 策略调用返回值中键'provider_metadata'的值或默认值，否则取 空值。
                    "provider_metadata": (
                        # 取值：策略调用返回值中键'provider_metadata'的值或默认值。
                        output.get("provider_metadata")
                        # 继续限定当前结果的迭代或筛选条件：if isinstance(output, dict)。
                        if isinstance(output, dict)
                        # 取值：空值。
                        else None
                    ),
                    # 字段 token_trace：记录 条件成立时取 策略调用返回值中键'token_trace'的值或默认值，否则取 空值。
                    "token_trace": (
                        # 取值：策略调用返回值中键'token_trace'的值或默认值。
                        output.get("token_trace")
                        # 继续限定当前结果的迭代或筛选条件：if isinstance(output, dict)。
                        if isinstance(output, dict)
                        # 取值：空值。
                        else None
                    ),
                },
                # 取值：当前决策的父轨迹标识。
                parent,
            )
            # 满足以下条件时处理该分支：交互环境.input_tokens 不小于 调查任务.budgets.max_input_tokens。
            if env.input_tokens >= task.budgets.max_input_tokens:
                # 调用 env.stop；目标为 交互环境。
                env.stop("token_budget", "token")
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("input token budget exceeded")
            # 将执行阶段设为'validation'。
            stage = "validation"
            # 将结构化决策设为ActionValidator().validate 的返回值。
            decision = ActionValidator().validate(response, context, memory, env)
            # 将执行阶段设为'memory'。
            stage = "memory"
            # 将上一状态设为调查记忆.已提交状态版本。
            prior = memory.version
            # 提交本次记忆事务；目标为 调查记忆。
            memory.transaction(
                # 取值：结构化决策.memory_ops。
                decision.memory_ops,
                # 取值：交互环境。
                env,
                # 取值：当前策略上下文['included_record_ids']的去重集合。
                set(context["included_record_ids"]),
                # 取值：结构化决策.决策标识。
                decision.decision_id,
                # 取值：交互环境.决策记录 减去 续跑继承的决策数 减去 1。
                env.decisions - initial_decisions - 1,
            )
            # 追加当前记录；目标为 轨迹记录器。
            recorder.append(
                # 取值：'memory_transaction'。
                "memory_transaction",
                {
                    # 字段 before：记录 上一状态。
                    "before": prior,
                    # 字段 after：记录 调查记忆.已提交状态版本。
                    "after": memory.version,
                    # 字段 operations：记录 按以下迭代与筛选条件收集的结果。
                    "operations": [o.model_dump() for o in decision.memory_ops],
                    # 字段 provisional：记录 条件成立时取 调查记忆.临时攻击判断快照[-1]，否则取 空值。
                    "provisional": (
                        # 取值：调查记忆.临时攻击判断快照[-1]。
                        memory.provisional_snapshots[-1]
                        # 继续限定当前结果的迭代或筛选条件：if decision.memory_ops。
                        if decision.memory_ops
                        # 取值：空值。
                        else None
                    ),
                },
                # 取值：当前决策的父轨迹标识。
                parent,
            )
            # 将执行阶段设为'tool'。
            stage = "tool"
            # 将环境公开观测设为env.step 的返回值。
            observation = env.step(decision.next_action)
            # 将result设为交互环境.last_result。
            result = env.last_result
            # 满足以下条件时处理该分支：result.status 等于 'tool_error'。
            if result.status == "tool_error":
                # 调用 env.stop；目标为 交互环境。
                env.stop("tool_error")
            # 满足以下条件时处理该分支：结构化决策.focus_case_id 且 调查记忆.当前焦点案件 不同于 结构化决策.focus_case_id。
            if decision.focus_case_id and memory.focus != decision.focus_case_id:
                # 将调查记忆.当前焦点案件设为结构化决策.focus_case_id。
                memory.focus = decision.focus_case_id
                # 把 1 累计到 调查记忆.已提交状态版本。
                memory.version += 1
        # 捕获此类失败，按下面规则恢复或拒绝继续。
        except Exception as exc:
            # 只把决策合同错误交回策略纠正。服务/代码故障立即停止，
            # 不反复消耗 API，也不把上一轮工具结果记成新观察。
            if stage == "validation" and isinstance(
                # 取值：exc。
                exc,
                # 只有动作契约错误才交回策略尝试纠正。
                (ValueError, ToolValidationError),
            ):
                # 将校验失败的原始动作设为条件成立时取 策略或服务响应中键'next_action'的值或默认值，否则取 空值。
                intended = (
                    # 取值：策略或服务响应中键'next_action'的值或默认值。
                    response.get("next_action")
                    # 继续限定当前结果的迭代或筛选条件：if isinstance(response, dict)。
                    if isinstance(response, dict)
                    # 取值：空值。
                    else None
                )
                # 将环境公开观测设为env.reject 的返回值。
                observation = env.reject(intended, public_validation_error(exc))
                # 将result设为交互环境.last_result。
                result = env.last_result
                # 追加当前记录；目标为 轨迹记录器。
                recorder.append(
                    # 取值：'validation_error'。
                    "validation_error",
                    {
                        # 字段 error_type：记录 exc的类型.__name__。
                        "error_type": type(exc).__name__,
                        # 字段 error：记录 public_validation_error 的返回值。
                        "error": public_validation_error(exc),
                    },
                    # 取值：当前决策的父轨迹标识。
                    parent,
                )
            # 其余情况使用下面的替代路径。
            else:
                # 满足以下条件时处理该分支：不满足（交互环境.done）。
                if not env.done:
                    # 调用 env.stop；目标为 交互环境。
                    env.stop(
                        # 取值：条件成立时取 'policy_error'，否则取 'runtime_error'。
                        "policy_error"
                        # 继续限定当前分支或筛选项，条件以本行表达式为准。
                        if stage == "policy"
                        # 其他执行阶段的故障归为运行时失败。
                        else "runtime_error"
                    )
                # 将环境公开观测设为env.observe 的返回值。
                observation = env.observe()
                # 错误文本可能包含 URL/凭据/SQL；轨迹只记录阶段和类型。
                recorder.append(
                    # 取值：'execution_error'。
                    "execution_error",
                    {
                        # 字段 stage：记录 执行阶段。
                        "stage": stage,
                        # 字段 error_type：记录 exc的类型.__name__。
                        "error_type": type(exc).__name__,
                        # HTTP 状态码可区分鉴权、限流和服务故障；其他异常不添加此字段。
                        **(
                            # 仅保留标准 HTTP 错误的数值状态，不复制任意异常属性。
                            {"http_status": exc.code}
                            # 通过类型和范围限制，避免异常载荷进入公开轨迹。
                            if isinstance(exc, HTTPError)
                            # 状态码必须是整数，不能携带自由文本。
                            and isinstance(exc.code, int)
                            # 仅接受 HTTP 标准状态码范围。
                            and 100 <= exc.code <= 599
                            # 非 HTTP 异常沿用原有阶段和类型记录。
                            else {}
                        ),
                    },
                    # 取值：当前决策的父轨迹标识。
                    parent,
                )
        # 满足以下条件时处理该分支：策略调用秒数 是 空值。
        if policy_seconds is None:
            # 将策略调用秒数设为time.perf_counter 的返回值 减去 策略调用计时起点。
            policy_seconds = time.perf_counter() - policy_started
        # 满足以下条件时处理该分支：result。
        # 工具观测只通过统一入口进入调查记忆。
        self._ingest_result(run, result, parent)
        # 查询历史由记忆模块保存，供下一轮上下文检索。
        memory.record_query(
            decision, result, context, env.observe()["visible_until_exclusive"]
        )
        # 将record设为按字段组织的记录。
        record = {
            # 引用本轮 decision_start 中唯一保存的完整输入。
            "context_ref": parent,
            # 字段 decision：记录 条件成立时取 结构化决策的结构化字段，否则取 策略或服务响应。
            "decision": decision.model_dump() if decision else response,
            # 字段 result：记录 条件成立时取 result的结构化字段，否则取 空值。
            "result": result.model_dump() if result else None,
            # 字段 memory_version：记录 调查记忆.已提交状态版本。
            "memory_version": memory.version,
            # 字段 memory_hash：记录 memory.snapshot 的返回值的内容指纹。
            "memory_hash": digest(memory.snapshot()),
            # 字段 usage：记录 策略调用用量。
            "usage": policy_meta,
            # 字段 elapsed_seconds：记录 time.perf_counter 的返回值 减去 计时起点。
            "elapsed_seconds": time.perf_counter() - started,
            # 字段 context_seconds：记录 上下文构建秒数。
            "context_seconds": context_seconds,
            # 字段 policy_seconds：记录 策略调用秒数。
            "policy_seconds": policy_seconds,
        }
        # 调用 meter.decision；目标为 资源计量器。
        meter.decision(record["elapsed_seconds"], policy_meta)
        # 满足以下条件时处理该分支：result 且 result.tool_name 等于 'advance_time' 且 result.status 等于 'ok'。
        if result and result.tool_name == "advance_time" and result.status == "ok":
            # 将推进后的数据窗口设为环境公开观测中键'window'的值或默认值。
            next_window = observation.get("window")
            # 满足以下条件时处理该分支：推进后的数据窗口 是 空值 或 推进前的数据窗口 是 空值 或 推进后的数据窗口['window_start'] 不同于 推进前的数据窗口['window_start']。
            if (
                # 取值：推进后的数据窗口 是 空值。
                next_window is None
                # 继续限定当前结果的迭代或筛选条件：or prior_window is None。
                or prior_window is None
                # 继续限定当前结果的迭代或筛选条件：or next_window["window_start"] != prior_window["window_start"]。
                or next_window["window_start"] != prior_window["window_start"]
            ):
                # 调用 meter.close_window；目标为 资源计量器。
                meter.close_window(env.previous_window_finished_monotonic)
                # 满足以下条件时处理该分支：推进后的数据窗口 不是 空值。
                if next_window is not None:
                    # 将资源计量器.window_started设为交互环境.window_started_monotonic。
                    meter.window_started = env.window_started_monotonic
        # 追加当前记录；目标为 轨迹记录器。
        recorder.append("decision_end", record, parent)
        # 完整决策落盘后才发布可恢复检查点。
        self._save_checkpoint(run)
        # 获取下一轮环境观测。
        observation = env.observe()
        # 下一次上下文使用本轮返回的真实观察。
        run.observation = observation

    # 观测接收：取证入库、时间推进唤醒和生命周期维护。
    def _ingest_result(self, run, result, parent):
        # 仅从当前运行接收环境、记忆与记录器。
        env, memory, recorder = run.env, run.memory, run.recorder
        if result:
            # 追加当前记录；目标为 轨迹记录器。
            recorder.append("tool", result.model_dump(), parent)
            # 接收本轮公开卡片；目标为 调查记忆。
            memory.ingest(env)
            # 满足以下条件时处理该分支：result.tool_name 等于 'advance_time' 且 result.status 等于 'ok'。
            if result.tool_name == "advance_time" and result.status == "ok":
                # 将被唤醒的案件设为条件成立时取 按字段组织的记录，否则取 memory.wake 的返回值。
                wake = {} if self.ablations["disable_memory"] else memory.wake(env)
                # 满足以下条件时处理该分支：self.memory_lifecycle 是 空值。
                if self.memory_lifecycle is None:
                    # 调用 memory.maintain_lifecycle；目标为 调查记忆。
                    memory.maintain_lifecycle(env.replay.visible.event_ns)
                # 满足以下条件时处理该分支：self.memory_lifecycle['cold_after_ns'] 不是 空值。
                elif self.memory_lifecycle["cold_after_ns"] is not None:
                    # 调用 memory.maintain_lifecycle；目标为 调查记忆。
                    memory.maintain_lifecycle(
                        # 参数 None：使用 self.memory_lifecycle。
                        env.replay.visible.event_ns,
                        # 展开本次运行已经确定的记忆驻留时长。
                        **self.memory_lifecycle,
                    )
                # 满足以下条件时处理该分支：被唤醒的案件。
                if wake:
                    # 追加当前记录；目标为 轨迹记录器。
                    recorder.append("wake", wake, parent)
            # 追加当前记录；目标为 轨迹记录器。
            recorder.append(
                # 取值：'cards'。
                "cards",
                {
                    # 字段 knowledge：记录 按以下迭代与筛选条件收集的结果。
                    "knowledge": [
                        # 取值：交互环境.知识卡[x]的结构化字段。
                        env.knowledge[x].model_dump()
                        # 继续限定当前结果的迭代或筛选条件：for x in result.knowledge_card_ids。
                        for x in result.knowledge_card_ids
                    ],
                    # 字段 evidence：记录 按以下迭代与筛选条件收集的结果。
                    "evidence": [
                        # 取值：交互环境.原始证据卡[x]的结构化字段。
                        env.evidence[x].model_dump()
                        # 继续限定当前结果的迭代或筛选条件：for x in result.evidence_card_ids。
                        for x in result.evidence_card_ids
                    ],
                    # 字段 anomalies：记录 按以下迭代与筛选条件收集的结果。
                    "anomalies": [
                        # 取值：交互环境.异常卡[x]的结构化字段。
                        env.anomalies[x].model_dump()
                        # 继续限定当前结果的迭代或筛选条件：for x in result.anomaly_card_ids。
                        for x in result.anomaly_card_ids
                    ],
                },
                # 取值：当前决策的父轨迹标识。
                parent,
            )

    # 持久化边界：当前检查点与可选历史检查点共用同一状态。
    def _save_checkpoint(self, run):
        # 检查点保存同一决策提交后的工具、记忆与策略状态。
        env, memory, recorder = run.env, run.memory, run.recorder
        # 运行身份与起始计数由初始化固定。
        settings, initial_decisions = run.settings, run.initial_decisions
        # 将state设为按字段组织的记录。
        state = {
            # 字段 policy_hash：记录 self.策略模型.实际策略内容身份。
            "policy_hash": self.policy.policy_hash,
            # 字段 runner_settings：记录 本次运行设置。
            "runner_settings": settings,
            # 字段 ablations：记录 self.ablations。
            "ablations": self.ablations,
            # 字段 trace_sequence：记录 轨迹记录器.sequence。
            "trace_sequence": recorder.sequence,
            # 字段 environment：记录 env.snapshot 的返回值。
            "environment": env.snapshot(),
            # 字段 memory：记录 memory.snapshot 的返回值。
            "memory": memory.snapshot(),
            # 字段 visible_until_exclusive：记录 交互环境.replay.当前数据可见上界.event_ns。
            "visible_until_exclusive": env.replay.visible.event_ns,
            # 字段 initial_decisions：记录 续跑继承的决策数。
            "initial_decisions": initial_decisions,
            # 字段 policy_state：记录 条件成立时取 self.policy.snapshot 的返回值，否则取 空值。
            "policy_state": (
                # 取值：条件成立时取 self.policy.snapshot 的返回值，否则取 空值。
                self.policy.snapshot()
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                if hasattr(self.policy, "snapshot")
                # 未满足条件时明确记录缺失值。
                else None
            ),
        }
        # 测试调查只保存最新续跑点。
        recorder.write("state/checkpoint.json", state)
        # Agent-Train 的分支训练需要按状态身份访问历史检查点。
        if self.retain_checkpoints:
            # 历史训练状态集中放在 state 内，供反事实分支使用。
            recorder.write("state/checkpoints/" + digest(state)[7:] + ".json", state)

    # ── 收尾：结果摘要、时间资源与停止原因 ──
    def _finish_run(self, task, run):
        # 汇总使用同一份状态，避免重新执行工具或模型。
        env, memory, recorder, meter, settings = (
            run.env,
            run.memory,
            run.recorder,
            run.meter,
            run.settings,
        )
        # 案件和最终告警集中为一份调查摘要；完整过程保存在 trace.json。
        recorder.write(
            "investigation.json",
            {
                # 案件状态和结论。
                "cases": memory.cases,
                # 当前有效告警。
                "alerts": memory.active_alerts(),
                # 告警版本历史用于独立 TTD 和撤回评价。
                "alert_history": memory.alert_history,
            },
        )
        # 写入当前产物；目标为 轨迹记录器。
        recorder.write(
            # 运行身份与终止原因。
            "run.json",
            {
                # 字段 task：记录 调查任务的结构化字段。
                "task": task.model_dump(),
                # 字段 policy_hash：记录 self.策略模型.实际策略内容身份。
                "policy_hash": self.policy.policy_hash,
                # 字段 runner_settings：记录 本次运行设置。
                "runner_settings": settings,
                # 字段 ablations：记录 self.ablations。
                "ablations": self.ablations,
                # 字段 tool_registry_hash：记录 交互环境.工具注册表.hash。
                "tool_registry_hash": env.registry.hash,
                # 字段 done：记录 交互环境.done。
                "done": env.done,
                # 字段 status：记录 条件成立时取 'failed'，否则取 条件成立时取 'completed'，否则取 'stopped'。
                "status": (
                    # 取值：'failed'。
                    "failed"
                    # 继续限定当前结果的迭代或筛选条件：if env.reason in {"policy_error", "runtime_error", "tool_error"}。
                    if env.reason in {"policy_error", "runtime_error", "tool_error"}
                    # 取值：条件成立时取 'completed'，否则取 'stopped'。
                    else "completed" if env.reason == "stream_exhausted" else "stopped"
                ),
                # 字段 termination_reason：记录 交互环境.reason。
                "termination_reason": env.reason,
                # 字段 production_data：记录 交互环境.适配器.production。
                "production_data": env.adapter.production,
                # 字段 execution_profile：记录 交互环境.detector_window_timings[-1]['profile']。
                "execution_profile": env.detector_window_timings[-1]["profile"],
                # 字段 warm_cached：记录 交互环境.detector_window_timings[-1]['warm_cached']。
                "warm_cached": env.detector_window_timings[-1]["warm_cached"],
                # 字段 hardware_profile：记录 交互环境.detector_window_timings[-1]中键'hardware_profile'的值或默认值。
                "hardware_profile": env.detector_window_timings[-1].get(
                    # 取值：'hardware_profile'。
                    "hardware_profile",
                    {},
                ),
                # 字段 concurrency_profile：记录 交互环境.detector_window_timings[-1]中键'concurrency_profile'的值或默认值。
                "concurrency_profile": env.detector_window_timings[-1].get(
                    # 取值：'concurrency_profile'。
                    "concurrency_profile",
                    {},
                ),
            },
        )
        # API 实际用量集中进 metrics，不另写 token/cost/tool 文件。
        token_usage = {
            # 累计实际输入 token。
            "input_tokens": env.input_tokens,
            # 汇总已记录的 API 输出 token。
            "output_tokens": sum(
                r["payload"].get("usage", {}).get("output_tokens", 0)
                for r in recorder.read()
                if r["kind"] == "llm"
            ),
            # 汇总已记录的缓存命中 token。
            "cached_input_tokens": sum(
                r["payload"].get("usage", {}).get("cached_input_tokens", 0)
                for r in recorder.read()
                if r["kind"] == "llm"
            ),
        }
        # 调用 meter.close_window；目标为 资源计量器。
        meter.close_window()
        # 将原始时间与资源记录设为meter.report 的返回值。
        telemetry = meter.report()
        # 将state设为env.snapshot 的返回值。
        state = env.snapshot()
        # 将counters设为state['counters']。
        counters = state["counters"]
        # 将按工具类型分组的计数设为counters['categories']。
        categories = counters["categories"]
        # 合并当前状态；目标为 原始时间与资源记录。
        telemetry.update(
            # 参数 policy_decisions：使用 交互环境.决策记录。
            policy_decisions=env.decisions,
            # 参数 tool_calls_attempted：使用 交互环境.调用轨迹。
            tool_calls_attempted=env.calls,
            # 参数 tool_calls_successful：使用 counters['successful']。
            tool_calls_successful=counters["successful"],
            # 参数 tool_calls_failed_or_invalid：使用 counters['failed']。
            tool_calls_failed_or_invalid=counters["failed"],
            # 参数 analytical_tool_calls：使用 按工具类型分组的计数['detector'] 加上 按工具类型分组的计数['provenance'] 加上 按工具类型分组的计数['knowledge']。
            analytical_tool_calls=categories["detector"]
            # 取值：按工具类型分组的计数['provenance']。
            + categories["provenance"]
            # 取值：按工具类型分组的计数['knowledge']。
            + categories["knowledge"],
            # 参数 knowledge_retrieval_calls：使用 按工具类型分组的计数['knowledge']。
            knowledge_retrieval_calls=categories["knowledge"],
            # 参数 memory_retrieval_calls：使用 按工具类型分组的计数['memory_read']。
            memory_retrieval_calls=categories["memory_read"],
            # 参数 memory_write_operations：使用 按以下迭代与筛选条件收集的结果的总和。
            memory_write_operations=sum(
                # 取值：s['payload']['operations']的数量。
                len(s["payload"]["operations"])
                # 继续限定当前结果的迭代或筛选条件：for s in recorder.read()。
                for s in recorder.read()
                # 继续限定当前结果的迭代或筛选条件：if s["kind"] == "memory_transaction"。
                if s["kind"] == "memory_transaction"
            ),
            # 参数 control_actions：使用 按工具类型分组的计数['control']。
            control_actions=categories["control"],
            # 参数 detector_tool_calls：使用 按工具类型分组的计数['detector']。
            detector_tool_calls=categories["detector"],
            # 参数 provenance_tool_calls：使用 按工具类型分组的计数['provenance']。
            provenance_tool_calls=categories["provenance"],
            # 参数 unique_nodes_retrieved：使用 交互环境.observed_nodes的数量。
            unique_nodes_retrieved=len(env.observed_nodes),
            # 参数 unique_edges_retrieved：使用 交互环境.observed_edges的数量。
            unique_edges_retrieved=len(env.observed_edges),
            # 参数 released_unique_nodes：使用 state['released_unique_nodes']。
            released_unique_nodes=state["released_unique_nodes"],
            # 参数 released_unique_edges：使用 state['released_unique_edges']。
            released_unique_edges=state["released_unique_edges"],
            # 参数 tool_output_bytes：使用 counters['output_bytes']。
            tool_output_bytes=counters["output_bytes"],
            # 参数 input_tokens：使用 交互环境.input_tokens。
            input_tokens=env.input_tokens,
            # 参数 successful_empty_query_calls：使用 counters['empty_queries']。
            successful_empty_query_calls=counters["empty_queries"],
            # 参数 successful_query_calls：使用 counters['successful_queries']。
            successful_query_calls=counters["successful_queries"],
            # 参数 budget_exhaustion：使用 counters['exhaustion']。
            budget_exhaustion=counters["exhaustion"],
            # 参数 replayed_span_seconds：使用 交互环境.replay.当前数据可见上界.event_ns 减去 调查任务.start_ns 除以 1000000000.0。
            replayed_span_seconds=(env.replay.visible.event_ns - task.start_ns) / 1e9,
            # 参数 execution_profile：使用 state['detector_window_timings'][-1]['profile']。
            execution_profile=state["detector_window_timings"][-1]["profile"],
            # 参数 warm_cached：使用 state['detector_window_timings'][-1]['warm_cached']。
            warm_cached=state["detector_window_timings"][-1]["warm_cached"],
            # 参数 hardware_profile：使用 state['detector_window_timings'][-1]中键'hardware_profile'的值或默认值。
            hardware_profile=state["detector_window_timings"][-1].get(
                # 取值：'hardware_profile'。
                "hardware_profile",
                {},
            ),
            # 参数 concurrency_profile：使用 state['detector_window_timings'][-1]中键'concurrency_profile'的值或默认值。
            concurrency_profile=state["detector_window_timings"][-1].get(
                # 取值：'concurrency_profile'。
                "concurrency_profile",
                {},
            ),
            # 参数 detector_window_timings：使用 state['detector_window_timings']。
            detector_window_timings=state["detector_window_timings"],
            # 参数 training_diagnostic：使用 state['detector_window_timings'][-1]中键'training_diagnostic'的值或默认值。
            training_diagnostic=state["detector_window_timings"][-1].get(
                # 取值：'training_diagnostic'。
                "training_diagnostic",
                # 缺失的诊断标志按未启用处理。
                False,
            ),
            # 参数 context_seconds：上下文构建秒数。
            context_seconds=[
                # 取值：s['payload']['context_seconds']。
                s["payload"]["context_seconds"]
                # 继续限定当前结果的迭代或筛选条件：for s in recorder.read()。
                for s in recorder.read()
                # 继续限定当前结果的迭代或筛选条件：if s["kind"] == "decision_end" and "context_seconds" in s["payload"]。
                if s["kind"] == "decision_end" and "context_seconds" in s["payload"]
            ],
            # 参数 policy_seconds：策略调用秒数。
            policy_seconds=[
                # 取值：s['payload']['policy_seconds']。
                s["payload"]["policy_seconds"]
                # 继续限定当前结果的迭代或筛选条件：for s in recorder.read()。
                for s in recorder.read()
                # 继续限定当前结果的迭代或筛选条件：if s["kind"] == "decision_end" and "policy_seconds" in s["payload"]。
                if s["kind"] == "decision_end" and "policy_seconds" in s["payload"]
            ],
            # 参数 tool_timings：使用 按以下迭代与筛选条件收集的结果。
            tool_timings=[
                {
                    # 字段 tool：记录 s['payload']['tool_name']。
                    "tool": s["payload"]["tool_name"],
                    # 字段 seconds：记录 s['payload']['usage']['latency_ms'] 除以 1000。
                    "seconds": s["payload"]["usage"]["latency_ms"] / 1000,
                }
                # 继续限定当前结果的迭代或筛选条件：for s in recorder.read()。
                for s in recorder.read()
                # 继续限定当前结果的迭代或筛选条件：if s["kind"] == "tool" and "latency_ms" in s["payload"]["usage"]。
                if s["kind"] == "tool" and "latency_ms" in s["payload"]["usage"]
            ],
            # 参数 measurement_scope：使用 条件成立时取 'current_process_segment'，否则取 'full_run'。
            measurement_scope="current_process_segment" if run.resumed else "full_run",
        )
        # 合并当前状态；目标为 原始时间与资源记录。
        telemetry.update(token_usage)
        # 原始运行计量独立于 GT，评价命令随后补充同一份 metrics。
        recorder.write(
            "metrics.json",
            {
                # 保存时间、资源和实际 token 用量。
                "runtime": telemetry,
                # 保存工具分类计数。
                "tools": counters,
                # 未配置计价时保留未知值。
                "api_cost_usd": None,
                # 标明费用不可计算的原因。
                "cost_note": "Provider billing rates are not configured.",
                # 独立 GT 评价尚未执行。
                "evaluation_status": "pending",
            },
        )
        # 将self.调查记忆、self.轨迹记录器设为调查记忆、轨迹记录器。
        self.memory, self.recorder = memory, recorder
        # 返回按字段组织的记录。
        return {
            # 字段 alerts：记录 memory.active_alerts 的返回值。
            "alerts": memory.active_alerts(),
            # 字段 history：记录 调查记忆.告警生命周期历史。
            "history": memory.alert_history,
            # 字段 memory：记录 memory.snapshot 的返回值。
            "memory": memory.snapshot(),
            # 字段 environment：记录 env.snapshot 的返回值。
            "environment": env.snapshot(),
            # 字段 spans：记录 recorder.read 的返回值。
            "spans": recorder.read(),
        }
