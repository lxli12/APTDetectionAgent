"""Episode 生命周期驱动与窗口成功动作限额；两者保持独立类。"""

# 模块关系：AgentRunner 管理整次运行的开始、重复 step 与清理；LoopControl 管理单窗成功动作和连续拒绝，结束提交与普通调查共用一个失败上限配置。

from dataclasses import asdict, dataclass
import logging

from apt_agent.interfaces import Agent


# 类型职责：整次 Episode 的生命周期驱动器，业务单步委托 Agent。
class AgentRunner:
    # 用途：初始化 AgentRunner 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：agent：待运行的 Agent 实例或其配置。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, agent: Agent):
        self.agent = agent

    # 用途：初始化 Agent，反复调用 step 到终止，再汇总结果；成功和异常路径均关闭资源。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       resume：是否在同一输出目录从已提交检查点恢复；默认 False。
    #       source_checkpoint：独立续跑所引用的已验证来源检查点；默认 None。
    # 返回：Agent.finish 的结果；执行异常向上抛出，清理失败不覆盖首个异常。
    def run(self, task, resume=False, source_checkpoint=None):
        try:
            self.agent.reset(task, resume=resume, source_checkpoint=source_checkpoint)
            while True:
                result = self.agent.step()
                if result.done:
                    reports = self.agent.finish()
                    break
        except BaseException:
            # 清理失败单独记录，原始执行异常仍向调用方传播。
            try:
                self.agent.close()
            except BaseException:
                logging.getLogger("apt_agent.loop").exception("Agent cleanup failed")
            raise
        else:
            self.agent.close()
            return reports


# 类型职责：单窗成功动作、连续拒绝及提交原因；计数由实际执行结果驱动。
@dataclass
class LoopControl:
    # 字段：window_end_ns — 窗口或任务右端，UTC 整数纳秒且不包含该时刻。
    window_end_ns: int | None = None
    # 字段：window_action_count — 本窗口成功普通动作数，不计失败及 advance_time。
    window_action_count: int = 0
    # 字段：consecutive_rejection_count — 当前纠错周期连续失败次数；成功动作清零。
    consecutive_rejection_count: int = 0
    # 字段：submission_reason — 进入窗口结束提交的原因；None 表示普通调查。
    submission_reason: str | None = None

    # 输入：window_end_ns：当前公开窗口右端，变化时重新计数。
    #       budgets：统一的运行额度与窗口／连续拒绝上限。
    # 返回：通常为 None；结束提交也耗尽连续拒绝额度时返回自动推进请求，reason 为 window_submission_failed。
    # 状态：更新实例字段 window_end_ns, window_action_count, submission_reason。
    def route(self, window_end_ns, budgets):
        """每窗累计成功动作；结束提交只有一个有界纠错周期。"""
        if self.window_end_ns != window_end_ns:
            self.window_end_ns = window_end_ns
            self.window_action_count = 0
            self.submission_reason = None
            self._reset_rejections()
        exhausted = (
            self.consecutive_rejection_count >= budgets.consecutive_rejection_limit
        )
        if self.submission_reason:
            return (
                {"reason": "window_submission_failed", "action": "advance_window"}
                if exhausted
                else None
            )
        if exhausted or self.window_action_count >= budgets.window_action_limit:
            self.submission_reason = (
                "correction_limit" if exhausted else "window_action_limit"
            )
            self._reset_rejections()
        return None

    # 用途：仅清零连续拒绝次数；成功动作计数和当前窗口保持不变。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 consecutive_rejection_count。
    def _reset_rejections(self):
        self.consecutive_rejection_count = 0

    # 用途：首次进入窗口提交时记录进入原因并重置该提交周期的拒绝计数。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 submission_reason。
    def begin_submission(self):
        if self.submission_reason is None:
            self.submission_reason = "agent_requested"
            self._reset_rejections()

    # 用途：将本次格式或动作拒绝计入统一的连续失败计数。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 consecutive_rejection_count。
    def record_rejection(self):
        self.consecutive_rejection_count += 1

    # 用途：成功后清零连续拒绝；非 advance_time 动作才占用普通动作额度。
    # 输入：decision：已解析的动作信封或当前待校验的模型决策。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 window_action_count。
    def record_success(self, decision):
        self._reset_rejections()
        if decision.action.tool_name != "advance_time":
            self.window_action_count += 1

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：四个控制字段的字典，可传给 LoopControl(**state) 恢复。
    def snapshot(self):
        return asdict(self)

    # 用途：输出剩余普通动作数及是否必须提交，供 ContextBuilder 实际呈现给模型。
    # 输入：budgets：统一的运行额度与窗口／连续拒绝上限。
    # 返回：window_actions_remaining，及进入结束提交时的 submission_required 原因。
    def observation(self, budgets):
        return {
            "window_actions_remaining": max(
                0, budgets.window_action_limit - self.window_action_count
            ),
            **(
                {"submission_required": self.submission_reason}
                if self.submission_reason
                else {}
            ),
        }
