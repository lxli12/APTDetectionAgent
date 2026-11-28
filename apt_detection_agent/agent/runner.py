"""驱动调查生命周期，并按窗口成功动作和拒绝次数控制提交。"""

from dataclasses import asdict, dataclass
import logging

from apt_detection_agent.agent.interface import Agent


class AgentRunner:
    """通过统一 Agent 接口执行完整任务并负责资源清理。"""

    def __init__(self, agent: Agent):
        """绑定已完成组件装配的 Agent。"""
        self.agent = agent

    def run(self, task, resume=False, source_checkpoint=None):
        """从初始化持续执行单步到结束，异常时清理并保留原始失败。"""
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
                logging.getLogger(__name__).exception("Agent cleanup failed")
            raise
        else:
            self.agent.close()
            return reports


@dataclass
class LoopControl:
    """记录当前窗口的成功动作、纠错次数及提交阶段。"""

    window_end_ns: int | None = None
    window_action_count: int = 0
    consecutive_rejection_count: int = 0
    submission_reason: str | None = None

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

    def begin_submission(self):
        """进入模型主动请求的窗口提交阶段。"""
        if self.submission_reason is None:
            self.submission_reason = "agent_requested"
            self._reset_rejections()

    def record_rejection(self):
        """登记一次需要模型修正的拒绝。"""
        self.consecutive_rejection_count += 1

    def record_success(self, decision):
        """清空拒绝计数，调查动作计入本窗限额。"""
        self._reset_rejections()
        if decision.action.tool_name != "advance_time":
            self.window_action_count += 1

    def snapshot(self):
        """导出可恢复的窗口控制状态。"""
        return asdict(self)

    def observation(self, budgets):
        """返回本窗剩余动作数及必要的提交原因。"""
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

    def _reset_rejections(self):
        """重置当前纠错周期的连续拒绝计数。"""
        self.consecutive_rejection_count = 0
