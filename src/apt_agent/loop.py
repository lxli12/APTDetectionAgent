"""Episode 生命周期驱动与窗口成功动作限额；两者保持独立类。"""

from dataclasses import asdict, dataclass
import logging

from apt_agent.interfaces import Agent


class AgentRunner:
    def __init__(self, agent: Agent):
        self.agent = agent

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


@dataclass
class LoopControl:
    window_end_ns: int | None = None
    window_action_count: int = 0
    consecutive_rejection_count: int = 0
    format_rejection_count: int = 0
    submission_reason: str | None = None

    def route(self, window_end_ns, budgets):
        """每窗累计成功动作；结束提交只有一个有界纠错周期。"""
        if self.window_end_ns != window_end_ns:
            self.window_end_ns = window_end_ns
            self.window_action_count = 0
            self.submission_reason = None
            self._reset_rejections()
        exhausted = (
            self.format_rejection_count > budgets.format_repair_attempts
            or self.consecutive_rejection_count >= budgets.consecutive_rejection_limit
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

    def _reset_rejections(self):
        self.consecutive_rejection_count = self.format_rejection_count = 0

    def begin_submission(self):
        if self.submission_reason is None:
            self.submission_reason = "agent_requested"
            self._reset_rejections()

    def record_rejection(self, format_error=False):
        self.consecutive_rejection_count += 1
        if format_error:
            self.format_rejection_count += 1
        else:
            self.format_rejection_count = 0

    def record_success(self, decision):
        self._reset_rejections()
        if decision.next_action.tool_name != "advance_time":
            self.window_action_count += 1

    def snapshot(self):
        return asdict(self)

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
