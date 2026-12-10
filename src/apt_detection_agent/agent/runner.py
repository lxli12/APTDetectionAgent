"""驱动调查生命周期，并在连续失败后提醒重新核对工具合同。"""

from dataclasses import asdict, dataclass
import logging

from apt_detection_agent.agent.interface import Agent
from apt_detection_agent.utils.storage import canonical, digest


class AgentRunner:
    """通过统一 Agent 接口执行完整任务并负责资源清理。"""

    def __init__(self, agent: Agent):
        """绑定已完成组件装配的 Agent。"""
        self.agent = agent

    def run(self, task):
        """从初始化持续执行单步到结束，异常时清理并保留原始失败。"""
        try:
            self.agent.reset(task)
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
    """保存当前窗口的连续失败或无进展复读计数，用于纠错提醒和历史压缩。"""

    window_end_ns: int | None = None
    consecutive_rejection_count: int = 0
    last_rejection_signature: str | None = None
    last_rejected_tool: str | None = None
    identical_rejection_count: int = 0
    same_tool_rejection_count: int = 0

    def route(self, window_end_ns):
        """进入新窗口时重置失败与复读计数，不自动提交或推进窗口。"""
        if self.window_end_ns != window_end_ns:
            self.window_end_ns = window_end_ns
            self.consecutive_rejection_count = 0
            self.last_rejection_signature = None
            self.last_rejected_tool = None
            self.identical_rejection_count = 0
            self.same_tool_rejection_count = 0

    def record_rejection(self, tool_name=None, signature=None):
        """登记一次需要模型修正的失败，并区分完全相同失败动作的连续复读与同工具连续失败。"""
        self.consecutive_rejection_count += 1
        if tool_name is not None and tool_name == self.last_rejected_tool:
            self.same_tool_rejection_count += 1
        elif tool_name is not None:
            self.same_tool_rejection_count = 1
        else:
            self.same_tool_rejection_count = 0
        if signature is not None and signature == self.last_rejection_signature:
            self.identical_rejection_count += 1
        elif signature is not None:
            self.last_rejection_signature = signature
            self.last_rejected_tool = tool_name
            self.identical_rejection_count = 1
        else:
            self.last_rejection_signature = None
            self.last_rejected_tool = tool_name
            self.identical_rejection_count = 0

    def record_success(self):
        """成功执行后清空连续失败与复读计数。"""
        self.consecutive_rejection_count = 0
        self.last_rejection_signature = None
        self.last_rejected_tool = None
        self.identical_rejection_count = 0
        self.same_tool_rejection_count = 0

    def record_result(self, action, result):
        """按实际工具反馈区分正常进展、复用旧结果和执行失败。"""
        code = (result.feedback or {}).get("code")
        if result.status in {"invalid", "not_ready"} or code == "RESULT_REUSED":
            signature = digest([action.tool_name, canonical(action.arguments), code])
            self.record_rejection(action.tool_name, signature)
        elif result.status == "ok":
            selection = result.payload.get("selection", {})
            if selection.get("selection_complete") is False and selection.get("feedback"):
                self.record_rejection()
            else:
                self.record_success()

    def should_compact_after_rejection(self, budgets):
        """同动作或同工具连续失败首次达到提醒阈值时触发纠错压缩。"""
        return max(self.identical_rejection_count, self.same_tool_rejection_count) == budgets.consecutive_rejection_reminder_interval

    def snapshot(self):
        """导出运行报告使用的当前窗口和连续失败计数。"""
        return asdict(self)

    def observation(self, budgets):
        """达到提醒或复读阈值后要求核对合同并切换动作，不强制推进窗口。"""
        result = {"consecutive_rejections": self.consecutive_rejection_count}
        if self.identical_rejection_count > 1:
            result["identical_rejections"] = self.identical_rejection_count
        if self.same_tool_rejection_count > 1:
            result["same_tool_rejections"] = self.same_tool_rejection_count
        if self.consecutive_rejection_count >= budgets.consecutive_rejection_reminder_interval:
            result["correction_reminder"] = (
                "Repeated actions failed or returned no new results. Before retrying, read the complete description and JSON parameter schema "
                "of the intended tool in the supplied tools, including operation-specific requirements, and compare them "
                "with the latest feedback. Correct the request or choose another available tool/action. "
                "This reminder does not require calling 'advance_time' or abandoning the investigation."
            )
        return result
