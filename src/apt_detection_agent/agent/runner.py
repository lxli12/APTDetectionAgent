"""驱动调查生命周期，并在连续失败后提醒重新核对工具合同。"""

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
    """保存当前窗口的连续失败数，并提供非强制纠错提醒。"""

    window_end_ns: int | None = None
    consecutive_rejection_count: int = 0

    def route(self, window_end_ns):
        """进入新窗口时重置提醒计数，不自动提交或推进窗口。"""
        if self.window_end_ns != window_end_ns:
            self.window_end_ns = window_end_ns
            self.consecutive_rejection_count = 0

    def record_rejection(self):
        """登记一次需要模型修正的失败。"""
        self.consecutive_rejection_count += 1

    def record_success(self):
        """成功执行后清空连续失败计数。"""
        self.consecutive_rejection_count = 0

    def snapshot(self):
        """导出可恢复的窗口和连续失败状态。"""
        return asdict(self)

    def observation(self, budgets):
        """达到提醒间隔后要求核对完整工具定义，仍保留所有可用动作。"""
        result = {"consecutive_rejections": self.consecutive_rejection_count}
        if self.consecutive_rejection_count >= budgets.consecutive_rejection_reminder_interval:
            result["correction_reminder"] = (
                "Repeated actions have failed. Before retrying, read the complete description and JSON parameter schema "
                "of the intended tool in the supplied tools, including operation-specific requirements, and compare them "
                "with the latest feedback. Correct the request or choose another available tool/action. "
                "This reminder does not require calling 'advance_time' or abandoning the investigation."
            )
        return result
