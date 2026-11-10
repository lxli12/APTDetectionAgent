"""Episode 生命周期驱动与连续阶段执行限额；两者保持独立类。"""

from dataclasses import asdict, dataclass, field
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
    workflow_phase: str | None = None
    focus_case_id: str | None = None
    phase_action_count: int = 0
    consecutive_rejection_count: int = 0
    format_rejection_count: int = 0
    yielded_case_ids: list[str] = field(default_factory=list)
    window_end_ns: int | None = None

    def route(self, window_end_ns, budgets):
        """Yield a bounded local attempt without changing any investigation verdict."""
        if self.window_end_ns != window_end_ns:
            self.window_end_ns = window_end_ns
            self.yielded_case_ids = []
            self.phase_action_count = self.consecutive_rejection_count = (
                self.format_rejection_count
            ) = 0
        reason = (
            "format_repair_attempts"
            if self.format_rejection_count > budgets.format_repair_attempts
            else (
                "consecutive_rejection_limit"
                if self.consecutive_rejection_count
                >= budgets.consecutive_rejection_limit
                else (
                    "phase_action_limit"
                    if self.phase_action_count >= budgets.phase_action_limit
                    else None
                )
            )
        )
        if reason is None:
            return None
        if self.focus_case_id and self.focus_case_id not in self.yielded_case_ids:
            self.yielded_case_ids.append(self.focus_case_id)
        transition = {
            "reason": reason,
            "yielded_case_id": self.focus_case_id,
            "memory_updates": "Proposals rejected before execution were not committed; existing evidence and unresolved cases are retained.",
        }
        self.workflow_phase = self.focus_case_id = None
        self.phase_action_count = self.consecutive_rejection_count = (
            self.format_rejection_count
        ) = 0
        return transition

    def record_rejection(self, focus_case_id, format_error=False):
        # Count consecutive corrections, including malformed proposals with no resolved action.
        if format_error:
            self.format_rejection_count += 1
        else:
            self.format_rejection_count = 0
            self.consecutive_rejection_count += 1
        if self.focus_case_id != focus_case_id:
            self.phase_action_count = 0
            self.workflow_phase = None
        self.focus_case_id = focus_case_id

    def same_scope(self, decision):
        return (self.workflow_phase, self.focus_case_id) == (
            decision.next_action.workflow_phase,
            decision.focus_case_id,
        )

    def record_success(self, decision):
        self.consecutive_rejection_count = self.format_rejection_count = 0
        self.phase_action_count = (
            self.phase_action_count + 1 if self.same_scope(decision) else 1
        )
        self.workflow_phase = decision.next_action.workflow_phase
        self.focus_case_id = decision.focus_case_id

    def snapshot(self):
        return asdict(self)

    def observation(self, budgets):
        return {
            **self.snapshot(),
            "phase_action_limit": budgets.phase_action_limit,
            "format_repair_attempts": budgets.format_repair_attempts,
            "consecutive_rejection_limit": budgets.consecutive_rejection_limit,
        }
