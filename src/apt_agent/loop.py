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
    phase: str | None = None
    case_id: str | None = None
    visible_until: int | None = None
    completed: int = 0
    rejected: int = 0
    yielded_cases: list[str] = field(default_factory=list)
    window: int | None = None
    recovery: dict = field(default_factory=dict)

    def route(self, now, budgets):
        """Yield a bounded local attempt without changing any investigation verdict."""
        self.recovery = {}
        if self.window != now:
            self.window = now
            self.yielded_cases = []
            self.completed = self.rejected = 0
        reason = (
            "correction_limit"
            if self.rejected >= budgets.max_consecutive_invalid
            else (
                "phase_limit"
                if self.completed >= budgets.max_consecutive_phase_steps
                else None
            )
        )
        if reason is None:
            return None
        if self.case_id and self.case_id not in self.yielded_cases:
            self.yielded_cases.append(self.case_id)
        self.recovery = {
            "reason": reason,
            "yielded_case_id": self.case_id,
            "memory_updates": "Proposals rejected before execution were not committed; existing evidence and unresolved cases are retained.",
        }
        self.phase = self.case_id = self.visible_until = None
        self.completed = self.rejected = 0
        return self.recovery

    def record_rejection(self, case_id, visible_until):
        # Count consecutive corrections, including malformed proposals with no resolved action.
        self.rejected += 1
        self.case_id = case_id
        self.visible_until = visible_until

    def same_scope(self, decision, visible_until):
        return (self.phase, self.case_id, self.visible_until) == (
            decision.next_action.workflow_phase,
            decision.focus_case_id,
            visible_until,
        )

    def record_success(self, decision, visible_until):
        self.rejected = 0
        self.completed = (
            self.completed + 1 if self.same_scope(decision, visible_until) else 1
        )
        self.phase = decision.next_action.workflow_phase
        self.case_id = decision.focus_case_id
        self.visible_until = visible_until

    def snapshot(self):
        return asdict(self)

    def observation(self, budgets):
        return {
            **self.snapshot(),
            "max_consecutive_phase_steps": budgets.max_consecutive_phase_steps,
            "max_consecutive_invalid": budgets.max_consecutive_invalid,
        }
