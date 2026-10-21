"""Episode 生命周期驱动与连续阶段执行限额；两者保持独立类。"""

from dataclasses import dataclass, asdict

from apt_agent.interfaces import Agent
from env.tools.feedback import PublicValidationError


class AgentRunner:
    def __init__(self, agent: Agent):
        self.agent = agent

    def run(self, task, resume=False, source_checkpoint=None):
        try:
            self.agent.reset(task, resume=resume, source_checkpoint=source_checkpoint)
            while True:
                result = self.agent.step()
                if result.done:
                    return self.agent.finish()
        finally:
            self.agent.close()


@dataclass
class LoopControl:
    phase: str | None = None
    case_id: str | None = None
    visible_until: int | None = None
    completed: int = 0

    def same_scope(self, decision, visible_until):
        return (self.phase, self.case_id, self.visible_until) == (
            decision.next_action.workflow_phase,
            decision.focus_case_id,
            visible_until,
        )

    def validate(self, decision, visible_until, limit):
        if self.same_scope(decision, visible_until) and self.completed >= limit:
            raise PublicValidationError(
                f"Phase {self.phase} has completed {self.completed} consecutive actions "
                f"for this case and window (limit {limit}). Select a valid next phase "
                "using the available evidence; conclude or defer unresolved work when appropriate."
            )

    def record_success(self, decision, visible_until):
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
