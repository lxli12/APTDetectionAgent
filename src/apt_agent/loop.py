"""Episode 运行器；调查行为由注入的 Agent 实现。"""

from apt_agent.agent import APTDetectionAgent
from apt_agent.interfaces import Agent
from apt_agent.validation import ActionValidator, phase
from env.tools import PHASE_TOOLS


class AgentRunner:
    """驱动 step 生命周期，不依赖具体模型、Memory 或工具实现。"""

    def __init__(
        self,
        env=None,
        policy=None,
        output=None,
        context_builder=None,
        ablations=None,
        memory_lifecycle=None,
        retain_checkpoints=False,
        *,
        agent: Agent | None = None,
        memory_factory=None,
    ):
        if agent is not None:
            if any(
                x is not None
                for x in (env, policy, output, context_builder, memory_factory)
            ):
                raise ValueError("supply agent or component arguments, not both")
            self.agent = agent
        else:
            if env is None or policy is None or output is None:
                raise ValueError("env, policy and output are required")
            options = (
                {} if memory_factory is None else {"memory_factory": memory_factory}
            )
            self.agent = APTDetectionAgent(
                env,
                policy,
                output,
                context_builder,
                ablations,
                memory_lifecycle,
                retain_checkpoints,
                **options,
            )

    @property
    def output(self):
        return self.agent.output

    @property
    def policy(self):
        return self.agent.policy

    def run(self, task, resume=False, source_checkpoint=None):
        try:
            self.agent.reset(task, resume=resume, source_checkpoint=source_checkpoint)
            while True:
                result = self.agent.step()
                if result.done:
                    return self.agent.finish()
        finally:
            self.agent.close()


__all__ = ["AgentRunner", "ActionValidator", "phase", "PHASE_TOOLS"]
