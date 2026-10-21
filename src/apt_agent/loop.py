"""Episode 运行器：仅驱动注入 Agent 的生命周期。"""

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
                    return self.agent.finish()
        finally:
            self.agent.close()
