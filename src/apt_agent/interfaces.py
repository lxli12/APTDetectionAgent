"""调查组件的结构化接口；实现通过依赖注入组合，无需继承公共基类。"""

from dataclasses import dataclass
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class StepResult:
    observation: dict
    done: bool
    reason: str | None


class Agent(Protocol):
    def reset(self, task, *, resume: bool = False, source_checkpoint=None) -> dict: ...
    def step(self) -> StepResult: ...
    def finish(self) -> dict: ...
    def close(self) -> None: ...


class Model(Protocol):
    policy_hash: str

    def act(self, context: dict, tools: list[dict]) -> dict: ...


class Retriever(Protocol):
    def retrieve(
        self, observation: dict, memory: "Memory", case: dict | None, limits: dict
    ) -> tuple: ...


class Formatter(Protocol):
    version: str

    def format(self, context: dict, tools: list[dict], system: str) -> list[dict]: ...


class Memory(Protocol):
    """当前调查读模型与事务合同；存储实现负责维护这些版本化视图。"""

    version: int
    focus: str | None
    cases: dict
    candidates: dict
    hypotheses: dict
    gaps: dict
    alerts: dict
    evidence: dict
    anomalies: dict
    entities: dict
    knowledge: dict
    queries: list
    alert_history: list
    provisional_snapshots: list

    def capabilities(self) -> dict: ...
    def snapshot(self) -> dict: ...
    def restore(self, data: dict) -> None: ...
    def ingest(self, env) -> None: ...
    def preview(self, operations, env, context_ids, decision_id): ...
    def transaction(
        self, operations, env, context_ids, decision_id=None, decision_index=None
    ): ...
    def record_query(self, decision, result, context, visible_until): ...
    def query_summary(self, case_id, visible_until, limit=12): ...
    def wake(self, env): ...
    def maintain_lifecycle(self, now, **options): ...
    def active_alerts(self): ...


MemoryFactory = Callable[[str, str], Memory]


class Environment(Protocol):
    """模型无关环境合同；具体数据读取由 adapter 实现。"""

    done: bool
    reason: str | None
    registry: Any
    task: Any

    def reset(self, task) -> dict: ...
    def observe(self) -> dict: ...
    def validate(self, action) -> None: ...
    def step(self, action) -> dict: ...
    def reject(self, action, error: str) -> dict: ...
    def invocation(self, input_tokens: int = 0) -> bool: ...
    def stop(self, reason: str, kind=None) -> None: ...
    def snapshot(self) -> dict: ...
    def restore(self, state, retry_policy_error=False) -> None: ...
