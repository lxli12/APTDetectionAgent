"""调查组件的结构化接口；实现通过依赖注入组合，无需继承公共基类。"""

from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class ModelResponse:
    """适配器已解析的跨组件响应；业务校验由 Validator 执行。"""

    decision: dict
    raw_response: Any = None
    usage: dict = field(default_factory=dict)
    provider_metadata: dict = field(default_factory=dict)
    token_trace: dict | None = None


@dataclass(frozen=True)
class RetrievalResult:
    cards: dict
    refs: set
    fresh_refs: list
    case_refs: set
    required_refs: set


class Model(Protocol):
    policy_hash: str

    last_raw_response: Any

    def act(self, context: dict) -> ModelResponse: ...
    def reset(self, task) -> None: ...
    def snapshot(self) -> dict | None: ...
    def restore(self, state: dict | None, events: list[dict]) -> None: ...
    def close(self) -> None: ...


class Retriever(Protocol):
    def retrieve(
        self, observation: dict, memory: "Memory", case: dict | None
    ) -> RetrievalResult: ...


class Formatter(Protocol):

    def format(self, context: dict, tools: list[dict], system: str) -> list[dict]: ...


class Memory(Protocol):
    """当前调查读模型与事务合同；存储实现负责维护这些版本化视图。"""

    version: int
    focus: str | None
    cases: dict
    candidates: dict
    notes: dict
    tasks: dict
    presented_records: set
    presented_members: dict
    summaries: dict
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

    def context_view(self, start: int) -> "Memory": ...
    def set_focus(self, case_id: str, now: int) -> None: ...
    def capabilities(self) -> dict: ...
    def snapshot(self) -> dict: ...
    def restore(self, data: dict) -> None: ...
    def ingest(self, env) -> None: ...
    def preview(self, operations, env, context_ids, decision_id): ...
    def transaction(
        self, operations, env, context_ids, decision_id=None, decision_index=None
    ): ...
    def record_query(
        self, decision, result, context, visible_until, requested=None
    ): ...
    def query_summary(self, case_id, visible_until, limit=None): ...
    def wake(self, env): ...
    def maintain_lifecycle(self, now, **options): ...
    def active_alerts(self): ...
    def case_digest(self, case_id: str) -> dict | None: ...
    def read_memory(self, arguments: dict, size: int = 100) -> dict: ...


MemoryFactory = Callable[[str, str], Memory]


class Environment(Protocol):
    """模型无关环境合同；具体数据读取由 adapter 实现。"""

    done: bool
    pending_advance: bool
    reason: str | None
    registry: Any
    task: Any
    ablations: dict
    memory_reader: Callable | None
    last_result: Any
    input_tokens: int
    decisions: int
    calls: int
    observed_nodes: set
    observed_edges: set
    evidence: dict
    anomalies: dict
    knowledge: dict
    window_started_monotonic: float
    previous_window_finished_monotonic: float | None
    detector_window_timings: list[dict]

    def configure_investigation(
        self, ablations: dict[str, bool], memory_reader: Callable | None = None
    ) -> None: ...
    def record_input_tokens(self, count: int) -> bool: ...
    def configure_storage(self, root) -> None: ...
    def open_next_window(self) -> dict: ...

    @property
    def visible_until(self) -> int: ...
    @property
    def production_data(self) -> bool: ...
    def node(self, node_id): ...
    def edge(self, edge_id): ...
    def match_triggers(self, records: dict) -> dict: ...
    def start_from_snapshot(self, state: dict, task) -> dict: ...
    def close(self) -> None: ...

    def reset(self, task, *, defer_window: bool = False) -> dict: ...
    def observe(self) -> dict: ...
    def validate(self, action) -> None: ...
    def step(self, action, *, memory_committed: bool = False) -> dict: ...
    def reject(self, action, error: str) -> dict: ...
    def invocation(self, input_tokens: int = 0) -> bool: ...
    def stop(self, reason: str, kind=None) -> None: ...
    def snapshot(self) -> dict: ...
    def restore(self, state, retry_execution_error=False) -> None: ...
