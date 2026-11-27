"""调查组件的结构化接口；实现通过依赖注入组合，无需继承公共基类。"""

from pydantic import Field
from apt_detection_agent.utils.configuration import Contract
from apt_detection_agent.agent.memory.records import MemoryOp
from apt_detection_agent.environment.tools.interface import ToolCall
from dataclasses import dataclass
from typing import Any, Callable, Protocol



class InternalDecisionEnvelope(Contract):
    decision_id: str = ""
    focus_case_id: str | None = None
    decision_summary: str
    memory_ops: list[MemoryOp] = Field(default_factory=list)
    action: ToolCall


# 约定输入输出，真正行为由具体实现承担。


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


class Formatter(Protocol):

    def format(self, context: dict, tools: list[dict], system: str) -> list[dict]: ...


class Memory(Protocol):
    """当前调查读模型与事务合同；存储实现负责维护这些版本化视图。"""

    version: int
    focus: str | None
    cases: dict
    notes: dict
    tasks: dict
    presented_records: set
    presented_members: dict
    summaries: dict
    alerts: dict
    evidence: dict
    anomalies: dict
    queries: list
    alert_history: list
    provisional_snapshots: list

    def context_view(self, start: int) -> "Memory": ...

    def set_focus(self, case_id: str, now: int) -> None: ...

    def select_task(self, task_id: str, now: int) -> None: ...

    def task_records(self, task_id: str) -> list: ...

    def record_display(self, receipt: dict) -> None: ...

    def page_records(self, arguments: dict, rows: list, size: int) -> dict: ...

    def present_result(self, result: dict, size: int) -> dict: ...

    def capabilities(self) -> dict: ...

    def snapshot(self) -> dict: ...

    def restore(self, data: dict) -> None: ...

    def ingest(self, env) -> None: ...

    def preview(self, operations, env, context_ids, decision_id): ...

    def transaction(
        self, operations, env, context_ids, decision_id=None, decision_index=None
    ): ...

    def record_query(
        self,
        decision,
        result,
        context,
        visible_until,
        requested=None,
        result_ref=None,
        memory_changes=None,
    ): ...

    def wake(self, env): ...

    def active_alerts(self): ...

    def read_memory(self, arguments: dict, size: int | None = None) -> dict: ...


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

    def present_result(self, result: dict, action: dict, limit: int) -> dict: ...

    def validate(self, action) -> None: ...

    def step(self, action, *, memory_committed: bool = False) -> dict: ...

    def reject(self, action, error: str) -> dict: ...

    def invocation(self, input_tokens: int = 0) -> bool: ...

    def stop(self, reason: str, kind=None) -> None: ...

    def snapshot(self) -> dict: ...

    def restore(self, state, retry_execution_error=False) -> None: ...
