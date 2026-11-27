"""调查组件的结构化接口；实现通过依赖注入组合，无需继承公共基类。"""

# 模块关系：先定义单步与模型响应，再声明 Agent／Model／Formatter／Memory／Environment 协议；Protocol
# 约定输入输出，真正行为由具体实现承担。

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


# 类型职责：一次 Agent.step 的返回合同：observation 为公开观察，done 为终止标志，reason 为停止原因。
@dataclass(frozen=True)
class StepResult:
    observation: dict
    done: bool
    reason: str | None


# 类型职责：整次调查生命周期协议，具体实现必须提供初始化、单步、收尾和清理。
class Agent(Protocol):
    def reset(self, task, *, resume: bool = False, source_checkpoint=None) -> dict: ...

    def step(self) -> StepResult: ...

    def finish(self) -> dict: ...

    def close(self) -> None: ...


# 类型职责：模型适配层返回值：决策、原响应、用量、供应商身份和可选训练 token 轨迹；不等于业务校验通过。
@dataclass(frozen=True)
class ModelResponse:
    """适配器已解析的跨组件响应；业务校验由 Validator 执行。"""

    decision: dict
    raw_response: Any = None
    usage: dict = field(default_factory=dict)
    provider_metadata: dict = field(default_factory=dict)
    token_trace: dict | None = None


# 类型职责：模型生成协议；API 与本地策略通过 act 返回同一种响应，采样状态可独立恢复。
class Model(Protocol):
    policy_hash: str

    last_raw_response: Any

    def act(self, context: dict) -> ModelResponse: ...

    def reset(self, task) -> None: ...

    def snapshot(self) -> dict | None: ...

    def restore(self, state: dict | None, events: list[dict]) -> None: ...

    def close(self) -> None: ...


# 类型职责：消息格式协议；将上下文正文和同轮工具目录转换为实际模型输入。
class Formatter(Protocol):

    def format(self, context: dict, tools: list[dict], system: str) -> list[dict]: ...


# 类型职责：调查状态协议；涵盖读视图、原子事务、查询历史、触发唤醒与恢复。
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


# 类型职责：时间门控环境协议；公开观察与工具执行统一经此接口，数据读取由适配器实现。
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
