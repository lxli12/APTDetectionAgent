"""调查组件的结构化接口；实现通过依赖注入组合，无需继承公共基类。"""

from dataclasses import dataclass
from typing import Any, Callable, Protocol

from pydantic import Field

from apt_detection_agent.agent.memory.records import MemoryOp
from apt_detection_agent.environment.tools.interface import ToolCall
from apt_detection_agent.utils.configuration import Contract


class InternalDecisionEnvelope(Contract):
    """承载已解析的内部决策及原子记忆更新，不作为模型输出格式。"""

    decision_id: str = ""
    focus_case_id: str | None = None
    decision_summary: str
    memory_ops: list[MemoryOp] = Field(default_factory=list)
    action: ToolCall


# 约定输入输出，真正行为由具体实现承担。


@dataclass(frozen=True)
class StepResult:
    """返回一次 Agent 决策后的观察和结束状态。"""

    observation: dict
    done: bool
    reason: str | None


class Agent(Protocol):
    """教师、推理和学习共用的调查生命周期接口。"""

    def reset(self, task, *, resume: bool = False, source_checkpoint=None) -> dict:
        """初始化或恢复指定调查任务。"""
        ...

    def step(self) -> StepResult:
        """完成一次观察、决策与执行步骤。"""
        ...

    def finish(self) -> dict:
        """结束调查并导出最终报告。"""
        ...

    def close(self) -> None:
        """释放当前调查持有的资源。"""
        ...


class Formatter(Protocol):
    """将调查视图和工具合同格式化为模型消息。"""

    def format(self, context: dict, tools: list[dict], system: str) -> list[dict]:
        """生成可被计数和发送的模型消息。"""
        ...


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

    def context_view(self, start: int) -> "Memory":
        """生成指定时间之后的隔离调查视图，用于记忆消融。"""
        ...

    def context_preview(self):
        """创建不提交分页状态的上下文候选。"""
        ...

    def related_cases(self, nodes) -> list[dict]:
        """查询实体与当前提醒相关的案件入口。"""
        ...

    def set_focus(self, case_id: str, now: int) -> None:
        """更新已验证案件焦点。"""
        ...

    def select_task(self, task_id: str, now: int) -> None:
        """选择现有任务及其所属案件。"""
        ...

    def task_records(self, task_id: str) -> list:
        """读取指定任务和调查依据。"""
        ...

    def record_display(self, receipt: dict) -> None:
        """提交实际发送给策略的展示覆盖。"""
        ...

    def page_records(self, arguments: dict, rows: list, size: int) -> dict:
        """将已选定记录组织为可继续读取的冻结页。"""
        ...

    def present_result(self, result: dict, size: int) -> dict:
        """按预算生成记忆结果展示页。"""
        ...

    def capabilities(self) -> dict:
        """返回支持的记忆操作合同。"""
        ...

    def snapshot(self) -> dict:
        """导出可恢复的记忆状态。"""
        ...

    def restore(self, data: dict) -> None:
        """恢复同一运行的当前记忆合同。"""
        ...

    def ingest(self, env) -> None:
        """接入环境已经产生的证据与异常卡。"""
        ...

    def preview(self, operations, env, context_ids, decision_id):
        """返回不改变当前状态的事务预演结果。"""
        ...

    def transaction(
        self, operations, env, context_ids, decision_id=None, step_index=None
    ):
        """原子提交一组已校验的记忆操作。"""
        ...

    def record_query(
        self,
        decision,
        result,
        context,
        visible_until,
        requested=None,
        result_ref=None,
        memory_changes=None,
    ):
        """记录实际请求、执行反馈、依据及展示信息。"""
        ...

    def wake(self, env):
        """按新窗口证据唤醒已登记的调查条件。"""
        ...

    def save_summary(self, row: dict, end: int) -> None:
        """提交已接受的历史摘要及其覆盖范围。"""
        ...

    def active_alerts(self):
        """读取当前有效正式告警。"""
        ...

    def read_memory(self, arguments: dict, size: int | None = None) -> dict:
        """读取或检索持久记忆并支持冻结续页。"""
        ...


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

    def record_display(self, receipt: dict) -> None:
        """提交模型实际获得的环境续页回执。"""
        ...

    def configure_investigation(
        self, ablations: dict[str, bool], memory_reader: Callable | None = None
    ) -> None:
        """绑定工具消融选项和记忆读取接口。"""
        ...

    def record_input_tokens(self, count: int) -> bool:
        """登记策略输入用量，返回是否仍有预算。"""
        ...

    def configure_storage(self, root) -> None:
        """设置已提交窗口的持久目录。"""
        ...

    def open_next_window(self) -> dict:
        """在当前决策提交后开放下一窗口。"""
        ...

    @property
    def visible_until(self) -> int:
        """返回公开可见事件的右开边界。"""
        ...

    @property
    def production_data(self) -> bool:
        """报告是否使用真实公开数据源。"""
        ...

    def node(self, node_id):
        """读取当前可见节点。"""
        ...

    def edge(self, edge_id):
        """读取当前可见原始事件。"""
        ...

    def match_triggers(self, records: dict) -> dict:
        """对新窗口匹配前瞻记忆条件。"""
        ...

    def start_from_snapshot(self, state: dict, task) -> dict:
        """从已验证状态启动独立续跑任务。"""
        ...

    def close(self) -> None:
        """释放回放和检测器资源。"""
        ...

    def reset(self, task, *, defer_window: bool = False) -> dict:
        """重置任务状态，可延迟首窗发布。"""
        ...

    def observe(self) -> dict:
        """读取当前公开环境状态。"""
        ...

    def present_result(self, result: dict, action: dict, limit: int) -> dict:
        """生成带可靠续页的受限展示。"""
        ...

    def validate(self, action) -> None:
        """校验工具请求及其可见范围。"""
        ...

    def step(self, action, *, memory_committed: bool = False) -> dict:
        """执行一次已解析动作并记录实际反馈。"""
        ...

    def reject(self, action, error: str) -> dict:
        """记录模型请求拒绝及预算用量。"""
        ...

    def invocation(self, input_tokens: int = 0) -> bool:
        """登记一次策略决策。"""
        ...

    def stop(self, reason: str, kind=None) -> None:
        """记录终止原因与预算类别。"""
        ...

    def snapshot(self) -> dict:
        """导出环境和已提交窗口状态。"""
        ...

    def restore(self, state, retry_execution_error=False) -> None:
        """恢复已提交状态，可显式重试执行故障。"""
        ...
