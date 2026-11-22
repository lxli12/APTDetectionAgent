"""交互合同：图实体、任务、工具、证据与异常卡片、记忆操作和决策；不执行调查逻辑。"""

# 模块关系：基础实体与任务预算 → 工具合同 → 证据／异常卡与告警 → 内部记忆操作与决策 → 展示页和模型 schema；内部字段不等于模型需要填写的字段。

from __future__ import annotations

from typing import Any, Literal
import copy

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import TypedDict

from env.tools.feedback import ContractError
from storage import agent_defaults

CLOSED_CASE_STATUSES = frozenset(
    {"closed_benign", "closed_inconclusive", "closed_malicious"}
)
TERMINAL_CASE_STATUSES = CLOSED_CASE_STATUSES


# ── 基础类型与任务预算 ──
# 类型职责：领域合同基类，拒绝额外字段并在字段赋值时执行验证。
class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# 类型职责：原始实体：node_uuid 为稳定标识，node_type 为源类型，attributes 为已观察属性。
class Node(Contract):
    # 字段：node_uuid — 目标实体记录或 node: 前缀的实体标识。
    node_uuid: str = Field(pattern=r"^node:.+")
    # 字段：node_type — 实体类型标识。
    node_type: str
    # 字段：attributes — 实体属性映射或模型属性名集合。
    attributes: dict = Field(default_factory=dict)


# 类型职责：原始审计事件：源／目标实体、关系、UTC 纳秒时间及源行主键。
class Edge(Contract):
    # 字段：edge_id — 目标事件记录或 edge: 前缀的事件标识。
    edge_id: str = Field(pattern=r"^edge:.+")
    # 字段：src_uuid — 事件源实体的稳定 node: 标识。
    src_uuid: str = Field(pattern=r"^node:.+")
    # 字段：dst_uuid — 事件目标实体的稳定 node: 标识。
    dst_uuid: str = Field(pattern=r"^node:.+")
    # 字段：relation — 当前事件的操作／关系类型。
    relation: str
    # 字段：event_ns — 事件时间或版本记录关联的数据时间，UTC 整数纳秒。
    event_ns: int
    # 字段：source_row_key — 源数据库事件行的稳定主键。
    source_row_key: str


# 类型职责：配置合同基类，拒绝额外字段；与启用赋值验证的 Contract 用途不同。
class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# 类型职责：整次运行及单窗的执行额度；来自统一配置，失败动作不占成功普通动作数。
class Budgets(Contract):
    # 字段：policy_decision_limit — 整次运行的模型决策／调用额度。
    policy_decision_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["policy_decision_limit"],
        gt=0,
    )
    # 字段：tool_call_limit — 整次运行允许尝试的工具调用数量。
    tool_call_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["tool_call_limit"],
        gt=0,
    )
    # 字段：total_input_token_limit — 整次运行累计实际模型输入 token 上限。
    total_input_token_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["total_input_token_limit"],
        gt=0,
    )
    # 字段：tool_output_byte_limit — 整次运行累计工具输出字节上限。
    tool_output_byte_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["tool_output_byte_limit"],
        gt=0,
    )
    # 字段：retrieved_node_limit — 整次运行累计不同已读实体数量上限。
    retrieved_node_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["retrieved_node_limit"],
        gt=0,
    )
    # 字段：retrieved_edge_limit — 整次运行累计不同已读事件边数量上限。
    retrieved_edge_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["retrieved_edge_limit"],
        gt=0,
    )
    # 字段：consecutive_rejection_limit — 一个纠错周期最多连续失败次数，格式与动作错误共用。
    consecutive_rejection_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"][
            "consecutive_rejection_limit"
        ],
        gt=0,
    )
    # 字段：window_action_limit — 每个窗口成功普通动作数量上限。
    window_action_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["window_action_limit"],
        gt=0,
    )


# 用途：从统一配置返回全部工具的默认页大小和读取限制。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：统一配置中按工具名组织的页容量映射。
def default_tool_limits():
    return agent_defaults()["tool_limits"]


AGENT_WINDOW_NS = 900_000_000_000


# 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
# 返回：排除 budgets 的任务副本，用于恢复时核对不可变输入。
def task_inputs(task: dict) -> dict:
    """执行额度可在续跑时调整，不改变数据、模型或窗口输入。"""
    return {key: value for key, value in task.items() if key != "budgets"}


# 类型职责：底层事件分批读取与邻居示例限制，不要求模型填写。
class ToolExecution(Contract):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, strict=True)

    # 字段：replay_events_per_read — 窗口回放每次数据库读取的事件条数。
    replay_events_per_read: int = Field(
        default_factory=lambda: agent_defaults()["tool_execution"][
            "replay_events_per_read"
        ],
        gt=0,
    )
    # 字段：neighbor_query_events_per_read — 邻居聚合每次底层读取的事件条数。
    neighbor_query_events_per_read: int = Field(
        default_factory=lambda: agent_defaults()["tool_execution"][
            "neighbor_query_events_per_read"
        ],
        gt=0,
    )
    # 字段：neighbor_event_example_limit — 每个聚合邻居最多展示的原始事件示例数。
    neighbor_event_example_limit: int = Field(
        default_factory=lambda: agent_defaults()["tool_execution"][
            "neighbor_event_example_limit"
        ],
        gt=0,
    )


# 类型职责：冻结的调查任务身份、公开时间范围、工具限制和资源引用。
class EpisodeTask(Contract):
    # 字段：run_id — 一次运行的唯一标识。
    run_id: str
    # 字段：partition — 数据分区标识；不能与其他分区的资源混用。
    partition: str
    # 字段：host — 被调查的数据源主机标识。
    host: str
    # 字段：platform — 公开数据源的操作系统信息。
    platform: str | None = Field(default=None, min_length=1)
    # 字段：split_role — Agent 训练／测试任务角色，不改变原数据训练／验证／测试日期。
    split_role: Literal["agent_train", "agent_test"]
    # 字段：start_ns — 窗口或任务左端，UTC 整数纳秒。
    start_ns: int
    # 字段：end_ns — 窗口或任务右端，UTC 整数纳秒且不包含该时刻。
    end_ns: int
    # 字段：interval_ns — 数据窗口跨度，单位由命名约定为纳秒。
    interval_ns: Literal[900_000_000_000] = AGENT_WINDOW_NS
    # 字段：tool_limits — 按工具名冻结的模型结果页容量。
    tool_limits: dict[str, dict[str, int]] = Field(default_factory=default_tool_limits)
    # 字段：tool_execution — 底层扫描和示例数量限制，与展示页容量分开。
    tool_execution: ToolExecution = Field(default_factory=ToolExecution)
    # 字段：budgets — 统一的运行额度与窗口／连续拒绝上限。
    budgets: Budgets = Field(default_factory=Budgets)
    # 字段：resource_hashes — 当前依赖资源的摘要映射。
    resource_hashes: dict[str, str]
    # 字段：seed — 实验随机种子。
    seed: int = 0
    # 字段：frozen_config_hash — 冻结实验配置摘要或输入清单。
    frozen_config_hash: str | None = None
    # 字段：frozen_inventory_path — 冻结输入清单文件路径。
    frozen_inventory_path: str | None = None
    # 字段：public_freeze_receipt — 工具进程可核验的公开冻结凭据，不携带私有标签。
    public_freeze_receipt: str | None = None
    # 字段：source_checkpoint_hash — 独立续跑来源检查点的预期身份。
    source_checkpoint_hash: str | None = None
    # 字段：initial_environment_ref — 独立续跑来源环境状态的内容引用。
    initial_environment_ref: str | None = None
    # 字段：initial_memory_hash — 独立续跑来源记忆状态的摘要。
    initial_memory_hash: str | None = None
    # 字段：initial_visible_until_exclusive — 来源状态已经公开的数据右端，UTC 纳秒。
    initial_visible_until_exclusive: int | None = None

    # 用途：在任务模型构造后校验时间对齐、续跑引用完整性及工具限制。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self。
    @model_validator(mode="after")
    def bounds(self):
        defaults = default_tool_limits()
        if set(self.tool_limits) != set(defaults) or any(
            set(self.tool_limits[name]) != set(fields)
            or any(
                type(v) is not int or v <= 0 for v in self.tool_limits[name].values()
            )
            for name, fields in defaults.items()
        ):
            raise ContractError("task_must_freeze_complete_positive_tool_limits")
        if any(
            x is not None
            for x in (
                self.source_checkpoint_hash,
                self.initial_environment_ref,
                self.initial_memory_hash,
                self.initial_visible_until_exclusive,
            )
        ) and not all(
            x is not None
            for x in (
                self.source_checkpoint_hash,
                self.initial_environment_ref,
                self.initial_memory_hash,
                self.initial_visible_until_exclusive,
            )
        ):
            raise ContractError(
                "continuation_requires_all_public_initial_state_references"
            )
        if self.end_ns <= self.start_ns:
            raise ContractError("invalid_episode_bounds")
        if self.start_ns % AGENT_WINDOW_NS or self.end_ns % AGENT_WINDOW_NS:
            raise ContractError("episode_bounds_must_align_to_utc_quarter_hour_windows")
        if self.initial_visible_until_exclusive is not None and (
            self.initial_visible_until_exclusive % AGENT_WINDOW_NS
            or not self.start_ns <= self.initial_visible_until_exclusive <= self.end_ns
        ):
            raise ContractError(
                "continuation_visibility_must_be_an_aligned_episode_boundary"
            )
        if self.split_role == "agent_test" and not self.frozen_config_hash:
            raise ContractError("test_requires_frozen_experiment")
        return self


# ── 工具调用与能力描述 ──
# 类型职责：工具入口名称及其参数；模型填写公共参数，执行层补充机械字段。
class ToolCall(Contract):
    # 字段：tool_name — 真实注册的工具入口名称。
    tool_name: str
    # 字段：arguments — 当前函数或工具操作的入参集合。
    arguments: dict


# 类型职责：同一工具的名称、类别、输入／输出 schema；目录与执行器共同使用。
class ToolSpec(Contract):
    # 字段：name — 当前对象、资源或字段的名称。
    name: str
    # 字段：description — 显示标签或阶段说明。
    description: str
    # 字段：category — 执行统计使用的工具类别，不是模型选择的阶段。
    category: Literal["detector", "provenance", "memory_read", "control"]
    # 字段：input_schema — 工具公共参数的 JSON schema；模型按此填写。
    input_schema: dict
    # 字段：output_schema — 执行器 payload 的 JSON schema；不包括外层 ToolResult。
    output_schema: dict = Field(default_factory=lambda: {"type": "object"})


# ── 证据与异常卡片 ──
# 类型职责：已读取原始事实的不可变记录，包含成员、查询来源及覆盖限制。
class EvidenceCard(Contract):
    # 字段：record_id / kind — 不可变记录身份及事实/异常类型。
    record_id: str
    kind: Literal["evidence"] = "evidence"
    # 字段：query_id — 产生证据的原查询身份，仅执行和审计层使用。
    query_id: str
    # 字段：produced_by_call_id — 首次产生该不可变卡片的工具调用 ID。
    produced_by_call_id: str
    # 字段：event_time_min — 卡片成员涉及的最早实际事件时间，UTC 纳秒。
    event_time_min: int | None
    # 字段：event_time_max — 卡片成员涉及的最晚实际事件时间，UTC 纳秒。
    event_time_max: int | None
    # 字段：visible_until_exclusive — 当前允许公开数据的 UTC 纳秒上界，右端不含。
    visible_until_exclusive: int
    # 字段：source — 来源对象／源实体与目标实体，具体结构由调用点决定。
    source: str
    # 字段：node_uuids — 按输入顺序排列的实体标识。
    node_uuids: list[str]
    # 字段：edge_ids — required_edge_ids 或被评分事件所使用的边标识集合。
    edge_ids: list[str]
    # 字段：observation — 最新公开环境观察，供下一步构建上下文。
    observation: dict
    # 字段：raw_refs — 原始来源引用，持久化与核验使用，展示层隐藏。
    raw_refs: list[str]
    # 字段：coverage — 查询或特征处理的覆盖范围及截断说明。
    coverage: dict
    # 字段：data_quality — 记录覆盖／质量状态，不能据此补造缺失事件。
    data_quality: str = "complete"

    # 用途：保证卡片事件范围落在右端不含的公开数据边界内。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self。
    @model_validator(mode="after")
    def visible_event_bounds(self):
        lo, hi = self.event_time_min, self.event_time_max
        if (lo is None) != (hi is None):
            raise ContractError("empty_event_bounds_must_both_be_null")
        if lo is not None and not lo <= hi < self.visible_until_exclusive:
            raise ContractError("evidence_event_lies_outside_exclusive_visibility")
        if self.edge_ids and lo is None:
            raise ContractError("raw_edge_evidence_requires_actual_event_bounds")
        return self


# 类型职责：检测评分的不可变记录，保留异常分数、阈值、事件范围和来源；不等同于恶意判断。
class AnomalyCard(Contract):
    # 字段：record_id / kind — 不可变记录身份及事实/异常类型。
    record_id: str
    kind: Literal["anomaly"] = "anomaly"
    # 字段：produced_by_call_id — 首次产生该不可变卡片的工具调用 ID。
    produced_by_call_id: str
    # 字段：detector_id — 当前检测器或算法实现标识。
    detector_id: str
    # 字段：template_id — 当前检测器或算法实现标识。
    template_id: str
    # 字段：granularity — 评分对象粒度：边、节点、局部子图或实体窗口。
    granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
    # 字段：anomaly_view — 检测方法的异常视角描述。
    anomaly_view: str
    # 字段：event_time_min — 卡片成员涉及的最早实际事件时间，UTC 纳秒。
    event_time_min: int
    # 字段：event_time_max — 卡片成员涉及的最晚实际事件时间，UTC 纳秒。
    event_time_max: int
    # 字段：visible_until_exclusive — 当前允许公开数据的 UTC 纳秒上界，右端不含。
    visible_until_exclusive: int
    # 字段：raw_score — 检测器输出的异常分数；不是恶意标签或置信概率。
    raw_score: float
    # 字段：is_anomalous — 是否满足该检测方法的异常规则，不等于恶意。
    is_anomalous: bool = True
    # 字段：calibrated_percentile — 相对正常校准分布的百分位，可为空；不是恶意概率。
    calibrated_percentile: float | None = Field(ge=0, le=1)
    # 字段：threshold — 方法规定的异常阈值或分组阈值集合。
    threshold: float | None
    # 字段：node_uuids — 按输入顺序排列的实体标识。
    node_uuids: list[str]
    # 字段：edge_ids — required_edge_ids 或被评分事件所使用的边标识集合。
    edge_ids: list[str]
    # 字段：raw_refs — 原始来源引用，持久化与核验使用，展示层隐藏。
    raw_refs: list[str]
    # 字段：observation — 最新公开环境观察，供下一步构建上下文。
    observation: str
    # 字段：known_limits — 检测方法已知解释限制。
    known_limits: list[str] = ["Anomaly score is not maliciousness."]
    # 字段：artifact_hash — 产生该评分的冻结产物身份。
    artifact_hash: str

    # 用途：保证卡片事件范围落在右端不含的公开数据边界内。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self。
    @model_validator(mode="after")
    def visible_event_bounds(self):
        if (
            not self.event_time_min
            <= self.event_time_max
            < self.visible_until_exclusive
        ):
            raise ContractError("anomaly_event_lies_outside_exclusive_visibility")
        return self


# 类型职责：可供独立评价的节点级告警，包含证据边、来源、版本及有效／撤回状态。
class IncidentAlert(Contract):
    # 字段：alert_id — 稳定告警标识；更新保留原标识并增加版本。
    alert_id: str
    # 字段：case_id — 所属调查案件 ID。
    case_id: str
    # 字段：status — active 表示有效告警，retracted 表示撤回；不与案件关闭状态混用。
    status: Literal["active", "retracted"] = "active"
    # 字段：dataset — 数据分区标识；不能与其他分区的资源混用。
    dataset: str
    # 字段：emitted_at — 首次发布告警时的公开数据上界，UTC 纳秒。
    emitted_at: int
    # 字段：updated_at — 最近更新时的公开数据上界，UTC 纳秒。
    updated_at: int
    # 字段：predicted_malicious_nodes — 模型提交的恶意实体全集，供独立节点评价。
    predicted_malicious_nodes: list[str]
    # 字段：evidence_edges — 支持告警的已观察原始事件边。
    evidence_edges: list[Edge]
    # 字段：anchor_nodes — 告警证据中的锚点实体。
    anchor_nodes: list[str]
    # 字段：evidence_refs — 执行层从公共来源解析出的原始证据 ID。
    evidence_refs: list[str] = Field(min_length=1)
    # 字段：affected_host — 被调查的数据源主机标识。
    affected_host: str
    # 字段：summary — 模型提交的告警说明或受控历史摘要。
    summary: str
    # 字段：techniques — 告警附带的技术名称列表；当前公共告警动作不要求模型填写。
    techniques: list[str] = Field(default_factory=list)
    # 字段：version — 可恢复记录的版本号，不是时间窗口编号。
    version: int = 1


# 类型职责：工具是否执行、记忆是否提交及准确拒绝位置；执行事实由 harness 填写。
class ToolFeedback(TypedDict):
    """所有新调用的执行事实；历史产物可缺失，不能补造。"""

    # 字段：code — 稳定错误码。
    code: str
    # 字段：field — 错误所属字段或待处理字段名。
    field: str | None
    # 字段：message — RPC 消息或待显示文本。
    message: str
    # 字段：requested_action — 被执行或被拒绝的原始工具提议。
    requested_action: Any
    # 字段：visible_until_exclusive — 当前允许公开数据的 UTC 纳秒上界，右端不含。
    visible_until_exclusive: int
    # 字段：tool_executed — 该次请求工具是否实际执行。
    tool_executed: bool
    # 字段：memory_committed — 当前调用对应的记忆事务是否已经由 Agent 成功提交。
    memory_committed: bool


# 类型职责：统一工具回执：状态、正文、卡片引用、分页、用量和错误。
class ToolResult(Contract):
    # 字段：feedback — 执行或拒绝事实的结构化反馈。
    feedback: ToolFeedback | None = None
    # 字段：call_id — 本次工具调用的审计标识。
    call_id: str
    # 字段：tool_name — 真实注册的工具入口名称。
    tool_name: str
    # 字段：status — ok、invalid、budget_exceeded、not_ready 或 tool_error，区分成功、拒绝与工程故障。
    status: Literal["ok", "invalid", "budget_exceeded", "not_ready", "tool_error"]
    # 字段：visible_until_exclusive — 当前允许公开数据的 UTC 纳秒上界，右端不含。
    visible_until_exclusive: int
    # 字段：state_version_before — 工具调用前的环境版本。
    state_version_before: int
    # 字段：state_version_after — 工具调用后的环境版本。
    state_version_after: int
    # 字段：payload — 待编码、解析或提交的结构化正文。
    payload: dict = Field(default_factory=dict)
    # 字段：anomaly_card_ids — 本次生成或交付的异常卡 ID。
    anomaly_card_ids: list[str] = Field(default_factory=list)
    # 字段：evidence_card_ids — 本次生成或交付的证据卡 ID。
    evidence_card_ids: list[str] = Field(default_factory=list)
    # 字段：page — 分页元数据，包含是否有更多结果与续页令牌。
    page: dict = Field(
        default_factory=lambda: {"next_page_token": None, "truncated": False}
    )
    # 字段：usage — 模型或工具实际返回的用量统计。
    usage: dict = Field(default_factory=dict)
    # 字段：artifact_refs — 本次调用依赖的持久产物引用。
    artifact_refs: list[str] = Field(default_factory=list)
    # 字段：error — 待分类或向调用方传播的异常。
    error: str | None = None


# ── 记忆操作参数 ──
# 类型职责：一个实体活动或时间截止触发条件，供任务／告警等待后复查。
class Trigger(Contract):
    # 字段：type — 触发条件类别：实体活动或时间截止。
    type: Literal["entity_activity", "time_deadline"]
    # 字段：node_uuid — 目标实体记录或 node: 前缀的实体标识。
    node_uuid: str | None = None
    # 字段：review_at — 时间触发的 UTC 纳秒截止时刻。
    review_at: int | None = None


# 类型职责：执行层解析后的记忆操作参数；data 承载公共工具子操作字段。
class PublicMemoryArgs(Contract):
    # 字段：case_id — 所属调查案件 ID。
    case_id: str
    # 字段：operation — 当前接口选择的子操作。
    operation: str
    # 字段：data — 当前模型或预处理阶段使用的图／特征对象。
    data: dict


# 类型职责：内部事务操作，不让模型再独立填写；来源从公共 sources 自动推导。
class MemoryOp(Contract):
    # 字段：op — 一个由校验层生成的内部记忆操作。
    op: Literal["manage_case", "update_investigation", "manage_alert"]
    # 字段：arguments — 当前函数或工具操作的入参集合。
    arguments: PublicMemoryArgs
    # 字段：evidence_refs — 执行层从公共来源解析出的原始证据 ID。
    evidence_refs: list[str] = Field(default_factory=list)
    # 字段：anomaly_refs — 执行层从公共来源解析出的异常卡 ID。
    anomaly_refs: list[str] = Field(default_factory=list)


# ── 模型决策合同 ──
# 类型职责：机械补全后的决策信封；模型只填写 decision_summary 和 action。
class InternalDecisionEnvelope(Contract):
    # 字段：decision_id — 由执行层生成的决策标识，用于事务幂等及轨迹关联。
    decision_id: str = ""
    # 字段：focus_case_id — 当前选中的调查案件标识。
    focus_case_id: str | None = None
    # 字段：decision_summary — 模型描述本次动作目的或判断变化的简短文本。
    decision_summary: str
    # 字段：memory_ops — 执行层从公共记忆动作推导的内部事务列表。
    memory_ops: list[MemoryOp] = Field(default_factory=list)
    # 字段：action — 工具名与参数组成的调用对象。
    action: ToolCall


# ── 展示层：不可变卡片的分页视图 ──
# 输入：card：待展示的不可变证据／异常卡片。
#       offset：底层分页容量或页起点；不是模型自由填写的控制字段；默认 0。
#       limit：本次读取／处理的数量限制；其具体单位由当前函数定义；默认 None。
# 返回：仅含本页邻居／事件／实体的证据视图及 page 元数据，完整原卡保留。
def event_view(edge):
    """图边进入取证接口时形成事件记录；内部图对象不改名、不递归改写属性。"""
    return {
        "event_id": edge.edge_id,
        "src_uuid": edge.src_uuid,
        "dst_uuid": edge.dst_uuid,
        "relation": edge.relation,
        "event_ns": edge.event_ns,
    }


def evidence_view(card, offset=0, limit=None):
    """证据按邻居、事件或实体分页；原始记录保持不变。"""
    limit = (
        agent_defaults()["tool_limits"]["read_records"]["record_members_per_page"]
        if limit is None
        else limit
    )
    if type(offset) is not int or type(limit) is not int or offset < 0 or limit < 1:
        raise ContractError("invalid_card_page")
    view = copy.deepcopy(card)
    for key in ("raw_refs", "query_id", "artifact_hash", "query_hash"):
        view.pop(key, None)
    observation = view["observation"]
    observation.pop("profile_hash", None)
    if "neighbors" in observation:
        unit, records = "neighbors", observation["neighbors"]
        selected = records[offset : offset + limit]
        ids = {e for item in selected for e in item["event_ids"]}
        edges = [e for e in observation.get("events", []) if e["event_id"] in ids]
        observation["neighbors"] = selected
    elif observation.get("events"):
        unit, records = "events", observation["events"]
        edges = records[offset : offset + limit]
    else:
        unit, records = "entities", observation.get("entities", [])
        edges = []
    if offset > len(records):
        raise ContractError("card_offset_exceeds_member_count")
    if unit == "entities":
        nodes = records[offset : offset + limit]
    else:
        endpoints = {n for e in edges for n in (e["src_uuid"], e["dst_uuid"])}
        nodes = [
            n for n in observation.get("entities", []) if n["node_uuid"] in endpoints
        ]
    observation["entities"] = nodes
    if "events" in observation:
        observation["events"] = edges
    view["node_uuids"] = [n["node_uuid"] for n in nodes]
    view["edge_ids"] = [e["event_id"] for e in edges]
    # 覆盖元数据也只描述展示成员，不能残留整张卡的UUID列表。
    for key in ("node_uuids", "edge_ids"):
        if key in observation:
            observation[key] = view[key]
    view["page"] = {
        "query_id": card["record_id"] + ":members",
        "offset": offset,
        "limit": limit,
        "unit": unit,
        "total": len(records),
        "start": offset + 1 if records[offset : offset + limit] else 0,
        "end": min(offset + limit, len(records)),
        "next_offset": offset + limit if offset + limit < len(records) else None,
    }
    coverage = card.get("coverage", {})
    if coverage.get("unit") == unit and coverage.get("query_id"):
        # 成员来自原查询页；沿原查询坐标记展示范围，避免把第二次读取算成新集合。
        base = max(0, coverage.get("start", 1) - 1)
        view["page"].update(
            query_id=coverage["query_id"],
            total=coverage["total"],
            start=base + offset + 1 if records[offset : offset + limit] else 0,
            end=base + min(offset + limit, len(records)),
        )
    view.pop("coverage", None)
    return view


# 输入：tools：本轮实际允许使用的模型工具合同列表。
#       prompt_view：是否生成提示词中使用的精简 schema 展示；默认 False。
# 返回：公共单动作 JSON schema，只要求 decision_summary 和 action。
def model_schema(tools, *, prompt_view=False):
    """模型只选择一个动作，读取与记忆写入共享实际注册合同。"""
    return {
        "type": "object",
        "properties": {
            "decision_summary": {"type": "string", "minLength": 1},
            "action": {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {
                            "tool_name": {"const": tool["name"]},
                            "arguments": (
                                {
                                    "type": "object",
                                    "description": "Use selected tool parameters.",
                                }
                                if prompt_view
                                else tool["parameters"]
                            ),
                        },
                        "required": ["tool_name", "arguments"],
                        "additionalProperties": False,
                    }
                    for tool in tools
                ]
            },
        },
        "required": ["decision_summary", "action"],
        "additionalProperties": False,
    }
