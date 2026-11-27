"""交互合同：图实体、任务、工具、证据与异常卡片、记忆操作和决策；不执行调查逻辑。"""


from __future__ import annotations

from typing import Any, Literal
import copy

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import TypedDict

from apt_detection_agent.environment.tools.feedback import ContractError
from storage import agent_defaults

CLOSED_CASE_STATUSES = frozenset(
    {"closed_benign", "closed_inconclusive", "closed_malicious"}
)
TERMINAL_CASE_STATUSES = CLOSED_CASE_STATUSES


# ── 基础类型与任务预算 ──
class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Node(Contract):
    node_uuid: str = Field(pattern=r"^node:.+")
    node_type: str
    attributes: dict = Field(default_factory=dict)


class Edge(Contract):
    edge_id: str = Field(pattern=r"^edge:.+")
    src_uuid: str = Field(pattern=r"^node:.+")
    dst_uuid: str = Field(pattern=r"^node:.+")
    relation: str
    event_ns: int
    source_row_key: str


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Budgets(Contract):
    policy_decision_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["policy_decision_limit"],
        gt=0,
    )
    tool_call_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["tool_call_limit"],
        gt=0,
    )
    total_input_token_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["total_input_token_limit"],
        gt=0,
    )
    tool_output_byte_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["tool_output_byte_limit"],
        gt=0,
    )
    retrieved_node_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["retrieved_node_limit"],
        gt=0,
    )
    retrieved_edge_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["retrieved_edge_limit"],
        gt=0,
    )
    consecutive_rejection_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"][
            "consecutive_rejection_limit"
        ],
        gt=0,
    )
    window_action_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["window_action_limit"],
        gt=0,
    )


def default_tool_limits():
    return agent_defaults()["tool_limits"]


AGENT_WINDOW_NS = 900_000_000_000


def task_inputs(task: dict) -> dict:
    """执行额度可在续跑时调整，不改变数据、模型或窗口输入。"""
    return {key: value for key, value in task.items() if key != "budgets"}


class ToolExecution(Contract):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, strict=True)

    replay_events_per_read: int = Field(
        default_factory=lambda: agent_defaults()["tool_execution"][
            "replay_events_per_read"
        ],
        gt=0,
    )
    neighbor_query_events_per_read: int = Field(
        default_factory=lambda: agent_defaults()["tool_execution"][
            "neighbor_query_events_per_read"
        ],
        gt=0,
    )
    neighbor_event_example_limit: int = Field(
        default_factory=lambda: agent_defaults()["tool_execution"][
            "neighbor_event_example_limit"
        ],
        gt=0,
    )


class EpisodeTask(Contract):
    run_id: str
    partition: str
    host: str
    platform: str | None = Field(default=None, min_length=1)
    split_role: Literal["agent_train", "agent_test"]
    start_ns: int
    end_ns: int
    interval_ns: Literal[900_000_000_000] = AGENT_WINDOW_NS
    tool_limits: dict[str, dict[str, int]] = Field(default_factory=default_tool_limits)
    tool_execution: ToolExecution = Field(default_factory=ToolExecution)
    budgets: Budgets = Field(default_factory=Budgets)
    resource_hashes: dict[str, str]
    frozen_config_hash: str | None = None
    frozen_inventory_path: str | None = None
    public_freeze_receipt: str | None = None
    source_checkpoint_hash: str | None = None
    initial_environment_ref: str | None = None
    initial_memory_hash: str | None = None
    initial_visible_until_exclusive: int | None = None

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
class ToolCall(Contract):
    tool_name: str
    arguments: dict


class ToolSpec(Contract):
    name: str
    description: str
    category: Literal["detector", "provenance", "memory_read", "control"]
    input_schema: dict
    output_schema: dict = Field(default_factory=lambda: {"type": "object"})


# ── 证据与异常卡片 ──
class EvidenceCard(Contract):
    record_id: str
    kind: Literal["evidence"] = "evidence"
    query_id: str
    produced_by_call_id: str
    event_time_min: int | None
    event_time_max: int | None
    visible_until_exclusive: int
    source: str
    node_uuids: list[str]
    edge_ids: list[str]
    observation: dict
    raw_refs: list[str]
    coverage: dict
    data_quality: str = "complete"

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


class AnomalyCard(Contract):
    record_id: str
    kind: Literal["anomaly"] = "anomaly"
    produced_by_call_id: str
    detector_id: str
    template_id: str
    granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
    anomaly_view: str
    event_time_min: int
    event_time_max: int
    visible_until_exclusive: int
    raw_score: float
    is_anomalous: bool = True
    calibrated_percentile: float | None = Field(ge=0, le=1)
    threshold: float | None
    node_uuids: list[str]
    edge_ids: list[str]
    raw_refs: list[str]
    observation: str
    known_limits: list[str] = ["Anomaly score is not maliciousness."]
    artifact_hash: str

    @model_validator(mode="after")
    def visible_event_bounds(self):
        if (
            not self.event_time_min
            <= self.event_time_max
            < self.visible_until_exclusive
        ):
            raise ContractError("anomaly_event_lies_outside_exclusive_visibility")
        return self


class IncidentAlert(Contract):
    alert_id: str
    case_id: str
    status: Literal["active", "retracted"] = "active"
    dataset: str
    emitted_at: int
    updated_at: int
    predicted_malicious_nodes: list[str]
    evidence_edges: list[Edge]
    anchor_nodes: list[str]
    evidence_refs: list[str] = Field(min_length=1)
    affected_host: str
    summary: str
    techniques: list[str] = Field(default_factory=list)
    version: int = 1


class ToolFeedback(TypedDict):
    """所有新调用的执行事实；历史产物可缺失，不能补造。"""

    code: str
    field: str | None
    message: str
    requested_action: Any
    visible_until_exclusive: int
    tool_executed: bool
    memory_committed: bool


class ToolResult(Contract):
    feedback: ToolFeedback | None = None
    call_id: str
    tool_name: str
    status: Literal["ok", "invalid", "budget_exceeded", "not_ready", "tool_error"]
    visible_until_exclusive: int
    state_version_before: int
    state_version_after: int
    payload: dict = Field(default_factory=dict)
    anomaly_card_ids: list[str] = Field(default_factory=list)
    evidence_card_ids: list[str] = Field(default_factory=list)
    page: dict = Field(
        default_factory=lambda: {"next_page_token": None, "truncated": False}
    )
    usage: dict = Field(default_factory=dict)
    artifact_refs: list[str] = Field(default_factory=list)
    error: str | None = None


# ── 记忆操作参数 ──
class Trigger(Contract):
    type: Literal["entity_activity", "time_deadline"]
    node_uuid: str | None = None
    review_at: int | None = None


class PublicMemoryArgs(Contract):
    case_id: str
    operation: str
    data: dict


class MemoryOp(Contract):
    op: Literal["manage_case", "update_investigation", "manage_alert"]
    arguments: PublicMemoryArgs
    evidence_refs: list[str] = Field(default_factory=list)
    anomaly_refs: list[str] = Field(default_factory=list)


# ── 模型决策合同 ──
class InternalDecisionEnvelope(Contract):
    decision_id: str = ""
    focus_case_id: str | None = None
    decision_summary: str
    memory_ops: list[MemoryOp] = Field(default_factory=list)
    action: ToolCall


# ── 展示层：不可变卡片的分页视图 ──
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
