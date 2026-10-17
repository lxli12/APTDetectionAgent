"""节点、事件、调查任务、工具调用、证据与告警的数据合同。"""

from __future__ import annotations

from typing import Annotated, Literal, Union
import copy

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator


# 定义不可变交互契约的基础类型。
class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# 描述原始溯源节点。
class Node(Contract):
    node_uuid: str = Field(pattern=r"^node:.+")
    node_type: str
    attributes: dict = Field(default_factory=dict)


# 描述原始审计事件边。
class Edge(Contract):
    edge_id: str = Field(pattern=r"^edge:.+")
    src_uuid: str = Field(pattern=r"^node:.+")
    dst_uuid: str = Field(pattern=r"^node:.+")
    relation: str
    event_ns: int
    source_row_key: str


# 拒绝未声明的交互字段。
class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# 声明调查执行的时间、调用、检索及上下文预算。
class Budgets(Contract):
    max_policy_decisions: int = Field(default=200, gt=0)
    max_total_tool_calls: int = Field(default=300, gt=0)
    max_input_tokens: int = Field(default=200000, gt=0)
    max_tool_output_bytes: int = Field(default=50000000, gt=0)
    max_unique_nodes_retrieved: int = Field(default=20000, gt=0)
    max_unique_edges_retrieved: int = Field(default=50000, gt=0)
    max_consecutive_invalid: int = Field(default=5, gt=0)


# 返回各工具默认的结果数量上限。
def default_tool_limits():
    return {
        "query_detector": {"top_k": 100},
        "scan_statistical_anomalies": {"top_k": 100},
        "sample_background": {"sample_size": 100},
        "inspect_entity": {"limit": 100},
        "get_entity_timeline": {"limit": 100},
        "trace_provenance": {"max_depth": 1, "node_limit": 200, "edge_limit": 100},
        "compare_baseline": {"limit": 100},
        "search_observed_entities": {"limit": 100},
        "search_attack_knowledge": {"top_k": 10},
        "expand_attack_relations": {"depth": 1, "limit": 20},
        "fetch_evidence": {"limit": 100},
        "fetch_anomalies": {"limit": 100},
        "fetch_knowledge": {"limit": 100},
    }


AGENT_WINDOW_NS = 900_000_000_000
ENVIRONMENT_VERSION = "apt-stream-env-v1"


# 定义一次回放调查的分区、时间范围和冻结资源。
class EpisodeTask(Contract):
    environment_version: Literal["apt-stream-env-v1"] = ENVIRONMENT_VERSION
    run_id: str
    partition: str
    host: str
    platform: str | None = Field(default=None, min_length=1)
    split_role: Literal["agent_train", "agent_test"]
    start_ns: int
    end_ns: int
    short_horizon_ns: int = Field(default=3_600_000_000_000, gt=0)
    interval_ns: Literal[900_000_000_000] = AGENT_WINDOW_NS
    tool_limits: dict[str, dict[str, int]] = Field(default_factory=default_tool_limits)
    budgets: Budgets = Field(default_factory=Budgets)
    resource_hashes: dict[str, str]
    seed: int = 0
    background_interval_decisions: int = Field(default=10, ge=2)
    frozen_config_hash: str | None = None
    frozen_inventory_path: str | None = None
    public_freeze_receipt: str | None = None
    source_checkpoint_hash: str | None = None
    initial_environment_ref: str | None = None
    initial_memory_hash: str | None = None
    initial_visible_until_exclusive: int | None = None

    # 检查任务时间边界及相关约束。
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
            raise ValueError("task must freeze complete positive tool limits")
        if (
            self.tool_limits["trace_provenance"]["max_depth"] != 1
            or self.tool_limits["expand_attack_relations"]["depth"] != 1
        ):
            raise ValueError("relationship expansion is one hop per call")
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
            raise ValueError(
                "continuation requires all public initial-state references"
            )
        if self.end_ns <= self.start_ns:
            raise ValueError("invalid episode bounds")
        if self.start_ns % AGENT_WINDOW_NS or self.end_ns % AGENT_WINDOW_NS:
            raise ValueError("episode bounds must align to UTC quarter-hour windows")
        if self.initial_visible_until_exclusive is not None and (
            self.initial_visible_until_exclusive % AGENT_WINDOW_NS
            or not self.start_ns <= self.initial_visible_until_exclusive <= self.end_ns
        ):
            raise ValueError(
                "continuation visibility must be an aligned episode boundary"
            )
        if self.split_role == "agent_test" and not self.frozen_config_hash:
            raise ValueError("test requires frozen experiment")
        return self


# 封装工具名称与调用参数。
class ToolCall(Contract):
    tool_name: str
    arguments: dict
    basis_refs: list[str] = Field(default_factory=list)
    expected_information: str = ""
    workflow_phase: str | None = None
    target_level: str | None = None
    temporal_scope: str | None = None
    knowledge_level: str | None = None


# 声明工具参数、结果上限和允许的调用范围。
class ToolSpec(Contract):
    name: str
    version: str = "2"
    description: str
    category: Literal["detector", "provenance", "knowledge", "memory_read", "control"]
    allowed_phases: list[str] = Field(default_factory=list)
    target_levels: list[str] = Field(min_length=1)
    temporal_scopes: list[str] = Field(min_length=1)
    read_only: bool = True
    input_schema: dict
    output_schema: dict = Field(default_factory=lambda: {"type": "object"})
    preconditions: list[str] = Field(default_factory=list)
    cost_model: dict = Field(default_factory=lambda: {"attempts": 1})
    cache_policy: Literal["none", "pure", "prefix_state"] = "pure"
    truncation_policy: dict = Field(default_factory=lambda: {"max_page": 100})
    failure_modes: list[str] = ["invalid", "budget_exceeded", "not_ready", "tool_error"]

    # 生成可向策略公开的工具说明。
    def descriptor(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


# 保存可追溯到原始节点与事件的调查证据。
class EvidenceCard(Contract):
    evidence_id: str
    query_id: str
    produced_by_call_id: str
    basis_refs: list[str]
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

    # 检查证据事件是否落在已释放的时间前缀内。
    @model_validator(mode="after")
    def visible_event_bounds(self):
        lo, hi = self.event_time_min, self.event_time_max
        if (lo is None) != (hi is None):
            raise ValueError("empty event bounds must both be null")
        if lo is not None and not lo <= hi < self.visible_until_exclusive:
            raise ValueError("evidence event lies outside exclusive visibility")
        if self.edge_ids and lo is None:
            raise ValueError("raw edge evidence requires actual event bounds")
        return self


# 保存检测器异常线索及其源事件关联。
class AnomalyCard(Contract):
    anomaly_id: str
    produced_by_call_id: str
    detector_id: str
    template_id: str
    granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
    anomaly_view: str
    event_time_min: int
    event_time_max: int
    visible_until_exclusive: int
    raw_score: float
    calibrated_percentile: float = Field(ge=0, le=1)
    threshold: float
    node_uuids: list[str]
    edge_ids: list[str]
    raw_refs: list[str]
    observation: str
    known_limits: list[str] = ["Anomaly score is not maliciousness."]
    artifact_hash: str

    # 检查异常卡时间是否满足可见性边界。
    @model_validator(mode="after")
    def visible_event_bounds(self):
        if (
            not self.event_time_min
            <= self.event_time_max
            < self.visible_until_exclusive
        ):
            raise ValueError("anomaly event lies outside exclusive visibility")
        return self


# 保存通用知识内容与检索来源。
class KnowledgeCard(Contract):
    model_config = ConfigDict(extra="forbid", frozen=True)
    knowledge_id: str
    attack_id: str
    object_type: str
    name: str
    description: str = ""
    parent_id: str | None = None
    tactics: list[str] = Field(default_factory=list)
    platforms: list[str] = Field(default_factory=list)
    data_components: list[str] = Field(default_factory=list)
    matched_fields: list[str] = Field(default_factory=list)
    retrieval_path: list[str] = Field(default_factory=list)
    source_object_ids: list[str] = Field(min_length=1)
    knowledge_version: str
    source_refs: list[str] = Field(min_length=1)
    limitations: list[str] = Field(
        default_factory=lambda: ["generic knowledge; not evidence for this run"]
    )
    produced_by_call_id: str
    query_hash: str


# 描述案件告警、涉事节点和支撑证据。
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


# 统一工具执行状态与返回数据结构。
class ToolResult(Contract):
    call_id: str
    tool_name: str
    tool_version: str
    status: Literal["ok", "invalid", "budget_exceeded", "not_ready", "tool_error"]
    visible_until_exclusive: int
    state_version_before: int
    state_version_after: int
    payload: dict = Field(default_factory=dict)
    anomaly_card_ids: list[str] = Field(default_factory=list)
    knowledge_card_ids: list[str] = Field(default_factory=list)
    evidence_card_ids: list[str] = Field(default_factory=list)
    page: dict = Field(default_factory=lambda: {"cursor": None, "truncated": False})
    usage: dict = Field(default_factory=dict)
    artifact_refs: list[str] = Field(default_factory=list)
    error: str | None = None


# 定义结构化决策、案件记忆操作与调查动作的参数模型。


# 声明创建案件所需的种子实体与调查问题。
class CaseArgs(Contract):
    case_id: str
    seed_entities: list[str] = Field(default_factory=list)
    candidate_id: str | None = None
    priority: int = Field(default=0, ge=0, le=10)
    question: str = ""


# 声明案件中的候选实体及其关联信息。
class CandidateArgs(Contract):
    candidate_id: str
    node_uuids: list[str] = Field(default_factory=list)
    case_id: str | None = None
    reason: str = ""
    review_at: int | None = None


# 声明调查假设及其证据依据。
class HypothesisArgs(Contract):
    case_id: str
    hypothesis_id: str
    kind: Literal["attack", "benign"]
    claim: str
    status: Literal["open", "weakened", "supported", "rejected"] = "open"
    unresolved_questions: list[str] = Field(default_factory=list)


# 描述等待期间可唤醒案件的触发条件。
class Trigger(Contract):
    type: Literal["entity_activity", "attribute_match", "time_deadline", "relation"]
    node_uuid: str | None = None
    field: str | None = None
    value_hash: str | None = None
    review_at: int | None = None
    relation: str | None = None


# 描述待解决的信息缺口和后续调查条件。
class GapArgs(Contract):
    case_id: str
    gap_id: str
    question: str = ""
    frontier_entities: list[str] = Field(default_factory=list)
    expected_relations: list[str] = Field(default_factory=list)
    wait_until: int | None = None
    wake_triggers: list[Trigger] = Field(default_factory=list)
    status: Literal["open", "resolved"] = "open"


# 声明要关联到案件的知识记录。
class AttachKnowledgeArgs(Contract):
    case_id: str
    reason: str


# 约束工具调用及其工作流、时间和知识范围。
class StructuredAction(ToolCall):
    workflow_phase: Literal[
        "bootstrap",
        "monitor",
        "triage",
        "investigate",
        "explain",
        "corroborate",
        "decide",
        "wait",
    ]
    target_level: Literal[
        "window",
        "candidate_set",
        "entity",
        "event",
        "local_subgraph",
        "causal_path",
        "case",
    ]
    temporal_scope: Literal[
        "current_window", "short_horizon", "case_lifetime", "normal_baseline"
    ]
    knowledge_level: Literal[
        "none", "tactic", "technique", "sub_technique", "data_component", "observable"
    ]


# 声明案件生命周期变更及其原因。
class LifecycleArgs(Contract):
    case_id: str
    reason: str
    review_at: int | None = None
    wake_triggers: list[Trigger] = Field(default_factory=list)
    insufficient_evidence_boundary: str | None = None


# 描述候选实体的调查判断与证据引用。
class AssessmentArgs(Contract):
    case_id: str
    claim: str
    relation: Literal[
        "supporting",
        "refuting",
        "conflicting",
        "unresolved",
        "relevant",
        "irrelevant",
        "needs_corroboration",
    ]
    hypothesis_id: str | None = None


# 声明临时判断的节点集合与依据。
class ProvisionalArgs(Contract):
    case_id: str
    provisional_malicious_nodes: list[str]
    provisional_incident_status: Literal[
        "unresolved", "suspected", "likely_benign", "ready_to_alert"
    ]
    unresolved_gaps: list[str] = Field(default_factory=list)


# 声明告警内容及支撑证据。
class AlertArgs(Contract):
    case_id: str
    alert_id: str
    predicted_malicious_nodes: list[str] = Field(default_factory=list)
    evidence_edge_ids: list[str] = Field(default_factory=list)
    anchor_nodes: list[str] = Field(default_factory=list)
    summary: str
    techniques: list[str] = Field(default_factory=list)


# 声明合并案件的来源与目标。
class MergeArgs(Contract):
    case_id: str
    other_case_id: str
    reason: str


# 声明拆分案件时的新案件及实体归属。
class SplitArgs(Contract):
    case_id: str
    new_case_id: str
    node_uuids: list[str]
    reason: str


# 描述案件叙事及其证据引用。
class StoryArgs(Contract):
    case_id: str
    story_edge_id: str
    source_ref: str
    target_ref: str
    relation: Literal["precedes", "executed", "read", "wrote", "connected", "supports"]
    edge_id: str | None = None
    inferred: bool = False
    unresolved_gap_id: str | None = None


# 记录调查中的冲突判断或矛盾证据。
class ConflictArgs(Contract):
    case_id: str
    conflict_index: int = Field(ge=0)
    resolution: str


# 描述候选调查动作与选择理由。
class ChoiceArgs(Contract):
    template_id: str
    reason: str


# Actual discriminated union: each operation has typed arguments and rejects SQL,
# arbitrary patches, misspelled arguments, or fields from another operation.
# 为每种记忆操作绑定严格参数模型，再生成带操作判别字段的联合类型。
OP_ARGS = {
    "attach_knowledge": AttachKnowledgeArgs,
    "append_story_edge": StoryArgs,
    "resolve_conflict": ConflictArgs,
    "create_candidate": CandidateArgs,
    "ignore_candidate": CandidateArgs,
    "defer_candidate": CandidateArgs,
    "attach_candidate": CandidateArgs,
    "open_case": CaseArgs,
    "set_focus_case": CaseArgs,
    "create_hypothesis": HypothesisArgs,
    "revise_hypothesis": HypothesisArgs,
    "add_benign_alternative": HypothesisArgs,
    "add_causal_gap": GapArgs,
    "resolve_causal_gap": GapArgs,
    "add_or_resolve_causal_gap": GapArgs,
    "defer_case": LifecycleArgs,
    "close_case": LifecycleArgs,
    "reopen_case": LifecycleArgs,
    "resume_case": LifecycleArgs,
    "set_wake_trigger": LifecycleArgs,
    "set_review_at": LifecycleArgs,
    "record_anomaly_assessment": AssessmentArgs,
    "record_evidence_assessment": AssessmentArgs,
    "update_case_assessment": ProvisionalArgs,
    "add_or_remove_provisional_node": ProvisionalArgs,
    "emit_alert": AlertArgs,
    "update_alert": AlertArgs,
    "retract_alert": AlertArgs,
    "merge_cases": MergeArgs,
    "split_case": SplitArgs,
    "record_detector_choice": ChoiceArgs,
}
models = []
for name, args in OP_ARGS.items():
    models.append(
        create_model(
            name.title().replace("_", "") + "Op",
            __base__=Contract,
            op=(Literal[name], ...),
            arguments=(args, ...),
            evidence_refs=(list[str], Field(default_factory=list)),
            anomaly_refs=(list[str], Field(default_factory=list)),
            knowledge_refs=(list[str], Field(default_factory=list)),
        )
    )
MemoryOp = Annotated[Union[tuple(models)], Field(discriminator="op")]


# 封装一次决策的摘要、记忆操作和下一步动作。
class DecisionEnvelope(Contract):
    schema_version: Literal["2"] = "2"
    decision_id: str
    focus_case_id: str | None = None
    decision_summary: str
    memory_ops: list[MemoryOp] = Field(default_factory=list)
    next_action: StructuredAction


PHASE_MEMORY_OPS = {
    "BOOTSTRAP": {"record_detector_choice"},
    "MONITOR": {"resume_case", "create_candidate", "set_focus_case"},
    "TRIAGE": {
        "create_candidate",
        "ignore_candidate",
        "defer_candidate",
        "open_case",
        "attach_candidate",
        "set_focus_case",
        "close_case",
    },
    "INVESTIGATE": {
        "set_focus_case",
        "create_hypothesis",
        "revise_hypothesis",
        "add_benign_alternative",
        "add_causal_gap",
        "add_or_resolve_causal_gap",
        "record_anomaly_assessment",
        "record_detector_choice",
    },
    "EXPLAIN": {
        "attach_knowledge",
        "create_hypothesis",
        "revise_hypothesis",
        "add_benign_alternative",
        "add_causal_gap",
        "set_focus_case",
    },
    "CORROBORATE": {
        "record_evidence_assessment",
        "revise_hypothesis",
        "resolve_causal_gap",
        "add_or_resolve_causal_gap",
        "append_story_edge",
        "resolve_conflict",
        "update_case_assessment",
        "add_or_remove_provisional_node",
        "set_focus_case",
    },
    "DECIDE": {
        "defer_case",
        "close_case",
        "merge_cases",
        "split_case",
        "emit_alert",
        "update_alert",
        "retract_alert",
        "update_case_assessment",
        "add_or_remove_provisional_node",
        "set_focus_case",
    },
    "WAIT": {
        "set_wake_trigger",
        "set_review_at",
        "defer_case",
        "close_case",
        "ignore_candidate",
        "defer_candidate",
        "emit_alert",
        "update_alert",
        "retract_alert",
    },
}


def card_view(card, offset=0, limit=20):
    """模型可见卡片；原始卡保持不变。证据按边分页，保留端点属性和时间。"""
    view = copy.deepcopy(card)
    for key in ("raw_refs", "query_id", "artifact_hash"):
        view.pop(key, None)
    observation = view.get("observation")
    if (
        "evidence_id" in view
        and isinstance(observation, dict)
        and "edges" in observation
    ):
        edges = observation["edges"]
        if type(offset) is not int or type(limit) is not int or offset < 0 or limit < 1:
            raise ValueError("invalid card page")
        if offset > len(edges):
            raise ValueError("card offset exceeds edge count")
        selected = edges[offset : offset + limit]
        endpoints = {e[k] for e in selected for k in ("src_uuid", "dst_uuid")}
        nodes = observation.get("nodes", [])
        # 无边的实体查询仍保留节点属性，不把无边误认为无证据。
        nodes = [n for n in nodes if not edges or n["node_uuid"] in endpoints]
        view["observation"] = {"nodes": nodes, "edges": selected}
        view["node_uuids"] = [n["node_uuid"] for n in nodes]
        view["edge_ids"] = [e["edge_id"] for e in selected]
        view["page"] = {
            "offset": offset,
            "limit": limit,
            "total_edges": len(edges),
            "next_offset": (
                offset + len(selected) if offset + len(selected) < len(edges) else None
            ),
        }
    return view
