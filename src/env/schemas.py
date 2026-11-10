"""交互合同：图实体、任务、工具、三类卡片、记忆操作和决策；不执行调查逻辑。"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union
import copy

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator
from typing_extensions import TypedDict

from env.tools.feedback import ContractError
from storage import agent_defaults

CLOSED_CASE_STATUSES = frozenset({"closed_benign", "closed_inconclusive"})
TERMINAL_CASE_STATUSES = CLOSED_CASE_STATUSES | {"merged"}


# State requirements are shared by the model view and transition validator.
PHASE_REQUIREMENTS = {
    "investigate": ["focused_case"],
    "explain": ["focused_case", "prior_evidence_or_open_case_gap"],
    "corroborate": ["focused_case", "case_hypothesis"],
    "decide": ["focused_case"],
}
INVESTIGATION_BASIS_TOOLS = frozenset(
    {"trace_provenance", "get_entity_timeline", "compare_normal_profile"}
)


TEMPORAL_SCOPE_RULES = {
    "current_window": "The current released window only.",
    "short_horizon": "Released data within short_horizon_ns of the visible frontier.",
    "case_lifetime": "From focus_case.event_time_start to the visible frontier; requires a focus case.",
    "released_history": "All selected source dates in the released run prefix, across cases; excludes unselected intervals and future data.",
    "normal_baseline": "Frozen normal-training reference, not incident history.",
}
HISTORY_QUERY_TOOLS = frozenset(
    {
        "inspect_entity",
        "get_entity_timeline",
        "trace_provenance",
        "search_observed_entities",
    }
)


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
    phase_action_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["phase_action_limit"],
        gt=0,
    )


def default_tool_limits():
    return agent_defaults()["tool_limits"]


AGENT_WINDOW_NS = 900_000_000_000


def task_inputs(task: dict) -> dict:
    """执行额度可在续跑时调整，不改变数据、模型或窗口输入。"""
    return {key: value for key, value in task.items() if key != "budgets"}


class EpisodeTask(Contract):
    run_id: str
    partition: str
    host: str
    platform: str | None = Field(default=None, min_length=1)
    split_role: Literal["agent_train", "agent_test"]
    start_ns: int
    end_ns: int
    short_horizon_ns: int = Field(
        default_factory=lambda: agent_defaults()["short_horizon_ns"], gt=0
    )
    interval_ns: Literal[900_000_000_000] = AGENT_WINDOW_NS
    tool_limits: dict[str, dict[str, int]] = Field(default_factory=default_tool_limits)
    budgets: Budgets = Field(default_factory=Budgets)
    resource_hashes: dict[str, str]
    seed: int = 0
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
        if (
            self.tool_limits["trace_provenance"]["max_depth"] != 1
            or self.tool_limits["expand_attack_relations"]["depth"] != 1
        ):
            raise ContractError("relationship_expansion_is_one_hop_per_call")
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
    basis_refs: list[str] = Field(
        default_factory=list,
        description="Action justification: IDs from context.references.basis_refs only. Retrieval targets belong in arguments, not here. Omit when no basis is needed.",
    )
    expected_information: str = ""
    workflow_phase: str | None = None
    target_level: str | None = None
    temporal_scope: str | None = None
    knowledge_level: str | None = None


class ToolSpec(Contract):
    name: str
    description: str
    category: Literal["detector", "provenance", "knowledge", "memory_read", "control"]
    allowed_phases: list[str] = Field(default_factory=list)
    target_levels: list[str] = Field(min_length=1)
    temporal_scopes: list[str] = Field(min_length=1)
    input_schema: dict
    output_schema: dict = Field(default_factory=lambda: {"type": "object"})

    def model_descriptor(self):
        """Only actionable contract fields; execution bookkeeping stays private."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.input_schema,
            "returns": self.output_schema,
            "allowed_phases": [phase.lower() for phase in self.allowed_phases],
            "target_levels": self.target_levels,
            "temporal_scopes": self.temporal_scopes,
        }


# ── 观测、异常和知识卡片 ──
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
    knowledge_card_ids: list[str] = Field(default_factory=list)
    evidence_card_ids: list[str] = Field(default_factory=list)
    page: dict = Field(default_factory=lambda: {"cursor": None, "truncated": False})
    usage: dict = Field(default_factory=dict)
    artifact_refs: list[str] = Field(default_factory=list)
    error: str | None = None


# ── 记忆操作参数 ──
class CaseArgs(Contract):
    case_id: str
    seed_entities: list[str] = Field(default_factory=list)
    candidate_id: str | None = None
    priority: int = Field(default=0, ge=0, le=10)
    question: str = ""


class CandidateArgs(Contract):
    candidate_id: str
    node_uuids: list[str] = Field(default_factory=list)
    case_id: str | None = None
    reason: str = ""
    review_at: int | None = None


class HypothesisArgs(Contract):
    case_id: str
    hypothesis_id: str
    kind: Literal["attack", "benign"]
    claim: str
    status: Literal["open", "weakened", "supported", "rejected"] = "open"
    unresolved_questions: list[str] = Field(default_factory=list)


class Trigger(Contract):
    type: Literal["entity_activity", "attribute_match", "time_deadline", "relation"]
    node_uuid: str | None = None
    field: str | None = None
    value_hash: str | None = None
    review_at: int | None = None
    relation: str | None = None


class GapArgs(Contract):
    case_id: str
    gap_id: str
    question: str = ""
    frontier_entities: list[str] = Field(default_factory=list)
    expected_relations: list[str] = Field(default_factory=list)
    wait_until: int | None = None
    wake_triggers: list[Trigger] = Field(default_factory=list)
    status: Literal["open", "resolved"] = "open"


class AttachKnowledgeArgs(Contract):
    case_id: str
    reason: str


class StructuredAction(ToolCall):
    workflow_phase: (
        Literal[
            "bootstrap",
            "monitor",
            "triage",
            "investigate",
            "explain",
            "corroborate",
            "decide",
            "wait",
        ]
        | None
    ) = None
    target_level: (
        Literal[
            "window",
            "candidate_set",
            "entity",
            "event",
            "local_subgraph",
            "causal_path",
            "case",
        ]
        | None
    ) = None
    temporal_scope: (
        Literal[
            "current_window",
            "short_horizon",
            "case_lifetime",
            "released_history",
            "normal_baseline",
        ]
        | None
    ) = None
    knowledge_level: (
        Literal[
            "none",
            "tactic",
            "technique",
            "sub_technique",
            "data_component",
            "observable",
        ]
        | None
    ) = None


class LifecycleArgs(Contract):
    case_id: str
    reason: str = Field(min_length=1)
    review_at: int | None = None
    wake_triggers: list[Trigger] = Field(default_factory=list)
    insufficient_evidence_boundary: str | None = Field(default=None, min_length=1)


class CloseCaseArgs(LifecycleArgs):
    outcome: Literal["benign", "inconclusive"]

    @model_validator(mode="after")
    def closure_boundary(self):
        if self.outcome == "inconclusive" and not self.insufficient_evidence_boundary:
            raise ContractError("closure_boundary_required")
        if self.outcome == "benign" and self.insufficient_evidence_boundary:
            raise ContractError("benign_closure_requires_support")
        return self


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


class ProvisionalArgs(Contract):
    case_id: str
    provisional_malicious_nodes: list[str]
    provisional_incident_status: Literal[
        "unresolved", "suspected", "likely_benign", "ready_to_alert"
    ]
    unresolved_gaps: list[str] = Field(default_factory=list)


class AlertArgs(Contract):
    case_id: str
    alert_id: str
    predicted_malicious_nodes: list[str] = Field(default_factory=list)
    evidence_edge_ids: list[str] = Field(default_factory=list)
    anchor_nodes: list[str] = Field(default_factory=list)
    summary: str
    techniques: list[str] = Field(default_factory=list)


class MergeArgs(Contract):
    case_id: str
    other_case_id: str
    reason: str


class SplitArgs(Contract):
    case_id: str
    new_case_id: str
    node_uuids: list[str]
    reason: str


class StoryArgs(Contract):
    case_id: str
    story_edge_id: str
    source_ref: str
    target_ref: str
    relation: Literal["precedes", "executed", "read", "wrote", "connected", "supports"]
    edge_id: str | None = None
    inferred: bool = False
    unresolved_gap_id: str | None = None


class ConflictArgs(Contract):
    case_id: str
    conflict_index: int = Field(ge=0)
    resolution: str


class ChoiceArgs(Contract):
    template_id: str
    reason: str


INTERNAL_OP_ARGS = {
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
    "close_case": CloseCaseArgs,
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
for name, args in INTERNAL_OP_ARGS.items():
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


# ── 模型决策合同 ──
class InternalDecisionEnvelope(Contract):
    decision_id: str = ""
    focus_case_id: str | None = None
    decision_summary: str
    memory_ops: list[MemoryOp] = Field(default_factory=list)
    next_action: StructuredAction


# ── Policy 高层调查操作；存储/index/执行细节不进入模型动作空间 ──
class EntityWakeTrigger(Contract):
    type: Literal["entity_activity"]
    node_uuid: str = Field(min_length=1)
    relation: str | None = None


class AttributeWakeTrigger(Contract):
    type: Literal["attribute_match"]
    field: str = Field(min_length=1)
    value: str | int


class DeadlineWakeTrigger(Contract):
    type: Literal["time_deadline"]
    review_at: int


WakeTrigger = Annotated[
    Union[EntityWakeTrigger, AttributeWakeTrigger, DeadlineWakeTrigger],
    Field(discriminator="type"),
]


class HypothesisChange(Contract):
    model_config = ConfigDict(
        json_schema_extra={
            "if": {
                "properties": {
                    "status": {"enum": ["supported", "rejected", "weakened"]}
                },
                "required": ["status"],
            },
            "then": {
                "required": ["evidence_refs"],
                "properties": {"evidence_refs": {"minItems": 1}},
            },
        }
    )
    kind: Literal["hypothesis"]
    action: Literal["create", "revise"]
    hypothesis_id: str
    hypothesis_kind: Literal["attack", "benign"]
    claim: str
    status: Literal["open", "weakened", "supported", "rejected"] = "open"
    unresolved_questions: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    anomaly_refs: list[str] = Field(default_factory=list)
    knowledge_refs: list[str] = Field(default_factory=list)


class EvidenceAssessmentChange(Contract):
    kind: Literal["evidence_assessment"]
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
    evidence_refs: list[str] = Field(min_length=1)
    anomaly_refs: list[str] = Field(default_factory=list)


class AnomalyAssessmentChange(Contract):
    kind: Literal["anomaly_assessment"]
    claim: str
    relation: Literal["relevant", "irrelevant", "needs_corroboration"]
    hypothesis_id: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    anomaly_refs: list[str] = Field(min_length=1)


class ProvisionalChange(Contract):
    model_config = ConfigDict(
        json_schema_extra={
            "if": {
                "properties": {
                    "provisional_incident_status": {"const": "ready_to_alert"}
                },
                "required": ["provisional_incident_status"],
            },
            "then": {
                "required": ["evidence_refs"],
                "properties": {
                    "evidence_refs": {"minItems": 1},
                    "provisional_malicious_nodes": {"minItems": 1},
                },
            },
        }
    )
    kind: Literal["provisional"]
    provisional_malicious_nodes: list[str]
    provisional_incident_status: Literal[
        "unresolved", "suspected", "likely_benign", "ready_to_alert"
    ]
    unresolved_gaps: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    anomaly_refs: list[str] = Field(default_factory=list)


class KnowledgeChange(Contract):
    kind: Literal["knowledge"]
    reason: str
    knowledge_refs: list[str] = Field(min_length=1)


CaseChange = Annotated[
    Union[
        HypothesisChange,
        EvidenceAssessmentChange,
        AnomalyAssessmentChange,
        ProvisionalChange,
        KnowledgeChange,
    ],
    Field(discriminator="kind"),
]


class UpdateCaseArgs(Contract):
    case_id: str
    changes: list[CaseChange] = Field(min_length=1)


class AddGapArgs(Contract):
    action: Literal["add"]
    case_id: str
    gap_id: str
    question: str = Field(min_length=1)
    frontier_entities: list[str] = Field(default_factory=list)
    expected_relations: list[str] = Field(default_factory=list)
    wait_until: int | None = None
    wake_triggers: list[WakeTrigger] = Field(default_factory=list)


class ResolveGapArgs(Contract):
    action: Literal["resolve"]
    case_id: str
    gap_id: str


GapOperationArgs = Annotated[
    Union[AddGapArgs, ResolveGapArgs], Field(discriminator="action")
]


class DeferCaseArgs(Contract):
    model_config = ConfigDict(
        json_schema_extra={
            "anyOf": [
                {
                    "required": ["review_at"],
                    "properties": {"review_at": {"type": "integer"}},
                },
                {
                    "required": ["wake_triggers"],
                    "properties": {"wake_triggers": {"minItems": 1}},
                },
            ]
        }
    )
    action: Literal["defer"]
    case_id: str
    reason: str = Field(min_length=1)
    review_at: int | None = None
    wake_triggers: list[WakeTrigger] = Field(default_factory=list)
    insufficient_evidence_boundary: str | None = Field(default=None, min_length=1)


class ResumeCaseArgs(Contract):
    action: Literal["resume", "reopen"]
    case_id: str
    reason: str = Field(min_length=1)


CaseLifecycleArgs = Annotated[
    Union[DeferCaseArgs, ResumeCaseArgs], Field(discriminator="action")
]


class BenignCloseArgs(Contract):
    case_id: str
    reason: str = Field(min_length=1)
    outcome: Literal["benign"]


class InconclusiveCloseArgs(Contract):
    case_id: str
    reason: str = Field(min_length=1)
    outcome: Literal["inconclusive"]
    insufficient_evidence_boundary: str = Field(min_length=1)


PublicCloseArgs = Annotated[
    Union[BenignCloseArgs, InconclusiveCloseArgs], Field(discriminator="outcome")
]


OP_ARGS = {
    "open_case": CaseArgs,
    "update_case": UpdateCaseArgs,
    "add_or_resolve_gap": GapOperationArgs,
    "defer_or_resume_case": CaseLifecycleArgs,
    "close_case": PublicCloseArgs,
    "emit_alert": AlertArgs,
    "update_alert": AlertArgs,
    "retract_alert": AlertArgs,
}
public_models = []
for name, args in OP_ARGS.items():
    refs = (
        {}
        if name == "update_case"
        else {
            key: (list[str], Field(default_factory=list))
            for key in ("evidence_refs", "anomaly_refs", "knowledge_refs")
        }
    )
    public_models.append(
        create_model(
            "Public" + name.title().replace("_", "") + "Op",
            __base__=Contract,
            op=(Literal[name], ...),
            arguments=(args, ...),
            **refs,
        )
    )
for model in public_models:
    name = model.model_fields["op"].annotation.__args__[0]
    constraints = []
    if name in {"emit_alert", "update_alert", "retract_alert"}:
        constraints.append(
            {
                "required": ["evidence_refs"],
                "properties": {"evidence_refs": {"minItems": 1}},
            }
        )
    if name in {"emit_alert", "update_alert"}:
        constraints.append(
            {
                "properties": {
                    "arguments": {
                        "required": ["predicted_malicious_nodes"],
                        "properties": {"predicted_malicious_nodes": {"minItems": 1}},
                    }
                }
            }
        )
    if name == "open_case":
        constraints.append(
            {
                "properties": {
                    "arguments": {
                        "required": ["seed_entities"],
                        "properties": {"seed_entities": {"minItems": 1}},
                    }
                }
            }
        )
        constraints.append(
            {
                "anyOf": [
                    {"required": [key], "properties": {key: {"minItems": 1}}}
                    for key in ("evidence_refs", "anomaly_refs")
                ]
                + [
                    {
                        "properties": {
                            "arguments": {
                                "required": ["candidate_id"],
                                "properties": {"candidate_id": {"type": "string"}},
                            }
                        }
                    }
                ]
            }
        )
    if name == "add_or_resolve_gap":
        constraints.append(
            {
                "if": {
                    "properties": {
                        "arguments": {"properties": {"action": {"const": "resolve"}}}
                    }
                },
                "then": {
                    "required": ["evidence_refs"],
                    "properties": {"evidence_refs": {"minItems": 1}},
                },
            }
        )
    if constraints:
        model.model_config["json_schema_extra"] = {"allOf": constraints}

PublicMemoryOp = Annotated[Union[tuple(public_models)], Field(discriminator="op")]


class DecisionEnvelope(Contract):
    decision_id: str = ""
    focus_case_id: str | None = None
    decision_summary: str
    memory_ops: list[PublicMemoryOp] = Field(default_factory=list)
    next_action: StructuredAction


def decision_schema(registry=None):
    """One public contract for prompts, structured responses and request validation."""
    schema = DecisionEnvelope.model_json_schema()
    if registry is not None:
        schema["properties"]["next_action"] = {
            "allOf": [
                schema["properties"]["next_action"],
                {
                    "oneOf": [
                        {
                            "properties": {
                                "tool_name": {"const": spec.name},
                                "arguments": spec.input_schema,
                                **(
                                    {"basis_refs": {"minItems": 1}}
                                    if spec.name in INVESTIGATION_BASIS_TOOLS
                                    else {}
                                ),
                                "workflow_phase": {
                                    "enum": [
                                        None,
                                        *[p.lower() for p in spec.allowed_phases],
                                    ]
                                },
                                "target_level": {"enum": [None, *spec.target_levels]},
                                "temporal_scope": {
                                    "enum": [None, *spec.temporal_scopes]
                                },
                                "knowledge_level": {
                                    "enum": (
                                        [
                                            "tactic",
                                            "technique",
                                            "sub_technique",
                                            "data_component",
                                            "observable",
                                        ]
                                        if spec.category == "knowledge"
                                        else (
                                            [
                                                None,
                                                "none",
                                                "tactic",
                                                "technique",
                                                "sub_technique",
                                                "data_component",
                                                "observable",
                                            ]
                                            if spec.name == "fetch_knowledge"
                                            else [None, "none"]
                                        )
                                    )
                                },
                            },
                            "required": ["tool_name", "arguments"]
                            + (
                                ["basis_refs"]
                                if spec.name in INVESTIGATION_BASIS_TOOLS
                                else []
                            )
                            + (
                                ["knowledge_level"]
                                if spec.category == "knowledge"
                                else []
                            ),
                        }
                        for spec in registry.specs.values()
                    ]
                },
            ],
        }
    if registry is not None:
        schema["properties"]["next_action"]["allOf"].extend(
            {
                "if": {
                    "properties": {
                        "tool_name": {
                            "enum": ["query_detector", "scan_statistical_anomalies"]
                        },
                        "target_level": {"const": level},
                    },
                    "required": ["tool_name", "target_level"],
                },
                "then": {
                    "properties": {
                        "arguments": {
                            "required": ["target_refs"],
                            "properties": {
                                "target_refs": {
                                    "minItems": 1,
                                    **({"maxItems": 1} if level == "entity" else {}),
                                }
                            },
                        }
                    },
                },
            }
            for level in ("entity", "local_subgraph")
        )
    return schema


# ── 展示层：不可变卡片的分页视图 ──


# ── 卡片分页展示 ──
def card_view(card, offset=0, limit=None):
    """模型可见卡片；原始卡保持不变。证据按边分页，保留端点属性和时间。"""
    if limit is None:
        limit = agent_defaults()["context"]["limits"]["card_page_size"]
    view = copy.deepcopy(card)
    for key in ("raw_refs", "query_id", "artifact_hash", "query_hash"):
        view.pop(key, None)
    if "anomaly_id" in view:
        if offset < 0 or limit < 1:
            raise ContractError("invalid_card_page")
        nodes, edges = view["node_uuids"], view["edge_ids"]
        total = max(len(nodes), len(edges))
        if offset > total:
            raise ContractError("card_offset_exceeds_member_count")
        view["node_uuids"] = nodes[offset : offset + limit]
        view["edge_ids"] = edges[offset : offset + limit]
        view["page"] = {
            "offset": offset,
            "limit": limit,
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "next_offset": offset + limit if offset + limit < total else None,
        }
    observation = view.get("observation")
    if isinstance(observation, dict):
        observation.pop("profile_hash", None)
    if (
        "evidence_id" in view
        and isinstance(observation, dict)
        and "edges" in observation
    ):
        edges = observation["edges"]
        if type(offset) is not int or type(limit) is not int or offset < 0 or limit < 1:
            raise ContractError("invalid_card_page")
        if offset > len(edges):
            raise ContractError("card_offset_exceeds_edge_count")
        selected = edges[offset : offset + limit]
        endpoints = {e[k] for e in selected for k in ("src_uuid", "dst_uuid")}
        nodes = observation.get("nodes", [])
        nodes = [n for n in nodes if not edges or n["node_uuid"] in endpoints]
        view["observation"] = {**observation, "nodes": nodes, "edges": selected}
        view["node_uuids"] = (
            [n["node_uuid"] for n in nodes]
            or sorted(set(card["node_uuids"]) & endpoints)
            if edges
            else list(card["node_uuids"])
        )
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


REFERENCE_FIELDS = ("evidence_refs", "anomaly_refs", "knowledge_refs")


def model_schema(tools, *, prompt_view=False):
    """当前公开提议；内部决策和领域事务不作为模型输出格式。"""
    schema = copy.deepcopy(decision_schema())
    definitions = schema["$defs"]
    for definition in definitions.values():
        if "hypothesis_id" in definition.get("required", []):
            definition["required"].remove("hypothesis_id")
            definition.setdefault("allOf", []).append(
                {
                    "if": {
                        "properties": {"action": {"const": "revise"}},
                        "required": ["action"],
                    },
                    "then": {"required": ["hypothesis_id"]},
                }
            )
    for name, definition in definitions.items():
        if not name.startswith("Public") or "op" not in definition.get(
            "properties", {}
        ):
            continue
        props = definition["properties"]
        operation = props.pop("op")
        refs = {key: props.pop(key) for key in REFERENCE_FIELDS if key in props}

        def arguments(value):
            value = copy.deepcopy(value)
            if "$ref" in value:
                value = copy.deepcopy(definitions[value["$ref"].split("/")[-1]])
            if "oneOf" in value:
                value["oneOf"] = [arguments(v) for v in value["oneOf"]]
            else:
                value.setdefault("properties", {}).update(refs)
                value["required"] = [
                    k
                    for k in value.get("required", [])
                    if k != "case_id"
                    and not (
                        k == "gap_id"
                        and value.get("properties", {}).get("action", {}).get("const")
                        == "add"
                    )
                    and not (k == "alert_id" and operation["const"] == "emit_alert")
                ]
            return value

        props["operation"] = operation
        props["arguments"] = arguments(props["arguments"])
        definition["required"] = ["operation", "arguments"]
        definition.pop("allOf", None)
        name_value = operation["const"]
        if name_value in {"emit_alert", "update_alert", "retract_alert"}:
            args = props["arguments"]
            args.setdefault("required", []).append("evidence_refs")
            args["properties"]["evidence_refs"]["minItems"] = 1
            if name_value != "retract_alert":
                args["required"].append("predicted_malicious_nodes")
                args["properties"]["predicted_malicious_nodes"]["minItems"] = 1
        if name_value == "add_or_resolve_gap":
            props["arguments"].setdefault("allOf", []).append(
                {
                    "if": {
                        "properties": {"action": {"const": "resolve"}},
                        "required": ["action"],
                    },
                    "then": {
                        "required": ["evidence_refs"],
                        "properties": {"evidence_refs": {"minItems": 1}},
                    },
                }
            )
        if name_value == "open_case":
            props["arguments"]["properties"]["seed_entities"]["minItems"] = 1
            props["arguments"].update(
                anyOf=[
                    {"required": [key], "properties": {key: {"minItems": 1}}}
                    for key in ("evidence_refs", "anomaly_refs")
                ]
                + [
                    {
                        "required": ["candidate_id"],
                        "properties": {"candidate_id": {"type": "string"}},
                    }
                ]
            )
    schema["properties"]["memory_ops"]["items"]["discriminator"][
        "propertyName"
    ] = "operation"
    for name in ("decision_id", "focus_case_id"):
        schema["properties"].pop(name, None)
    schema["properties"]["next_action"] = {
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "tool_name": {"const": tool["name"]},
                    "arguments": tool["parameters"],
                },
                "required": ["tool_name", "arguments"],
                "additionalProperties": False,
            }
            for tool in tools
        ]
    }
    # 只保留根合同实际引用的定义，避免发送已隐藏的路由和旧工具结构。
    needed = set()

    def references(value):
        if isinstance(value, dict):
            if "$ref" in value:
                name = value["$ref"].split("/")[-1]
                if name not in needed:
                    needed.add(name)
                    references(definitions[name])
            for key, item in value.items():
                if key != "$defs":
                    references(item)
        elif isinstance(value, list):
            for item in value:
                references(item)

    references(schema)
    schema["$defs"] = {
        name: value for name, value in definitions.items() if name in needed
    }
    if prompt_view:
        for branch in schema["properties"]["next_action"]["oneOf"]:
            branch["properties"]["arguments"] = {
                "type": "object",
                "description": "Use the selected tool's parameters in the tools catalog.",
            }
    return schema
