"""工具执行：能力合同、注册校验、查询分派和证据生成。"""

from __future__ import annotations

import jsonschema
from env.tools.feedback import PublicValidationError

from detectors.inference import BASELINE_FEATURES
from env.schemas import ToolSpec, default_tool_limits
from storage import digest

PHASE_TOOLS = {
    "EXPLAIN": {
        "search_attack_knowledge",
        "get_attack_object",
        "expand_attack_relations",
        "fetch_knowledge",
        "fetch_evidence",
        "fetch_case_digest",
    },
    "BOOTSTRAP": {
        "describe_detector",
    },
    "MONITOR": {
        "query_detector",
        "scan_statistical_anomalies",
        "sample_background",
        "describe_detector",
        "fetch_case_digest",
        "fetch_anomalies",
        "fetch_evidence",
        "inspect_entity",
        "get_entity_timeline",
        "compare_baseline",
        "search_observed_entities",
    },
    "TRIAGE": {
        "inspect_entity",
        "get_entity_timeline",
        "compare_baseline",
        "query_detector",
        "fetch_anomalies",
        "fetch_evidence",
    },
    "INVESTIGATE": {
        "inspect_entity",
        "get_entity_timeline",
        "compare_baseline",
        "trace_provenance",
        "query_detector",
        "search_observed_entities",
        "fetch_case_digest",
        "fetch_anomalies",
        "fetch_evidence",
        "describe_detector",
        "sample_background",
    },
    "CORROBORATE": {
        "inspect_entity",
        "get_entity_timeline",
        "compare_baseline",
        "trace_provenance",
        "query_detector",
        "search_observed_entities",
        "fetch_evidence",
        "fetch_anomalies",
    },
    "DECIDE": {
        "inspect_entity",
        "get_entity_timeline",
        "compare_baseline",
        "trace_provenance",
        "query_detector",
        "fetch_evidence",
        "fetch_anomalies",
    },
    "WAIT": {
        "advance_time",
        "sample_background",
        "query_detector",
        "fetch_case_digest",
    },
}


TARGET_LEVELS = {
    "describe_detector": ["window", "case"],
    "query_detector": ["window", "candidate_set", "entity", "local_subgraph"],
    "scan_statistical_anomalies": ["window", "candidate_set", "entity"],
    "sample_background": ["window", "candidate_set"],
    "inspect_entity": ["entity", "local_subgraph"],
    "get_entity_timeline": ["entity", "event", "causal_path"],
    "trace_provenance": ["local_subgraph", "causal_path"],
    "compare_baseline": ["entity"],
    "search_observed_entities": ["entity", "candidate_set"],
    "search_attack_knowledge": [
        "case",
        "entity",
        "event",
        "local_subgraph",
        "causal_path",
    ],
    "get_attack_object": ["case", "entity", "event", "local_subgraph", "causal_path"],
    "expand_attack_relations": [
        "case",
        "entity",
        "event",
        "local_subgraph",
        "causal_path",
    ],
    "fetch_knowledge": ["case", "entity", "event", "local_subgraph", "causal_path"],
    "fetch_case_digest": ["case"],
    "fetch_evidence": ["case", "entity", "event", "local_subgraph", "causal_path"],
    "fetch_anomalies": ["candidate_set", "entity", "event", "local_subgraph"],
    "advance_time": ["window"],
}


def temporal_scopes(name):
    if name == "advance_time":
        return ["current_window"]
    if name == "compare_baseline":
        return ["normal_baseline"]
    return ["current_window", "short_horizon", "case_lifetime"]


# ── 能力合同与参数校验 ──
class ToolRegistry:
    def __init__(self, specs, executors=None):
        self.executors = dict(executors or {})
        self.specs = {s.name: s for s in specs}
        if self.executors.keys() - self.specs.keys():
            raise ValueError("executor has no tool contract")
        if len(self.specs) != len(specs):
            raise ValueError("duplicate tool name")
        for s in specs:
            jsonschema.Draft202012Validator.check_schema(s.input_schema)
            jsonschema.Draft202012Validator.check_schema(s.output_schema)
            if set(s.failure_modes) != {
                "invalid",
                "budget_exceeded",
                "not_ready",
                "tool_error",
            }:
                raise ValueError("incomplete errors")
        self.hash = digest(
            [s.model_dump() for s in sorted(specs, key=lambda s: s.name)]
        )

    def validate(self, call):
        if call.tool_name not in self.specs:
            raise ValueError("unknown tool")
        if "basis_refs" in call.arguments:
            raise PublicValidationError(
                "Place evidence references in next_action.basis_refs; remove arguments.basis_refs."
            )
        if call.tool_name == "compare_baseline":
            requested = call.arguments.get("feature_set")
            if isinstance(requested, list) and any(
                x not in BASELINE_FEATURES for x in requested
            ):
                raise ValueError("unsupported baseline feature")
        jsonschema.validate(call.arguments, self.specs[call.tool_name].input_schema)

    def execute(self, env, call, call_id):
        executor = self.executors.get(call.tool_name)
        if executor is None:
            raise RuntimeError(f"tool executor unavailable: {call.tool_name}")
        return executor(env, call, call_id)

    def filtered(self, names):
        names = set(names)
        return ToolRegistry(
            [s for name, s in self.specs.items() if name in names],
            {n: f for n, f in self.executors.items() if n in names},
        )

    def descriptors(self):
        return [s.descriptor() for s in self.specs.values()]


# ── 公共工具能力目录 ──
def default_registry(limits=None):
    limits = default_tool_limits() if limits is None else limits
    string = {"type": "string"}
    strings = {"type": "array", "items": string}
    integer = lambda maximum: {"type": "integer", "minimum": 1, "maximum": maximum}
    tr = {
        "type": "object",
        "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}},
        "required": ["start", "end"],
        "additionalProperties": False,
    }
    definitions = {
        "describe_detector": ("detector", {"template_id": string}, ["template_id"]),
        "query_detector": (
            "detector",
            {
                "detector_id": string,
                "target_scope": {
                    "type": "string",
                    "description": "Exact current task partition, for example CADETS_E3. This is not target_level; do not pass candidate_set, entity, or local_subgraph.",
                },
                "time_range": tr,
                "entity_types": strings,
                "top_k": integer(100),
                "cursor": {"type": ["string", "null"]},
            },
            ["detector_id", "target_scope", "time_range", "top_k"],
        ),
        "scan_statistical_anomalies": (
            "detector",
            {
                "profile_id": string,
                "time_range": tr,
                "top_k": integer(100),
                "cursor": {"type": ["string", "null"]},
            },
            ["profile_id", "time_range", "top_k"],
        ),
        "sample_background": (
            "provenance",
            {
                "time_range": tr,
                "node_types": strings,
                "sample_size": integer(100),
                "cursor": {"type": ["string", "null"]},
            },
            ["time_range", "sample_size"],
        ),
        "inspect_entity": (
            "provenance",
            {"node_uuid": string, "time_range": tr},
            ["node_uuid", "time_range"],
        ),
        "get_entity_timeline": (
            "provenance",
            {
                "node_uuid": string,
                "time_range": tr,
                "relation_types": strings,
                "order": {"enum": ["asc"]},
                "limit": integer(100),
                "cursor": {"type": ["string", "null"]},
            },
            ["node_uuid", "time_range", "limit"],
        ),
        "trace_provenance": (
            "provenance",
            {
                "seed_uuid": string,
                "direction": {"enum": ["forward", "backward", "both"]},
                "relation_types": strings,
                "time_range": tr,
                "max_depth": {"const": 1},
                "node_limit": integer(200),
                "edge_limit": integer(100),
                "cursor": {"type": ["string", "null"]},
            },
            [
                "seed_uuid",
                "direction",
                "time_range",
                "max_depth",
                "node_limit",
                "edge_limit",
            ],
        ),
        "compare_baseline": (
            "provenance",
            {
                "node_uuid": string,
                "feature_set": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {"type": "string", "enum": list(BASELINE_FEATURES)},
                },
                "reference_scope": string,
            },
            ["node_uuid", "feature_set", "reference_scope"],
        ),
        "search_observed_entities": (
            "provenance",
            {
                "attribute_name": string,
                "attribute_value": string,
                "time_range": tr,
                "limit": integer(100),
            },
            ["attribute_name", "attribute_value", "time_range", "limit"],
        ),
        "search_attack_knowledge": (
            "knowledge",
            {
                "platforms": strings,
                "observable_types": strings,
                "tactics": strings,
                "object_levels": strings,
                "query": string,
                "evidence_refs": strings,
                "knowledge_gap_id": string,
                "top_k": integer(limits["search_attack_knowledge"]["top_k"]),
                "cursor": {"type": ["string", "null"]},
            },
            ["query", "top_k"],
        ),
        "get_attack_object": ("knowledge", {"attack_id": string}, ["attack_id"]),
        "expand_attack_relations": (
            "knowledge",
            {
                "attack_id": string,
                "relation_types": strings,
                "depth": {"const": limits["expand_attack_relations"]["depth"]},
                "limit": integer(limits["expand_attack_relations"]["limit"]),
                "cursor": {"type": ["string", "null"]},
            },
            ["attack_id", "relation_types", "depth", "limit"],
        ),
        "fetch_knowledge": (
            "memory_read",
            {"knowledge_ids": strings},
            ["knowledge_ids"],
        ),
        "fetch_anomalies": ("memory_read", {"anomaly_ids": strings}, ["anomaly_ids"]),
        "fetch_evidence": (
            "memory_read",
            {
                "evidence_ids": strings,
                "offset": {"type": "integer", "minimum": 0},
                "limit": integer(limits["trace_provenance"]["edge_limit"]),
            },
            ["evidence_ids"],
        ),
        "fetch_case_digest": ("memory_read", {"case_id": string}, ["case_id"]),
        "advance_time": ("control", {}, []),
    }
    for name in (
        "inspect_entity",
        "get_entity_timeline",
        "trace_provenance",
        "compare_baseline",
        "query_detector",
        "scan_statistical_anomalies",
        "search_observed_entities",
        "fetch_case_digest",
        "fetch_evidence",
        "fetch_anomalies",
        "fetch_knowledge",
        "get_attack_object",
        "expand_attack_relations",
    ):
        definitions[name][1]["target_refs"] = strings
    definitions["inspect_entity"][1].update(
        limit=integer(limits["inspect_entity"]["limit"]),
        cursor={"type": ["string", "null"]},
    )
    definitions["compare_baseline"][1].update(
        limit=integer(limits["compare_baseline"]["limit"]),
        time_range=tr,
    )
    definitions["search_observed_entities"][1]["cursor"] = {"type": ["string", "null"]}
    for name, (_, props, _) in definitions.items():
        for field, maximum in limits.get(name, {}).items():
            if field in props and field not in ("max_depth", "depth"):
                props[field] = integer(maximum)
        if name.startswith("fetch_") and name != "fetch_case_digest":
            key = next(iter(props))
            props[key] = {
                **strings,
                "maxItems": limits[name]["limit"],
                "minItems": 1,
                "uniqueItems": True,
            }
    descriptions = {
        "describe_detector": "Read a frozen detector template's supported anomaly view, granularity and query limits. Select template_id from the bootstrap catalog.",
        "query_detector": "Read ranked AnomalyCards within the released time prefix. Scores prioritize deviations for evidence-based investigation. top_k <= 100; cursor continues the same query, run and prefix. Uses detector and evidence budgets.",
        "scan_statistical_anomalies": "Find visible bursts, rare behavior, fan-out and novel destinations against the partition's normal profile. Returns paginated anomaly leads for investigation.",
        "sample_background": "Sample currently released audit events to establish background behavior. Returns evidence and query coverage; sample_size <= 100. Continue a truncated query using its bound cursor, including empty filtered pages.",
        "inspect_entity": "Read an observed entity's attributes and bounded adjacent events using the fields in context.L0.schema. Returns an EvidenceCard with event references and query coverage.",
        "get_entity_timeline": "Read an entity's audit events in ascending event time, filtered by relation and visible time range. limit <= 100. The bound cursor continues the query; an empty page describes that query scope.",
        "trace_provenance": "Read one-hop incoming, outgoing or adjacent audit events for an observed entity. max_depth=1. Returns endpoint attributes, event relations, timestamps and query coverage. Follow returned entities for another hop.",
        "compare_baseline": "Compare outgoing event_count, fanout, rarity and destination_novelty with normal-training distributions. Interpret each feature using comparison_complete, sample_size and coverage; incomplete comparisons remain unresolved.",
        "search_observed_entities": "Find observed entities on this host by one stored attribute and a visible activity range; limit <= 100.",
        "fetch_anomalies": "Read saved AnomalyCards by ID, retaining the original producer and anomaly view. Retrieval revisits existing leads.",
        "fetch_evidence": "Page saved card events with offset and limit; continue using each card.page.next_offset. Read a saved EvidenceCard event page by evidence_ids, offset and limit. Use card.page.next_offset to continue. The card retains its recorded facts, producer and source-query coverage; retrieval revisits existing evidence.",
        "fetch_case_digest": "Read the current saved case status, evidence references, storyline and review conditions.",
        "advance_time": "Release the next complete UTC-aligned 15-minute window with workflow_phase=wait and compatible memory_ops. Settle urgent current questions or record their future review conditions before advancing.",
    }
    processing = {
        "type": "object",
        "properties": {
            "execution": {"enum": ["completed"]},
            "input_state": {"enum": ["complete", "waiting_input"]},
            "pending_events": {"type": "integer", "minimum": 0},
            "new_score_rows": {"type": "integer", "minimum": 0},
        },
        "additionalProperties": False,
    }
    outputs = {
        "describe_detector": {"capability": {"type": "object"}},
        "query_detector": {"anomalies": {"type": "array"}, "processing": processing},
        "scan_statistical_anomalies": {
            "anomalies": {"type": "array"},
            "processing": processing,
        },
        "fetch_evidence": {
            "cards": {"type": "array"},
            "node_uuids": strings,
            "edge_ids": strings,
        },
        "fetch_anomalies": {
            "cards": {"type": "array"},
            "node_uuids": strings,
            "edge_ids": strings,
        },
        "fetch_case_digest": {"case": {"type": "object"}},
        "advance_time": {
            "window": {"type": ["object", "null"]},
            "detector_processing": {
                "type": "object",
                "additionalProperties": processing,
            },
        },
    }
    descriptions.update(
        {
            "search_attack_knowledge": "Retrieve frozen generic ATT&CK knowledge from an observed evidence reference or explicit knowledge gap. Knowledge is never evidence for this run.",
            "get_attack_object": "Read a frozen ATT&CK object by identifier for an explicit explanation question.",
            "expand_attack_relations": "Expand allow-listed frozen ATT&CK relations by one hop. Does not reconstruct incident paths.",
            "fetch_knowledge": "Retrieve known immutable KnowledgeCards; preserves source, version and original producer. No evidence credit.",
        }
    )
    for name in (
        "search_attack_knowledge",
        "get_attack_object",
        "expand_attack_relations",
        "fetch_knowledge",
    ):
        outputs[name] = {"knowledge_cards": {"type": "array"}}
    for name in (
        "search_attack_knowledge",
        "get_attack_object",
        "expand_attack_relations",
    ):
        outputs[name].update(
            relations={"type": "array"}, relations_truncated={"type": "boolean"}
        )
    specs = []
    for name, (category, props, required) in definitions.items():
        specs.append(
            ToolSpec(
                name=name,
                category=category,
                target_levels=TARGET_LEVELS[name],
                temporal_scopes=temporal_scopes(name),
                description=descriptions[name]
                .replace("top_k <= 100", "top_k is bounded by the task manifest")
                .replace("limit <= 100", "limit is bounded by the task manifest")
                .replace(
                    "sample_size <= 100", "sample_size is bounded by the task manifest"
                ),
                truncation_policy={"limits": limits.get(name, {})},
                allowed_phases=[
                    phase for phase, names in PHASE_TOOLS.items() if name in names
                ],
                output_schema={
                    "type": "object",
                    "properties": outputs.get(name, {"evidence": {"type": "array"}}),
                    "required": list(
                        outputs.get(name, {"evidence": {"type": "array"}})
                    ),
                    "additionalProperties": False,
                },
                input_schema={
                    "type": "object",
                    "properties": props,
                    "required": required,
                    "additionalProperties": False,
                },
                read_only=name != "advance_time",
                cache_policy="none" if name == "advance_time" else "prefix_state",
            )
        )
    from env.tools.executors import DEFAULT_EXECUTORS

    return ToolRegistry(specs, DEFAULT_EXECUTORS)


# ── 工具执行与证据卡生成 ──
def execute_tool(env, call, call_id):
    """兼容环境调用入口；具体执行由注册表分派。"""
    return env.registry.execute(env, call, call_id)
