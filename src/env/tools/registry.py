"""工具执行：能力合同、注册校验、查询分派和证据生成。"""

from __future__ import annotations

from copy import deepcopy

import jsonschema

from detectors.inference import BASELINE_FEATURES
from env.knowledge import normalize_RELATION_TYPES
from env.schemas import (
    HISTORY_QUERY_TOOLS,
    INVESTIGATION_BASIS_TOOLS,
    ToolSpec,
    default_tool_limits,
)
from env.tools.executors import DEFAULT_EXECUTORS
from env.tools.feedback import ContractError, PublicValidationError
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
        "compare_normal_profile",
        "search_observed_entities",
    },
    "TRIAGE": {
        "inspect_entity",
        "get_entity_timeline",
        "compare_normal_profile",
        "query_detector",
        "fetch_anomalies",
        "fetch_evidence",
    },
    "INVESTIGATE": {
        "inspect_entity",
        "get_entity_timeline",
        "compare_normal_profile",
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
        "compare_normal_profile",
        "trace_provenance",
        "query_detector",
        "search_observed_entities",
        "fetch_evidence",
        "fetch_anomalies",
    },
    "DECIDE": {
        "inspect_entity",
        "get_entity_timeline",
        "compare_normal_profile",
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
    "compare_normal_profile": ["entity"],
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
    if name == "compare_normal_profile":
        return ["normal_baseline"]
    scopes = ["current_window", "short_horizon", "case_lifetime"]
    return scopes + (["released_history"] if name in HISTORY_QUERY_TOOLS else [])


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
            if not s.allowed_phases:
                raise ValueError(f"tool has no allowed phase: {s.name}")
        self.hash = digest(
            [s.model_dump() for s in sorted(specs, key=lambda s: s.name)]
        )

    def validate(self, call):
        if call.tool_name not in self.specs:
            raise ContractError("unknown_tool")
        if "basis_refs" in call.arguments:
            raise PublicValidationError(
                "Place evidence references in next_action.basis_refs; remove arguments.basis_refs."
            )
        if call.tool_name == "compare_normal_profile":
            requested = call.arguments.get("feature_set")
            if isinstance(requested, list) and any(
                x not in BASELINE_FEATURES for x in requested
            ):
                raise ContractError("normal_profile_feature_unsupported")
        jsonschema.validate(call.arguments, self.specs[call.tool_name].input_schema)

    def execute(self, env, call, call_id):
        executor = self.executors.get(call.tool_name)
        if executor is None:
            raise RuntimeError(f"tool executor unavailable: {call.tool_name}")
        return executor(env, call, call_id)

    def for_investigation(self, ablations):
        disabled = set()
        if ablations.get("disable_knowledge"):
            disabled.update(("knowledge", "knowledge_read"))
        if ablations.get("disable_detector"):
            disabled.add("detector")
        if ablations.get("disable_memory"):
            disabled.add("memory_read")
        return self.filtered(
            spec.name
            for spec in self.specs.values()
            if spec.category not in disabled
            and not (
                ablations.get("disable_knowledge") and spec.name == "fetch_knowledge"
            )
        )

    def filtered(self, names):
        names = set(names)
        return ToolRegistry(
            [s for name, s in self.specs.items() if name in names],
            {n: f for n, f in self.executors.items() if n in names},
        )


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
                "time_range": tr,
                "entity_types": strings,
                "top_k": integer(limits["query_detector"]["top_k"]),
                "cursor": {"type": ["string", "null"]},
            },
            ["detector_id", "time_range", "top_k"],
        ),
        "scan_statistical_anomalies": (
            "detector",
            {
                "profile_id": string,
                "time_range": tr,
                "top_k": integer(limits["scan_statistical_anomalies"]["top_k"]),
                "cursor": {"type": ["string", "null"]},
            },
            ["profile_id", "time_range", "top_k"],
        ),
        "sample_background": (
            "provenance",
            {
                "time_range": tr,
                "node_types": strings,
                "event_ids": {
                    **strings,
                    "minItems": 1,
                    "uniqueItems": True,
                    "maxItems": limits["sample_background"]["sample_size"],
                },
                "sample_size": integer(limits["sample_background"]["sample_size"]),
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
                "limit": integer(limits["get_entity_timeline"]["limit"]),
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
                "max_depth": {"const": limits["trace_provenance"]["max_depth"]},
                "node_limit": integer(limits["trace_provenance"]["node_limit"]),
                "edge_limit": integer(limits["trace_provenance"]["edge_limit"]),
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
        "compare_normal_profile": (
            "provenance",
            {
                "node_uuid": string,
                "feature_set": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {"type": "string", "enum": list(BASELINE_FEATURES)},
                },
            },
            ["node_uuid", "feature_set"],
        ),
        "search_observed_entities": (
            "provenance",
            {
                "attribute_name": string,
                "attribute_value": string,
                "time_range": tr,
                "limit": integer(limits["search_observed_entities"]["limit"]),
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
                "query": {"type": "string", "pattern": r"\S"},
                "evidence_refs": strings,
                "knowledge_gap_id": {"type": "string", "minLength": 1},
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
                "relation_types": {
                    "type": "array",
                    "items": {"enum": sorted(normalize_RELATION_TYPES)},
                },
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
                "limit": integer(limits["fetch_evidence"]["limit"]),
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
        "compare_normal_profile",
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
        definitions[name][1]["target_refs"] = {
            **strings,
            "minItems": 1,
            "uniqueItems": True,
        }
    definitions["fetch_anomalies"][1].update(
        offset={"type": "integer", "minimum": 0},
        limit=integer(limits["fetch_anomalies"]["limit"]),
    )
    definitions["inspect_entity"][1].update(
        limit=integer(limits["inspect_entity"]["limit"]),
        cursor={"type": ["string", "null"]},
    )
    definitions["compare_normal_profile"][1].update(
        limit=integer(limits["compare_normal_profile"]["limit"]),
        time_range=tr,
    )
    definitions["search_observed_entities"][1]["cursor"] = {"type": ["string", "null"]}
    for name, (_, props, _) in definitions.items():
        if name.startswith("fetch_") and name != "fetch_case_digest":
            key = next(iter(props))
            props[key] = {
                **strings,
                "maxItems": limits[name]["limit"],
                "minItems": 1,
                "uniqueItems": True,
            }
    parameter_help = {
        "template_id": "Detector template ID from context.L0.detector_catalog.",
        "detector_id": "Detector ID from context.L0.detector_catalog.",
        "profile_id": "Use statistical_profile.",
        "time_range": "Visible event-time interval [start, end), in integer nanoseconds.",
        "entity_types": "Filter by node types listed in context.L0.schema.",
        "node_types": "Keep events with a matching endpoint type from context.L0.schema.",
        "cursor": "Copy page.cursor from the same query and visible window; omit for the first page.",
        "target_refs": "Optional observed targets consistent with the entity or retrieval IDs; not justification.",
        "node_uuid": "An already observed node UUID.",
        "seed_uuid": "An already observed node UUID from which to traverse.",
        "top_k": "Maximum number of ranked results to return.",
        "sample_size": "Maximum events to read from the visible event page; not a random sample.",
        "limit": "Maximum results per page, within the declared bounds.",
        "offset": "Saved evidence event offset; copy card.page.next_offset to continue. Default 0.",
        "direction": "Traverse outgoing, incoming, or both directions.",
        "max_depth": "One hop per call; follow returned nodes for further hops.",
        "node_limit": "Maximum nodes in this traversal page.",
        "edge_limit": "Maximum events in this traversal page.",
        "relation_types": "Relations to retain, from the graph schema or the selected ATT&CK object.",
        "order": "Ascending event-time order.",
        "feature_set": "Outgoing activity features to compare with the normal reference.",
        "attribute_name": "Node attribute field from context.L0.schema.",
        "attribute_value": "Exact string value to match; no substring search.",
        "platforms": "Optional ATT&CK platform filter.",
        "observable_types": "Optional observable-type filter.",
        "tactics": "Optional ATT&CK tactic filter.",
        "object_levels": "Optional knowledge object-level filter.",
        "query": "An explanation question grounded in observed evidence or a knowledge gap.",
        "evidence_refs": "Presented EvidenceCard IDs motivating this knowledge question.",
        "knowledge_gap_id": "Presented open knowledge gap belonging to the focus case.",
        "attack_id": "ATT&CK object identifier for the explanation question.",
        "depth": "One-hop knowledge expansion; not incident graph traversal.",
        "knowledge_ids": "Saved KnowledgeCard IDs to retrieve, including L2 index entries.",
        "anomaly_ids": "Saved AnomalyCard IDs to retrieve, including L2 index entries.",
        "evidence_ids": "Saved EvidenceCard IDs to retrieve, including L2 index entries. They need not be basis_refs.",
        "case_id": "Existing case ID to retrieve.",
    }
    for _, props, _ in definitions.values():
        for field, schema in props.items():
            props[field] = {
                **schema,
                "description": schema.get("description", parameter_help.get(field, "")),
            }

    descriptions = {
        "describe_detector": "Read a frozen detector template's supported anomaly view, granularity and query limits. Select template_id from the bootstrap catalog.",
        "query_detector": "Read method-selected anomaly leads within the released time prefix; top_k is a page limit, not an anomaly threshold. Scores prioritize deviations for evidence-based investigation. top_k follows its parameter limit; cursor continues the same query, run and prefix. Uses detector and evidence budgets.",
        "scan_statistical_anomalies": "Find visible bursts, rare behavior, fan-out and novel destinations against the current environment's normal profile. Returns paginated anomaly leads for investigation.",
        "sample_background": "Read a bounded page of currently released audit events to inspect background behavior; this is not random sampling. Supply event_ids to read exact previously observed events instead of scanning; omit cursor/node_types and set sample_size to at least the number of IDs. Returns evidence and query coverage; sample_size follows its parameter limit. Continue a truncated query using its bound cursor, including empty filtered pages.",
        "inspect_entity": "Read only an observed entity's attributes using context.L0.schema; use timeline for events and neighbors for one-hop relationships. Returns an EvidenceCard with event references and query coverage.",
        "get_entity_timeline": "Read an observed entity's audit events across cases in ascending event time, filtered by relation and visible time range. limit follows its parameter bound. The bound cursor continues the query; an empty page describes that query scope.",
        "trace_provenance": "Read one-hop incoming, outgoing or adjacent audit events for an observed entity across cases. No case-membership filter. Use released_history to look before the focus case began. max_depth=1. Returns endpoint attributes, event relations, timestamps and query coverage. Follow returned entities for another hop.",
        "compare_normal_profile": "Compare outgoing event_count, fanout, rarity and destination_novelty with normal-training distributions. Interpret each feature using comparison_complete, sample_size and coverage; incomplete comparisons remain unresolved.",
        "search_observed_entities": "Find observed entities on this host by one stored attribute and a visible activity range; limit follows its parameter bound.",
        "fetch_anomalies": "Read saved AnomalyCards by ID, retaining the original producer and anomaly view. Retrieval revisits existing leads.",
        "fetch_evidence": "Read saved EvidenceCard events by evidence_ids, offset and limit. Continue with card.page.next_offset. Preserves recorded facts, producer and source-query coverage.",
        "fetch_case_digest": "Read any saved case by case_id, including another case in L2: status, event_time_start, evidence_ids/anomaly_ids/knowledge_ids, storyline and review conditions. Fetch referenced evidence before citing it.",
        "advance_time": "Complete the current investigation window. The runner commits it, then releases the next selected source-date, UTC-aligned 15-minute window; skipped_intervals are outside replay coverage, not evidence of inactivity. Proceed with workflow_phase=wait and compatible memory_ops. Settle urgent current questions or record their future review conditions before advancing.",
    }
    processing = {
        "type": "object",
        "properties": {
            "execution": {"enum": ["completed"]},
            "input_state": {"enum": ["complete", "waiting_input"]},
            "pending_events": {"type": "integer", "minimum": 0},
            "input_coverage": {
                "type": "object",
                "additionalProperties": {"type": "integer", "minimum": 0},
            },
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
        "fetch_evidence": {"cards": {"type": "array"}},
        "fetch_anomalies": {"cards": {"type": "array"}},
        "fetch_case_digest": {"case": {"type": "object"}},
        "advance_time": {
            "advance_pending": {"type": "boolean"},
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
                description=descriptions[name],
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
                    **(
                        {
                            "anyOf": [
                                {
                                    "required": ["evidence_refs"],
                                    "properties": {"evidence_refs": {"minItems": 1}},
                                },
                                {"required": ["knowledge_gap_id"]},
                            ]
                        }
                        if name == "search_attack_knowledge"
                        else {}
                    ),
                },
            )
        )

    return ToolRegistry(specs, DEFAULT_EXECUTORS)


TOOL_GROUPS = {
    "query_detector": ("query_detector",),
    "read_audit_events": ("sample_background",),
    "query_entity_events": (
        "inspect_entity",
        "get_entity_timeline",
        "trace_provenance",
    ),
    "compare_normal_profile": ("compare_normal_profile",),
    "search_observed_entities": ("search_observed_entities",),
    "read_records": ("fetch_evidence", "fetch_anomalies"),
    "query_attack_knowledge": (
        "search_attack_knowledge",
        "get_attack_object",
        "expand_attack_relations",
        "fetch_knowledge",
    ),
    "fetch_case_digest": ("fetch_case_digest",),
    "advance_time": ("advance_time",),
}
SELECTORS = {
    "query_entity_events": (
        "view",
        {
            "attributes": "inspect_entity",
            "timeline": "get_entity_timeline",
            "neighbors": "trace_provenance",
        },
    ),
    "read_records": (
        "record_type",
        {"evidence": "fetch_evidence", "anomaly": "fetch_anomalies"},
    ),
    "query_attack_knowledge": (
        "operation",
        {
            "search": "search_attack_knowledge",
            "get_object": "get_attack_object",
            "expand_relations": "expand_attack_relations",
            "read_saved": "fetch_knowledge",
        },
    ),
}
DESCRIPTIONS = {
    "read_audit_events": "Read original released audit events: scan a bounded chronological page or supply observed event_ids for exact lookup. Not random sampling or an anomaly ranking.",
    "query_entity_events": "Read an observed entity: attributes only, an ordered event timeline, or one-hop neighbors. Shared event IDs are the same facts, not independent evidence.",
    "read_records": "Read saved evidence or anomaly records by ID and declared record_type. An index is a retrieval target, not evidence already presented.",
    "query_attack_knowledge": "Search frozen ATT&CK knowledge, read an object, expand one-hop relations, or read saved knowledge cards. This does not retrieve incident events.",
}


def model_tools(registry, exposure, focus, has_basis, availability=None):
    """按配置阶段和真实前置条件选择入口，同时保留基础取证出口。"""
    stage = "focused" if focus else "monitor"
    allowed = set(exposure[stage])
    tools = []
    for name, backends in TOOL_GROUPS.items():
        if name not in allowed or (
            availability is not None and not availability.get(name, True)
        ):
            continue
        options = []
        selector = SELECTORS.get(name)
        for backend in backends:
            if backend not in registry.specs:
                continue
            spec = registry.specs[backend]
            if spec.category == "knowledge" and not (focus and has_basis):
                continue
            descriptor = spec.model_descriptor()
            parameters = deepcopy(descriptor["parameters"])
            parameters["properties"].pop("target_refs", None)
            for field in (
                "time_range",
                "top_k",
                "limit",
                "sample_size",
                "max_depth",
                "node_limit",
                "edge_limit",
                "depth",
            ):
                if field in parameters.get("required", []):
                    parameters["required"].remove(field)
            parameters["properties"]["basis_refs"] = {
                "type": "array",
                "items": {"type": "string"},
            }
            if backend in INVESTIGATION_BASIS_TOOLS:
                parameters["properties"]["basis_refs"]["minItems"] = 1
                parameters["required"].append("basis_refs")
            if spec.category == "knowledge":
                parameters["properties"]["knowledge_level"] = {
                    "enum": [
                        "tactic",
                        "technique",
                        "sub_technique",
                        "data_component",
                        "observable",
                    ]
                }
                parameters["required"].append("knowledge_level")
            if "time_range" in parameters["properties"]:
                parameters["properties"]["time_scope"] = {"enum": spec.temporal_scopes}
            if selector:
                field, choices = selector
                value = next(k for k, v in choices.items() if v == backend)
                parameters["properties"][field] = {"const": value}
                parameters["required"].append(field)
                if name == "read_records":
                    original = {
                        "evidence": "evidence_ids",
                        "anomaly": "anomaly_ids",
                        "knowledge": "knowledge_ids",
                    }[value]
                    parameters["properties"]["record_ids"] = parameters[
                        "properties"
                    ].pop(original)
                    parameters["required"] = [
                        "record_ids" if k == original else k
                        for k in parameters["required"]
                    ]
            options.append(parameters)
        if options:
            description = (
                DESCRIPTIONS[name]
                if name in DESCRIPTIONS
                else registry.specs[backends[0]].description
            )
            tools.append(
                {
                    "name": name,
                    "description": description,
                    "returns": {
                        backend: registry.specs[backend].output_schema
                        for backend in backends
                        if backend in registry.specs
                    },
                    "parameters": (
                        options[0] if len(options) == 1 else {"oneOf": options}
                    ),
                }
            )
    return tools
