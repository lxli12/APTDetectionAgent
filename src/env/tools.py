"""调查工具的业务逻辑及受限参数处理。"""

from __future__ import annotations

import jsonschema

from env.schemas import ToolSpec, default_tool_limits
from storage import digest

# 仅公布固定的合同纠正提示；不把底层异常中的 SQL、地址或凭据送给策略。
_VALIDATION_MESSAGES = {
    "non-knowledge action must use knowledge_level none": "knowledge_level_mismatch: raw provenance and memory tools require knowledge_level=none; observable/tactic/technique levels are for knowledge lookup only.",
    "target refs must be unique and nonempty": "invalid_target_refs: omit optional target_refs, or supply a nonempty unique list matching the tool targets.",
    "target refs differ from retrieval IDs": "target_refs_mismatch: target_refs must equal the requested evidence_ids/anomaly_ids/knowledge_ids, or omit target_refs.",
    "argument basis differs from action basis": "basis_refs_mismatch: put basis_refs on next_action; if also supplied inside arguments, both lists must match exactly.",
    "reserved background monitoring slot is due": "background_monitoring_due: call sample_background before other investigation tools (fetch_case_digest is also allowed).",
    "duplicate decision id": "duplicate_decision_id: use a new decision_id; do not reuse a prior decision ID.",
}


def public_validation_error(exc):
    message = str(exc)
    if message in _VALIDATION_MESSAGES.values():
        return message
    return _VALIDATION_MESSAGES.get(message, "invalid tool request")


# 集中维护工具描述、参数合同和注册表；实际查询由 environment 执行，不在此触发训练。
# 定义工具参数合同、适用范围与策略可见说明。

# 声明各调查工作流阶段可调用的工具。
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
        "advance_time",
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
        "advance_time",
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
        "advance_time",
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
        "advance_time",
    },
    "DECIDE": {
        "inspect_entity",
        "get_entity_timeline",
        "compare_baseline",
        "trace_provenance",
        "query_detector",
        "fetch_evidence",
        "fetch_anomalies",
        "advance_time",
    },
    "WAIT": {
        "advance_time",
        "sample_background",
        "query_detector",
        "fetch_case_digest",
    },
}


# 声明工具允许作用的调查目标层级。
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


# 返回指定工具允许使用的时间范围类型。
def temporal_scopes(name):
    if name == "advance_time":
        return ["current_window"]
    if name == "compare_baseline":
        return ["normal_baseline"]
    return ["current_window", "short_horizon", "case_lifetime"]


# 注册工具规格并提供统一参数校验。
class ToolRegistry:
    def __init__(self, specs):
        self.specs = {s.name: s for s in specs}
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

    # 校验工具名称及其参数是否符合注册的 JSON 合同。
    def validate(self, call):
        if call.tool_name not in self.specs:
            raise ValueError("unknown tool")
        jsonschema.validate(call.arguments, self.specs[call.tool_name].input_schema)

    # 生成当前注册工具的公开说明列表。
    def descriptors(self):
        return [s.descriptor() for s in self.specs.values()]


# 构建调查环境默认工具集合及其参数合同。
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
            {"node_uuid": string, "time_range": tr, "facets": strings},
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
            {"node_uuid": string, "feature_set": strings, "reference_scope": string},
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
        "fetch_evidence": ("memory_read", {"evidence_ids": strings}, ["evidence_ids"]),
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
        definitions[name][1]["basis_refs"] = strings
    for name, (category, props, _) in definitions.items():
        if category in ("provenance", "detector", "knowledge", "memory_read"):
            props["basis_refs"] = strings
    definitions["inspect_entity"][1].update(
        limit=integer(limits["inspect_entity"]["limit"]),
        cursor={"type": ["string", "null"]},
    )
    definitions["compare_baseline"][1].update(
        limit=integer(limits["compare_baseline"]["limit"]),
        time_range=tr,
        basis_refs=strings,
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
        "describe_detector": "Describe one frozen template capability and limits. Input template_id must come from the bootstrap catalog. Does not reveal labels, performance rankings or attack paths.",
        "query_detector": "Read ranked AnomalyCards from a frozen detector within the visible time prefix. top_k <= 100; cursor is bound to query/run/released prefix. Scores express anomaly, never maliciousness. Counts against detector and evidence budgets.",
        "scan_statistical_anomalies": "Query the frozen partition-local normal profile for visible burst, rarity, fan-out and destination novelty. Anomaly output is not evidence of attack. Bounded paginated result.",
        "sample_background": "Read a deterministic bounded sample of currently released provenance without malicious labels. Returns raw evidence and coverage; sample_size <= 100. Sampling is a baseline monitoring action. Continue a truncated filtered page using its bound cursor, even if that page is empty.",
        "inspect_entity": "Read original attributes and a bounded visible neighborhood for an already observed UUID. No future properties or inferred verdicts. Returns EvidenceCard with raw UUID lineage and truncation.",
        "get_entity_timeline": "Read observed entity events in ascending event time within the visible prefix, filtered by relation. limit <= 100. Continue using the bound cursor; an empty result is not proof of benignness.",
        "trace_provenance": "Read one hop forward, backward or both from an observed seed UUID. max_depth is exactly 1; deeper investigation requires another explicit call. Returns raw edges, never reconstructed attack paths. Node and edge hard limits apply.",
        "compare_baseline": "Compare an observed entity against this partition normal-train reference. Returns reference sample counts and insufficient_reference when absent. Never uses mixed-test prevalence or hidden attack labels.",
        "search_observed_entities": "Search only previously observed entities by one original attribute and a visible activity range. Does not enumerate unseen or cross-host nodes; limit <= 100.",
        "fetch_anomalies": "Retrieve known immutable AnomalyCards by ID. Original producer and anomaly view are preserved. Retrieval creates no new anomaly credit.",
        "fetch_evidence": "Retrieve known raw EvidenceCards by ID. Original producer, time, coverage and raw UUIDs are preserved; retrieval does not create new evidence or producer credit.",
        "fetch_case_digest": "Read the current version of a known case from the local memory controller. This read does not alter the case, hypothesis, alert or evidence.",
        "advance_time": "Release the next complete UTC-aligned 15-minute window. Legal only when urgent current questions are settled or waiting for future evidence. One control attempt; does not declare the window benign.",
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
    # 将工具定义转换为可校验参数合同和能力说明。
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
    return ToolRegistry(specs)
