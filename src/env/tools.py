"""工具执行：固定错误反馈、能力合同、注册校验、查询分派和证据生成。"""

from __future__ import annotations

import jsonschema
from pydantic import ValidationError

from detectors.inference import BASELINE_FEATURES
from env.schemas import EvidenceCard, ToolSpec, card_view, default_tool_limits
from storage import digest

# 仅公布固定的合同纠正提示；不把底层异常中的 SQL、地址或凭据送给策略。
_VALIDATION_MESSAGES = {
    "investigation requires explicit basis": "investigation_basis_required: set next_action.basis_refs to evidence or anomaly IDs in the current context that motivate this query.",
    "unsupported baseline feature": "baseline_feature_unsupported: choose event_count, fanout, rarity or destination_novelty.",
    "incomplete comparison cannot establish conclusion": "comparison_incomplete: record this comparison as unresolved; use complete observations for supporting or refuting claims.",
    "benign closure requires supported explanation": "benign_closure_requires_support: establish an evidence-backed supported benign hypothesis, or select outcome=inconclusive with its evidence boundary.",
    "inconclusive closure requires evidence boundary": "closure_boundary_required: describe the unresolved evidence boundary for outcome=inconclusive.",
    "closure requires resolved active alerts": "active_alert_requires_review: resolve the active alert through the alert lifecycle before closing its case.",
    "closure has conflicting supported attack": "closure_conflicting_hypotheses: reconcile the supported attack hypothesis before a benign closure.",
    "one focus case per decision": "focus_case_mismatch: use the same case for this decision and its memory updates.",
    "tool unavailable in current phase": "tool_phase_mismatch: omit workflow_phase for runtime routing, or select a phase from the chosen tool allowed_phases.",
    "phase requires a focus case": "focus_case_required: investigate/explain/corroborate/decide require an existing focus case or open_case; omit workflow_phase to let runtime route an initial window query.",
    "non-knowledge action must use knowledge_level none": "knowledge_level_mismatch: raw provenance and memory tools require knowledge_level=none; observable/tactic/technique levels are for knowledge lookup only.",
    "target refs must be unique and nonempty": "invalid_target_refs: omit optional target_refs, or supply a nonempty unique list matching the tool targets.",
    "target refs differ from retrieval IDs": "target_refs_mismatch: target_refs must equal the requested evidence_ids/anomaly_ids/knowledge_ids, or omit target_refs.",
    "argument basis differs from action basis": "basis_refs_mismatch: put basis_refs on next_action; if also supplied inside arguments, both lists must match exactly.",
    "reserved background monitoring slot is due": "background_monitoring_due: call sample_background before other investigation tools (fetch_case_digest is also allowed).",
    "time advance must declare WAIT": "time_advance_phase_mismatch: advance_time uses workflow_phase=wait; omit workflow_phase to let the runtime derive it.",
    "invalid cursor": "invalid_cursor: copy the cursor exactly from the original query result; use fetch_evidence offset for card event pages.",
    "close requires benign check or insufficiency boundary": "case_closure_requires_assessment: choose outcome=benign with a supported benign explanation, or outcome=inconclusive with the actual evidence boundary.",
    "memory reference absent from current context": "memory_reference_outside_context: use record IDs included in the current context; retrieve the needed evidence, anomaly, knowledge, or case records before submitting memory_ops that cite them.",
    "duplicate decision id": "duplicate_decision_id: use a new decision_id; do not reuse a prior decision ID.",
}


# ── 策略可见的固定纠错反馈 ──
# 把内部校验失败映射为可向策略公开的固定说明。
def public_validation_error(exc):
    # Pydantic 包装的错误只提取已知合同提示，不回传输入值或原始异常正文。
    if isinstance(exc, ValidationError):
        messages = []
        for error in exc.errors(
            include_input=False, include_context=False, include_url=False
        ):
            if error["type"] == "extra_forbidden" and error["loc"] == (
                "next_action",
                "target_refs",
            ):
                messages.append(
                    "target_refs_location: place target_refs inside next_action.arguments when supported by the tool; omit it for an unrestricted window query."
                )
            else:
                message = error["msg"].removeprefix("Value error, ")
                if message in _VALIDATION_MESSAGES:
                    messages.append(_VALIDATION_MESSAGES[message])
        return " ".join(dict.fromkeys(messages)) or "invalid tool request"
    message = str(exc)
    if message in _VALIDATION_MESSAGES.values():
        return message
    return _VALIDATION_MESSAGES.get(message, "invalid tool request")


# 集中维护工具描述、参数合同和注册表；查询使用环境提供的可见范围，不在此触发训练。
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


# ── 能力合同与参数校验 ──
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
        if call.tool_name == "compare_baseline":
            requested = call.arguments.get("feature_set")
            if isinstance(requested, list) and any(
                x not in BASELINE_FEATURES for x in requested
            ):
                raise ValueError("unsupported baseline feature")
        jsonschema.validate(call.arguments, self.specs[call.tool_name].input_schema)

    # 生成当前注册工具的公开说明列表。
    def descriptors(self):
        return [s.descriptor() for s in self.specs.values()]


# ── 公共工具能力目录 ──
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
        "fetch_evidence": "Read a saved EvidenceCard event page by evidence_ids, offset and limit. Use card.page.next_offset to continue. The card retains its recorded facts, producer and source-query coverage; retrieval revisits existing evidence.",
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


# ── 工具执行与证据卡生成 ──
# 执行工具业务；环境负责权限、预算、事务回滚和时间前沿。
def execute_tool(env, call, call_id):
    a = call.arguments
    name = call.tool_name
    visible = env.replay.visible
    page = {"cursor": None, "truncated": False}
    if name == "advance_time":
        env._advance_window()
        if env.manifest is None:
            env.stop("stream_exhausted")
        return (
            {
                "window": env.manifest,
                "detector_processing": (
                    env.detector_window_timings[-1].get("processing", {})
                    if env.manifest
                    else {}
                ),
            },
            page,
            [],
            [],
        )
    if name == "describe_detector":
        return (
            {
                "capability": next(
                    t
                    for t in env.detectors.capabilities()
                    if t["template_id"] == a["template_id"]
                )
            },
            page,
            [],
            [],
        )
    # 知识请求通过独立服务返回，保持知识与原始证据分离。
    if env.registry.specs[name].category == "knowledge":
        if env.knowledge_service is None:
            raise FileNotFoundError("frozen knowledge service unavailable")
        if (
            name == "search_attack_knowledge"
            and not set(a.get("evidence_refs", [])) <= env.evidence.keys()
        ):
            raise ValueError("unknown knowledge evidence basis")
        response = env.knowledge_service.execute(name, a, call_id)
        return (
            {
                "knowledge_cards": response["knowledge_cards"],
                "relations": response.get("relations", []),
                "relations_truncated": response.get("relations_truncated", False),
            },
            response["page"],
            [],
            [],
        )
    if name == "fetch_knowledge":
        return (
            {
                "knowledge_cards": [
                    env.knowledge[k].model_dump() for k in a["knowledge_ids"]
                ]
            },
            page,
            [],
            [],
        )
    # 仅获取已存在且允许引用的调查卡片。
    if name.startswith("fetch_"):
        if name == "fetch_evidence":
            cards = [env.evidence[x] for x in a["evidence_ids"]]
        elif name == "fetch_anomalies":
            cards = [env.anomalies[x] for x in a["anomaly_ids"]]
        else:
            if env.memory_reader is None:
                raise ValueError("memory reader unavailable")
            return {"case": env.memory_reader(a["case_id"])}, page, [], []
        return (
            {
                "cards": [
                    (
                        card_view(
                            c.model_dump(), a.get("offset", 0), a.get("limit", 20)
                        )
                        if name == "fetch_evidence"
                        else c.model_dump()
                    )
                    for c in cards
                ],
                "node_uuids": sorted({n for c in cards for n in c.node_uuids}),
                "edge_ids": sorted({e for c in cards for e in c.edge_ids}),
            },
            page,
            [],
            [],
        )
    # 从后台已释放评分生成异常线索，查询不触发模型运行。
    if name in ("query_detector", "scan_statistical_anomalies"):
        if name == "scan_statistical_anomalies":
            if a["profile_id"] != "statistical_profile":
                raise ValueError("unknown profile")
            a = {**a, "detector_id": "statistical_profile"}
        tr = a["time_range"]
        offset = env._cursor(a)
        cards = env.detectors.query(
            a["detector_id"],
            tr["start"],
            tr["end"],
            visible,
            env.replay.edges,
            call_id,
            env.anomalies,
        )
        if a.get("entity_types"):
            cards = [
                c
                for c in cards
                if any(
                    env.adapter.node(n, visible).node_type in a["entity_types"]
                    for n in c.node_uuids
                )
            ]
        if a.get("target_refs"):
            cards = [c for c in cards if set(c.node_uuids) & set(a["target_refs"])]
        selected = cards[offset : offset + a["top_k"]]
        if offset + len(selected) < len(cards):
            page = {
                "cursor": env._cursor(a, offset + len(selected)),
                "truncated": True,
            }
        selected = [env.anomalies.get(c.anomaly_id, c) for c in selected]
        processing = (
            env.detector_window_timings[-1]
            .get("processing", {})
            .get(a["detector_id"], {})
        )
        return (
            {
                "anomalies": [c.model_dump() for c in selected],
                "processing": processing,
            },
            page,
            [],
            selected,
        )
    # 按工具类型分派统计比较、节点搜索和原始事件查询。
    if name == "compare_baseline":
        if a["reference_scope"] != env.task.partition:
            raise ValueError("cross-partition baseline")
        from detectors.inference import compare_reference

        node = env.adapter.node(a["node_uuid"], visible)
        interval = env.profiles.get("interval_ns", env.task.interval_ns)
        end = a.get("time_range", {}).get("end", visible.event_ns)
        start = a.get("time_range", {}).get(
            "start", max(env.task.start_ns, end - interval)
        )
        limit = a.get("limit", env.task.tool_limits[name]["limit"])
        found = env.adapter.query(
            visible,
            start,
            end,
            {node.node_uuid},
            direction="forward",
            limit=limit + 1,
        )
        rows = found[:limit]
        truncated = len(found) > limit
        if truncated:
            page = {"cursor": None, "truncated": True}
        coverage = {
            "start_ns": start,
            "end_ns": end,
            "direction": "outgoing",
            "current_sampling": "trailing interval visible prefix",
            "reference_sampling": "fixed interval active entity windows",
            "returned_edges": len(rows),
            "edge_limit": limit,
            "truncated": truncated,
            "partial_window": end - start < interval,
        }
        payload = {
            **compare_reference(rows, env.profiles, a["feature_set"], coverage),
            "node_uuids": sorted({node.node_uuid} | {e.dst_uuid for e in rows}),
            "edge_ids": [e.edge_id for e in rows],
            "edges": [e.model_dump() for e in rows],
        }
    elif name == "search_observed_entities":
        tr = a["time_range"]
        nodes = []
        for uuid in sorted(set(a.get("target_refs", env.observed_nodes))):
            node = env.adapter.node(uuid, visible)
            if str(node.attributes.get(a["attribute_name"])) == a[
                "attribute_value"
            ] and env.adapter.query(visible, tr["start"], tr["end"], {uuid}, limit=1):
                nodes.append(node)
        offset = env._cursor(a)
        more = offset + a["limit"] < len(nodes)
        nodes = nodes[offset : offset + a["limit"]]
        if more:
            page = {
                "cursor": env._cursor(a, offset + len(nodes)),
                "truncated": True,
            }
        rows = []
        payload = {
            "nodes": [n.model_dump() for n in nodes],
            "node_uuids": [n.node_uuid for n in nodes],
            "edge_ids": [],
        }
    else:
        tr = a["time_range"]
        offset = env._cursor(a)
        limit = a.get(
            "edge_limit",
            a.get(
                "limit",
                a.get("sample_size", env.task.tool_limits[name].get("limit")),
            ),
        )
        seed = a.get("seed_uuid", a.get("node_uuid"))
        # Keyset pagination, bounded database reads even on very large graphs.
        after = None
        if offset:
            if not isinstance(offset, int):
                raise ValueError("invalid cursor")
            # Cursor stores bounded page index; reconstruct from prior page cache.
            key = (
                name,
                digest({k: v for k, v in a.items() if k != "cursor"}),
                env.replay.sequence,
                offset,
            )
            if not hasattr(env, "page_keys") or key not in env.page_keys:
                raise ValueError("unknown cursor")
            after = env.page_keys[key]
        rows = env.adapter.query(
            visible,
            tr["start"],
            tr["end"],
            {seed} if seed else None,
            a.get("direction", "both"),
            a.get("relation_types", ()),
            after,
            limit + 1,
        )
        more = len(rows) > limit
        rows = rows[:limit]
        scanned_rows = rows
        if name == "sample_background" and a.get("node_types"):
            rows = [
                e
                for e in rows
                if any(
                    env.adapter.node(n, visible).node_type in a["node_types"]
                    for n in (e.src_uuid, e.dst_uuid)
                )
            ]
        nodes = sorted(
            {n for e in rows for n in (e.src_uuid, e.dst_uuid)}
            | ({seed} if seed else set())
        )
        if name == "trace_provenance" and len(nodes) > a["node_limit"]:
            kept = []
            seen = {seed}
            for e in rows:
                if len(seen | {e.src_uuid, e.dst_uuid}) > a["node_limit"]:
                    more = True
                    break
                kept.append(e)
                seen |= {e.src_uuid, e.dst_uuid}
            rows = kept
            nodes = sorted(seen)
        # Filtered background pages may be empty while later pages match.
        # Move past scanned rows, not only matches; provenance node limits
        # must instead resume after the last edge actually returned.
        cursor_rows = scanned_rows if name == "sample_background" else rows
        if more:
            page = {"cursor": None, "truncated": True}
        if more and cursor_rows:
            next_offset = offset + len(cursor_rows)
            if not hasattr(env, "page_keys"):
                env.page_keys = {}
            key = (
                name,
                digest({k: v for k, v in a.items() if k != "cursor"}),
                env.replay.sequence,
                next_offset,
            )
            env.page_keys[key] = (
                cursor_rows[-1].event_ns,
                cursor_rows[-1].edge_id,
            )
            page = {"cursor": env._cursor(a, next_offset), "truncated": True}
        payload = {
            "nodes": [env.adapter.node(n, visible).model_dump() for n in nodes],
            "edges": [e.model_dump() for e in rows],
            "node_uuids": nodes,
            "edge_ids": [e.edge_id for e in rows],
        }
    event_times = [e.event_ns for e in rows]
    body = {
        "visible_until_exclusive": visible.event_ns,
        "tool": name,
        "args": {k: v for k, v in a.items() if k != "cursor"},
        "payload": payload,
        "page": {"truncated": page["truncated"]},
    }
    card_id = "EV-" + digest(body)[7:27]
    card = env.evidence.get(card_id) or EvidenceCard(
        evidence_id=card_id,
        query_id="QRY-" + digest(body)[7:27],
        produced_by_call_id=call_id,
        basis_refs=call.basis_refs,
        event_time_min=min(event_times, default=None),
        event_time_max=max(event_times, default=None),
        visible_until_exclusive=visible.event_ns,
        source=name,
        node_uuids=payload["node_uuids"],
        edge_ids=payload["edge_ids"],
        observation=payload,
        raw_refs=payload["node_uuids"] + payload["edge_ids"],
        coverage=page,
        data_quality=(
            "comparison_incomplete"
            if name == "compare_baseline"
            and any(
                not row["comparison_complete"] for row in payload["reference"].values()
            )
            else "truncated" if page["truncated"] else "complete"
        ),
    )
    return {"evidence": [card.model_dump()]}, page, [card], []
