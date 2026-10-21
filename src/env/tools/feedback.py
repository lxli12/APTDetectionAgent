"""合同错误的公开反馈；只传播固定原因、字段约束和已净化的 RPC 提示。"""

import re
import jsonschema
from pydantic import ValidationError

# 仅公布固定的合同纠正提示；不把底层异常中的 SQL、地址或凭据送给策略。
_VALIDATION_MESSAGES = {
    "an attack hypothesis requires a competing benign explanation in the same case": "Include a competing benign hypothesis when proposing an attack hypothesis. Both may remain unresolved until evidence discriminates between them.",
    "decision id reused with different memory operations": "Use a new decision_id for a different memory transaction.",
    "update_case references belong to each typed change": "Put evidence_refs, anomaly_refs and knowledge_refs inside the specific update_case change they justify.",
    "trigger entity must already be observed": "Select node_uuid from entities already observed in this episode.",
    "trigger attribute is not in the configured whitelist": "Choose a trigger attribute from the configured attribute_fields list.",
    "new trigger deadline must be in the future": "Set review_at after the current released data time.",
    "trigger quota exceeded; existing subscriptions are retained": "The configured trigger quota is full. Keep existing subscriptions or cancel obsolete conditions before adding new ones.",
    "unknown tool": "Choose a tool_name from the supplied tool registry.",
    "unknown case": "Use an existing case_id from memory or open the case first.",
    "unknown hypothesis": "Use a hypothesis_id belonging to the focus case, or create it first.",
    "defer requires future trigger": "Provide a future data-time or observable activity trigger for defer_case.",
    "invalid case recovery": "Resume a deferred case or reopen a closed case using its corresponding operation.",
    "knowledge cannot establish raw fact": "Use evidence cards for observed facts; attach knowledge as interpretation.",
    "anomaly cannot establish fact": "Use anomaly cards as leads and cite raw evidence for factual assessments.",
    "assessment requires raw evidence": "Cite observed EvidenceCard IDs for this assessment.",
    "hypothesis verdict requires raw evidence": "Cite observed evidence when assigning a hypothesis verdict.",
    "invalid visible time range": "Choose start < end within the released data prefix.",
    "unobserved evidence or anomaly": "Retrieve evidence or anomaly records before referencing them in memory.",
    "gap requires question": "Provide the observable question this causal gap represents.",
    "gap resolution requires raw evidence": "Cite observed evidence that resolves the gap.",
    "unsupported memory operation": "Choose a memory operation from the decision schema.",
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
    # 周期背景采样门槛已停用，保留旧反馈定义供历史实现对照。
    # "reserved background monitoring slot is due": "background_monitoring_due: call sample_background before other investigation tools (fetch_case_digest is also allowed).",
    "time advance must declare WAIT": "time_advance_phase_mismatch: advance_time uses workflow_phase=wait; omit workflow_phase to let the runtime derive it.",
    "invalid cursor": "invalid_cursor: copy the cursor exactly from the original query result; use fetch_evidence offset for card event pages.",
    "close requires benign check or insufficiency boundary": "case_closure_requires_assessment: choose outcome=benign with a supported benign explanation, or outcome=inconclusive with the actual evidence boundary.",
    "memory reference absent from current context": "memory_reference_outside_context: use record IDs included in the current context; retrieve the needed evidence, anomaly, knowledge, or case records before submitting memory_ops that cite them.",
    "duplicate decision id": "duplicate_decision_id: use a new decision_id; do not reuse a prior decision ID.",
}


_CONTRACT_REASONS = frozenset(
    {
        "CORROBORATE requires a hypothesis",
        "EXPLAIN requires prior evidence or explicit knowledge gap",
        "alert edge not in evidence",
        "alert node lacks observed evidence",
        "alert requires supported attack and checked competing benign explanation",
        "anchor outside alert",
        "anomaly event lies outside exclusive visibility",
        "attach_knowledge requires known knowledge refs",
        "baseline comparison must declare normal_baseline scope",
        "basis ref outside context",
        "candidate requires observed source",
        "card offset exceeds edge count",
        "case outside current-window ablation context",
        "case requires source",
        "case target requires focus case",
        "case_lifetime query precedes case evidence",
        "case_lifetime requires focus case",
        "continuation requires all public initial-state references",
        "continuation visibility must be an aligned episode boundary",
        "cross-case gap mutation",
        "cross-partition baseline",
        "cross-partition scope",
        "current_window query crosses released window boundary",
        "deep investigation requires focus case",
        "defer requires future review",
        "detector does not produce local subgraphs",
        "duplicate hypothesis",
        "duplicate story edge",
        "empty event bounds must both be null",
        "entity detector action requires one explicit observed target",
        "episode bounds must align to UTC quarter-hour windows",
        "every ready node requires raw evidence",
        "evidence event lies outside exclusive visibility",
        "gap resolution requires evidence",
        "inference requires unresolved causal gap",
        "invalid alert transition",
        "invalid card page",
        "invalid case seeds",
        "invalid conflict resolution",
        "invalid episode bounds",
        "invalid or future alert edge",
        "invalid split",
        "knowledge basis outside observed context",
        "knowledge expansion requires an observed ATT&CK object",
        "knowledge gap outside context or focus case",
        "knowledge lookup requires explicit explanation level",
        "memory reader unavailable",
        "merge requires observed relation",
        "normal alternative must be benign",
        "observable not supported by partition schema",
        "observed story relation requires raw edge",
        "raw edge evidence requires actual event bounds",
        "relationship expansion is one hop per call",
        "seed not observed",
        "short_horizon query exceeds frozen task horizon",
        "split evidence connects components",
        "stale context",
        "story direction differs from raw edge",
        "story edge not grounded",
        "story edge requires original evidence",
        "story relation contradicts raw edge",
        "target level incompatible with tool",
        "target node not observed",
        "target refs differ from tool target",
        "task must freeze complete positive tool limits",
        "temporal scope incompatible with tool",
        "test requires frozen experiment",
        "unknown candidate",
        "unknown cursor",
        "unknown focus case",
        "unknown knowledge evidence basis",
        "unknown profile",
        "unobserved candidate node",
        "unobserved frontier",
        "unobserved knowledge",
        "unobserved provisional node",
        "unobserved storyline endpoint",
        "urgent actionable gap before time advance",
    }
)


class PublicValidationError(ValueError):
    """已由合同校验生成的公开提示；跨 RPC 保留而不再次压缩。"""


def _field_path(parts):
    # 路径只包含有限长度的字段字符，不附带输入值或异常上下文。
    return (
        ".".join(re.sub(r"[^a-zA-Z0-9_\[\]-]", "?", str(p))[:80] for p in parts)
        or "arguments"
    )


# ── 策略可见的固定纠错反馈 ──
# 把内部校验失败映射为可向策略公开的固定说明。
def public_validation_error(exc):
    if isinstance(exc, PublicValidationError):
        return str(exc)
    if isinstance(exc, jsonschema.ValidationError):
        path = _field_path(exc.absolute_path)
        fixes = {
            "required": "Supply the required fields listed in this tool's parameter contract.",
            "additionalProperties": "Remove undeclared fields; use only this tool's declared parameters.",
            "type": "Use the declared JSON type.",
            "enum": "Choose one of the declared values.",
            "minimum": "Use a value at or above the declared minimum.",
            "maximum": "Use a value at or below the declared maximum.",
            "minItems": "Supply the minimum number of items specified by the contract.",
        }
        detail = ""
        if exc.validator == "required" and isinstance(exc.instance, dict):
            detail = (
                " Missing fields: "
                + ", ".join(x for x in exc.validator_value if x not in exc.instance)
                + "."
            )
        elif exc.validator == "additionalProperties" and isinstance(exc.instance, dict):
            extra = sorted(set(exc.instance) - set(exc.schema.get("properties", {})))
            detail = (
                " Undeclared fields: "
                + ", ".join(_field_path([key]) for key in extra)
                + "."
            )
        elif exc.validator in ("type", "enum", "minimum", "maximum"):
            detail = " Expected: " + str(exc.validator_value) + "."
        return (
            f"Invalid tool parameter at {path}: {exc.validator}."
            + detail
            + " "
            + fixes.get(
                exc.validator, "Match the constraint in the tool's parameter contract."
            )
        )
    # Pydantic 包装的错误只提取字段与合同原因，不回传输入值。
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
                elif message in _CONTRACT_REASONS:
                    messages.append(
                        "Request rejected: "
                        + message
                        + ". Check this field in the decision schema."
                    )
                else:
                    correction = {
                        "extra_forbidden": "Remove this undeclared field.",
                        "missing": "Supply this required field.",
                        "literal_error": "Choose a declared value for this field.",
                        "int_parsing": "Supply an integer.",
                        "int_type": "Supply an integer.",
                        "string_type": "Supply a string.",
                        "list_type": "Supply a JSON array.",
                        "dict_type": "Supply a JSON object.",
                        "union_tag_invalid": "Choose a declared memory operation and its argument schema.",
                    }.get(
                        error["type"],
                        "Match the type and constraints in this field's decision schema.",
                    )
                    messages.append(
                        f"Invalid decision field {_field_path(error['loc'])}. {correction}"
                    )
        return " ".join(dict.fromkeys(messages)) or "invalid tool request"
    message = str(exc)
    if message in _VALIDATION_MESSAGES.values():
        return message
    if message in _VALIDATION_MESSAGES:
        return _VALIDATION_MESSAGES[message]
    if message in _CONTRACT_REASONS:
        return (
            "Request rejected: "
            + message
            + ". Correct the referenced state or fields before retrying."
        )
    return "invalid tool request"


def is_contract_error(exc):
    """仅声明的请求错误属于 invalid；实现异常不会伪装成模型动作错误。"""
    return isinstance(
        exc, (PublicValidationError, ValidationError, jsonschema.ValidationError)
    ) or (
        isinstance(exc, ValueError)
        and str(exc) in set(_VALIDATION_MESSAGES) | _CONTRACT_REASONS
    )
