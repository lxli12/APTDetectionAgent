"""合同错误的公开反馈；只传播固定原因、字段约束和已净化的 RPC 提示。"""

import json
import re

from pydantic import ValidationError
import jsonschema

# 仅公布固定的合同纠正提示；不把底层异常中的 SQL、地址或凭据送给策略。
_CONTRACT_ERRORS = {
    "event_not_observed": "Use event IDs already returned by detector leads or audit evidence in this run.",
    "event_outside_visible_query_range": "The requested event is outside time_range or the visible prefix; choose its actual released event-time interval.",
    "card_offset_exceeds_member_count": "The saved anomaly page offset exceeds its member count; use page.next_offset from that record.",
    "ready_to_alert_requires_benign_review": "Before setting ready_to_alert, evaluate the competing benign hypothesis using observed evidence. Revise it to supported, weakened or rejected with evidence_refs; an open hypothesis has not been reviewed. Retain unresolved status if the evidence cannot discriminate.",
    "corroborate_requires_a_hypothesis": "CORROBORATE requires a hypothesis in the focused case. Create it with update_case.changes (references inside that change), or use an allowed investigative phase to collect evidence first.",
    "explain_requires_prior_evidence_or_explicit_knowledge_gap": "EXPLAIN requires a current-context evidence reference or an open knowledge gap of the focused case. Fetch an addressable evidence card first, or investigate before explaining; case and anomaly IDs alone are insufficient.",
    "alert_edge_not_in_evidence": "alert edge not in evidence. Correct the referenced state or fields before retrying.",
    "alert_node_lacks_observed_evidence": "alert node lacks observed evidence. Correct the referenced state or fields before retrying.",
    "alert_requires_supported_attack_and_checked_competing_benign_explanation": "alert requires supported attack and checked competing benign explanation. Correct the referenced state or fields before retrying.",
    "anchor_outside_alert": "anchor outside alert. Correct the referenced state or fields before retrying.",
    "anomaly_event_lies_outside_exclusive_visibility": "anomaly event lies outside exclusive visibility. Correct the referenced state or fields before retrying.",
    "attach_knowledge_requires_known_knowledge_refs": "attach_knowledge requires known knowledge refs. Correct the referenced state or fields before retrying.",
    "baseline_comparison_must_declare_normal_baseline_scope": "baseline comparison must declare normal_baseline scope. Correct the referenced state or fields before retrying.",
    "candidate_requires_observed_source": "candidate requires observed source. Correct the referenced state or fields before retrying.",
    "card_offset_exceeds_edge_count": "card offset exceeds edge count. Correct the referenced state or fields before retrying.",
    "case_outside_current_window_ablation_context": "case outside current-window ablation context. Correct the referenced state or fields before retrying.",
    "case_requires_source": "case requires source. Correct the referenced state or fields before retrying.",
    "case_target_requires_focus_case": "case target requires focus case. Correct the referenced state or fields before retrying.",
    "case_lifetime_query_precedes_case_evidence": "case_lifetime starts at focus_case.event_time_start. For earlier observed-entity history, use a graph query with released_history; keep time_range inside the released prefix.",
    "tool_not_available": "Choose a tool from the current tools list; this capability is not deployed in the current environment.",
    "case_not_presented": "Choose an existing case_id from the focus case or L2.cases.",
    "case_lifetime_requires_focus_case": "case_lifetime requires focus case. Correct the referenced state or fields before retrying.",
    "continuation_requires_all_public_initial_state_references": "continuation requires all public initial-state references. Correct the referenced state or fields before retrying.",
    "continuation_visibility_must_be_an_aligned_episode_boundary": "continuation visibility must be an aligned episode boundary. Correct the referenced state or fields before retrying.",
    "cross_case_gap_mutation": "cross-case gap mutation. Correct the referenced state or fields before retrying.",
    "current_window_query_crosses_released_window_boundary": "current_window query crosses released window boundary. Correct the referenced state or fields before retrying.",
    "deep_investigation_requires_focus_case": "deep investigation requires focus case. Correct the referenced state or fields before retrying.",
    "defer_requires_future_review": "defer requires future review. Correct the referenced state or fields before retrying.",
    "detector_does_not_produce_local_subgraphs": "detector does not produce local subgraphs. Correct the referenced state or fields before retrying.",
    "duplicate_hypothesis": "duplicate hypothesis. Correct the referenced state or fields before retrying.",
    "duplicate_story_edge": "duplicate story edge. Correct the referenced state or fields before retrying.",
    "empty_event_bounds_must_both_be_null": "empty event bounds must both be null. Correct the referenced state or fields before retrying.",
    "entity_detector_action_requires_one_explicit_observed_target": "entity detector action requires one explicit observed target. Correct the referenced state or fields before retrying.",
    "episode_bounds_must_align_to_utc_quarter_hour_windows": "episode bounds must align to UTC quarter-hour windows. Correct the referenced state or fields before retrying.",
    "every_ready_node_requires_raw_evidence": "every ready node requires raw evidence. Correct the referenced state or fields before retrying.",
    "evidence_event_lies_outside_exclusive_visibility": "evidence event lies outside exclusive visibility. Correct the referenced state or fields before retrying.",
    "gap_resolution_requires_evidence": "gap resolution requires evidence. Correct the referenced state or fields before retrying.",
    "inference_requires_unresolved_causal_gap": "inference requires unresolved causal gap. Correct the referenced state or fields before retrying.",
    "invalid_alert_transition": "invalid alert transition. Correct the referenced state or fields before retrying.",
    "invalid_card_page": "invalid card page. Correct the referenced state or fields before retrying.",
    "invalid_case_seeds": "invalid case seeds. Correct the referenced state or fields before retrying.",
    "invalid_conflict_resolution": "invalid conflict resolution. Correct the referenced state or fields before retrying.",
    "invalid_episode_bounds": "invalid episode bounds. Correct the referenced state or fields before retrying.",
    "invalid_or_future_alert_edge": "invalid or future alert edge. Correct the referenced state or fields before retrying.",
    "invalid_split": "invalid split. Correct the referenced state or fields before retrying.",
    "knowledge_basis_outside_observed_context": "knowledge basis outside observed context. Correct the referenced state or fields before retrying.",
    "knowledge_expansion_requires_an_observed_att_ck_object": "knowledge expansion requires an observed ATT&CK object. Correct the referenced state or fields before retrying.",
    "knowledge_gap_outside_context_or_focus_case": "knowledge gap outside context or focus case. Correct the referenced state or fields before retrying.",
    "knowledge_lookup_requires_explicit_explanation_level": "knowledge lookup requires explicit explanation level. Correct the referenced state or fields before retrying.",
    "merge_requires_observed_relation": "merge requires observed relation. Correct the referenced state or fields before retrying.",
    "normal_alternative_must_be_benign": "normal alternative must be benign. Correct the referenced state or fields before retrying.",
    "observable_not_supported_by_environment_schema": "Choose an observable type supported by context.L0.schema. Correct the referenced state or fields before retrying.",
    "observed_story_relation_requires_raw_edge": "observed story relation requires raw edge. Correct the referenced state or fields before retrying.",
    "raw_edge_evidence_requires_actual_event_bounds": "raw edge evidence requires actual event bounds. Correct the referenced state or fields before retrying.",
    "relationship_expansion_is_one_hop_per_call": "relationship expansion is one hop per call. Correct the referenced state or fields before retrying.",
    "seed_not_observed": "seed not observed. Correct the referenced state or fields before retrying.",
    "short_horizon_query_exceeds_frozen_task_horizon": "short_horizon query exceeds frozen task horizon. Correct the referenced state or fields before retrying.",
    "split_evidence_connects_components": "split evidence connects components. Correct the referenced state or fields before retrying.",
    "stale_context": "stale context. Correct the referenced state or fields before retrying.",
    "story_direction_differs_from_raw_edge": "story direction differs from raw edge. Correct the referenced state or fields before retrying.",
    "story_edge_not_grounded": "story edge not grounded. Correct the referenced state or fields before retrying.",
    "story_edge_requires_original_evidence": "story edge requires original evidence. Correct the referenced state or fields before retrying.",
    "story_relation_contradicts_raw_edge": "story relation contradicts raw edge. Correct the referenced state or fields before retrying.",
    "target_level_incompatible_with_tool": "target level incompatible with tool. Correct the referenced state or fields before retrying.",
    "target_node_not_observed": "target node not observed. Correct the referenced state or fields before retrying.",
    "target_refs_differ_from_tool_target": "target refs differ from tool target. Correct the referenced state or fields before retrying.",
    "task_must_freeze_complete_positive_tool_limits": "task must freeze complete positive tool limits. Correct the referenced state or fields before retrying.",
    "temporal_scope_incompatible_with_tool": "temporal scope incompatible with tool. Correct the referenced state or fields before retrying.",
    "test_requires_frozen_experiment": "test requires frozen experiment. Correct the referenced state or fields before retrying.",
    "unknown_candidate": "unknown candidate. Correct the referenced state or fields before retrying.",
    "unknown_cursor": "unknown cursor. Correct the referenced state or fields before retrying.",
    "unknown_focus_case": "unknown focus case. Correct the referenced state or fields before retrying.",
    "unknown_knowledge_evidence_basis": "unknown knowledge evidence basis. Correct the referenced state or fields before retrying.",
    "unknown_profile": "unknown profile. Correct the referenced state or fields before retrying.",
    "unobserved_candidate_node": "unobserved candidate node. Correct the referenced state or fields before retrying.",
    "unobserved_frontier": "unobserved frontier. Correct the referenced state or fields before retrying.",
    "unobserved_knowledge": "unobserved knowledge. Correct the referenced state or fields before retrying.",
    "unobserved_provisional_node": "unobserved provisional node. Correct the referenced state or fields before retrying.",
    "unobserved_storyline_endpoint": "unobserved storyline endpoint. Correct the referenced state or fields before retrying.",
    "urgent_actionable_gap_before_time_advance": "urgent actionable gap before time advance. Correct the referenced state or fields before retrying.",
    "an_attack_hypothesis_requires_a_competing_benign_explanation_in_the_same_case": "Include a competing benign hypothesis when proposing an attack hypothesis. Both may remain unresolved until evidence discriminates between them.",
    "decision_id_reused_with_different_memory_operations": "Use a new decision_id for a different memory transaction.",
    "update_case_references_belong_to_each_typed_change": "Put evidence_refs, anomaly_refs and knowledge_refs inside the specific update_case change they justify.",
    "trigger_entity_must_already_be_observed": "Select node_uuid from entities already observed in this episode.",
    "trigger_attribute_is_not_in_the_configured_whitelist": "Choose a trigger attribute from the configured attribute_fields list.",
    "new_trigger_deadline_must_be_in_the_future": "Set review_at after the current released data time.",
    "trigger_quota_exceeded_existing_subscriptions_are_retained": "The configured trigger quota is full. Keep existing subscriptions or cancel obsolete conditions before adding new ones.",
    "unknown_tool": "Choose a tool_name from the supplied tool registry.",
    "unknown_case": "Use an existing case_id from memory or open the case first.",
    "unknown_hypothesis": "Use a hypothesis_id belonging to the focus case, or create it first.",
    "defer_requires_future_trigger": "Provide a future data-time or observable activity trigger for defer_case.",
    "invalid_case_recovery": "Resume a deferred case or reopen a closed case using its corresponding operation.",
    "knowledge_cannot_establish_raw_fact": "Use evidence cards for observed facts; attach knowledge as interpretation.",
    "anomaly_cannot_establish_fact": "Use anomaly cards as leads and cite raw evidence for factual assessments.",
    "assessment_requires_raw_evidence": "Cite observed EvidenceCard IDs for this assessment.",
    "hypothesis_verdict_requires_raw_evidence": "Cite observed evidence when assigning a hypothesis verdict.",
    "invalid_visible_time_range": "Choose start < end within the released data prefix.",
    "unobserved_evidence_or_anomaly": "Retrieve evidence or anomaly records before referencing them in memory.",
    "gap_requires_question": "Provide the observable question this causal gap represents.",
    "gap_resolution_requires_raw_evidence": "Cite observed evidence that resolves the gap.",
    "unsupported_memory_operation": "Choose a memory operation from the decision schema.",
    "investigation_basis_required": "set next_action.arguments.basis_refs to evidence or anomaly IDs in the current context that motivate this query.",
    "exact_event_lookup_parameters": "For exact event_ids lookup, omit cursor and node_types, and set sample_size to at least the number of IDs within the configured limit.",
    "normal_profile_feature_unsupported": "choose event_count, fanout, rarity or destination_novelty.",
    "comparison_incomplete": "record this comparison as unresolved; use complete observations for supporting or refuting claims.",
    "benign_closure_requires_support": "establish an evidence-backed supported benign hypothesis, or select outcome=inconclusive with its evidence boundary.",
    "closure_boundary_required": "describe the unresolved evidence boundary for outcome=inconclusive.",
    "active_alert_requires_review": "resolve the active alert through the alert lifecycle before closing its case.",
    "closure_conflicting_hypotheses": "reconcile the supported attack hypothesis before a benign closure.",
    "focus_case_mismatch": "use the same case for this decision and its memory updates.",
    "tool_phase_mismatch": "omit workflow_phase for runtime routing, or select a phase from the chosen tool allowed_phases.",
    "focus_case_required": "investigate/explain/corroborate/decide require an existing focus case or open_case; omit workflow_phase to let runtime route an initial window query.",
    "knowledge_level_mismatch": "raw provenance and memory tools require knowledge_level=none; observable/tactic/technique levels are for knowledge lookup only.",
    "invalid_target_refs": "omit optional target_refs, or supply a nonempty unique list matching the tool targets.",
    "target_refs_mismatch": "target_refs must equal the requested evidence_ids/anomaly_ids/knowledge_ids, or omit target_refs.",
    "time_advance_phase_mismatch": "advance_time uses workflow_phase=wait; omit workflow_phase to let the runtime derive it.",
    "invalid_cursor": "copy the cursor exactly from the original query result; use fetch_evidence offset for card event pages.",
    "duplicate_decision_id": "use a new decision_id; do not reuse a prior decision ID.",
    "entity_activity_requires_an_observed_node_and_optional_relation": "Supply node_uuid and optional relation for entity_activity; omit attribute and deadline fields.",
    "attribute_match_requires_field_and_value": "Supply field and value for attribute_match; omit node, relation and deadline fields.",
    "time_deadline_requires_review_at": "Supply review_at for time_deadline; omit node, relation and attribute fields.",
}


class PublicValidationError(ValueError):
    """已由合同校验生成的公开提示；跨 RPC 保留而不再次压缩。"""


def rejection_feedback(error, requested, visible_until):
    """保留拒绝的原请求和稳定规则，明确事务与工具均未执行。"""
    head, _, detail = error.partition(":")
    code = head if re.fullmatch(r"[a-z_]+", head) else "invalid_request"
    location = re.search(
        r"Invalid (?:decision field |tool parameter at )([^:]*):", detail
    )
    field = location.group(1) if location else None
    return {
        "code": code,
        "field": field,
        "message": error,
        "requested_action": requested,
        "visible_until_exclusive": visible_until,
        "tool_executed": False,
        "memory_committed": False,
    }


class ContractError(PublicValidationError):
    """稳定错误码决定反馈；提示文字不参与错误分类。"""

    def __init__(self, code):
        self.code = code
        super().__init__(f"{code}: {_CONTRACT_ERRORS[code]}")


def _field_path(parts):
    # 路径只包含有限长度的字段字符，不附带输入值或异常上下文。
    return (
        ".".join(re.sub(r"[^a-zA-Z0-9_\[\]-]", "?", str(p))[:80] for p in parts)
        or "arguments"
    )


# ── 策略可见的固定纠错反馈 ──
def validate_references(refs, available, *, field, addressable=()):
    """Reject absent evidence without echoing arbitrary model-supplied strings."""
    missing = set(refs) - set(available)
    if not missing:
        return
    retrievable = sorted(missing & set(addressable))
    unknown = len(missing - set(addressable))
    details = []
    if retrievable:
        details.append("index-only IDs " + json.dumps(retrievable[:8]))
    if unknown:
        details.append(f"{unknown} ID(s) absent from the visible reference scope")
    code = (
        "memory_reference_outside_context"
        if field.startswith("memory_ops.")
        else "reference_not_presented"
    )
    raise PublicValidationError(
        f"{code}: {field}: {'; '.join(details)}. "
        "Use context.references.basis_refs for justification. "
        "Keep index-only retrieval targets in the selected read tool's arguments (record_ids or knowledge_ids), "
        "not in basis_refs or memory updates; fetch first, then interpret."
    )


# 把内部校验失败映射为可向策略公开的固定说明。
def public_validation_error(exc, prefix=("next_action", "arguments")):
    if isinstance(exc, PublicValidationError):
        return str(exc)
    if isinstance(exc, jsonschema.ValidationError):
        # 按公开判别字段选择实际操作分支，避免混入其他工具或记忆操作的错误。
        while exc.validator == "oneOf" and isinstance(exc.instance, dict):
            branches = exc.schema.get("oneOf", [])
            discriminator = exc.schema.get("discriminator", {})
            tag = discriminator.get("propertyName")
            reference = discriminator.get("mapping", {}).get(exc.instance.get(tag))
            selected = next(
                (
                    i
                    for i, branch in enumerate(branches)
                    if (reference is not None and branch.get("$ref") == reference)
                    or (
                        any(
                            key in exc.instance
                            and branch.get("properties", {}).get(key, {}).get("const")
                            == exc.instance[key]
                            for key in (
                                "tool_name",
                                "operation",
                                "view",
                                "record_type",
                                "action",
                            )
                        )
                    )
                ),
                None,
            )
            error = next(
                (
                    e
                    for e in exc.context
                    if e.schema_path and e.schema_path[0] == selected
                ),
                None,
            )
            if error is None:
                break
            exc = error
        path = _field_path([*prefix, *exc.absolute_path])
        # anyOf 的各项是可选修正方案，保留路径与约束，不回显模型输入。
        if exc.validator == "anyOf" and exc.context:
            alternatives = {}
            for error in exc.context:
                branch = error.schema_path[0]
                alternatives.setdefault(branch, []).append(
                    public_validation_error(error, prefix=prefix)
                )
            return (
                f"Invalid decision field {path}: satisfy one alternative: "
                + " OR ".join(
                    "[" + " ".join(dict.fromkeys(errors)) + "]"
                    for errors in alternatives.values()
                )
            )
        fixes = {
            "required": "Supply the missing fields at this location.",
            "additionalProperties": "Remove undeclared fields at this location.",
            "type": "Use the declared JSON type.",
            "enum": "Choose one of the declared values.",
            "minimum": "Use a value at or above the declared minimum.",
            "maximum": "Use a value at or below the declared maximum.",
            "minItems": "Supply at least the declared number of items.",
            "maxItems": "Split the request into pages within the declared item limit.",
            "uniqueItems": "Remove duplicate IDs.",
            "const": "Use the declared fixed value.",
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
        elif exc.validator in (
            "type",
            "enum",
            "const",
            "minimum",
            "maximum",
            "minItems",
            "maxItems",
        ):
            detail = " Expected: " + str(exc.validator_value) + "."
        return (
            (
                f"Invalid decision field {path}: {exc.validator}."
                if path.startswith("memory_ops")
                else f"Invalid tool parameter at {path}: {exc.validator}."
            )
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
            include_input=False, include_context=True, include_url=False
        ):
            if error["type"] == "extra_forbidden" and error["loc"] == (
                "next_action",
                "target_refs",
            ):
                messages.append(
                    "target_refs_location: place target_refs inside next_action.arguments when supported by the tool; omit it for an unrestricted window query."
                )
            else:
                cause = error.get("ctx", {}).get("error")
                if isinstance(cause, PublicValidationError):
                    messages.append(f"{_field_path(error['loc'])}: {cause}")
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
                        "union_tag_invalid": "Use a declared memory op with its arguments object; tool calls belong in next_action, not memory_ops.",
                        "union_tag_not_found": "Supply op and arguments for each memory operation; put operation parameters inside arguments.",
                    }.get(
                        error["type"],
                        "Match the type and constraints in this field's decision schema.",
                    )
                    if error["type"] in {"union_tag_invalid", "union_tag_not_found"}:
                        discriminator = error.get("ctx", {}).get("discriminator", "")
                        if discriminator != "'op'":
                            correction = (
                                "Supply a declared value for discriminator "
                                + _field_path([discriminator.strip("'\"")])
                                + "; match that branch's fields."
                            )
                    messages.append(
                        f"Invalid decision field {_field_path(error['loc'])}. {correction}"
                    )
        return " ".join(dict.fromkeys(messages)) or "invalid tool request"
    return "invalid tool request"


def is_contract_error(exc):
    """只有显式请求错误或字段约束错误可归为 invalid。"""
    if isinstance(exc, ValidationError):
        return all(
            error["type"] not in {"value_error", "assertion_error"}
            or isinstance(error.get("ctx", {}).get("error"), PublicValidationError)
            for error in exc.errors(include_input=False, include_url=False)
        )
    return isinstance(exc, (PublicValidationError, jsonschema.ValidationError))
