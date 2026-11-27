"""合同错误的公开反馈；只传播固定原因、字段约束和已净化的 RPC 提示。"""

# 模块关系：合同错误的公开反馈；只传播固定原因、字段约束和已净化的 RPC 提示。

import json
import re

from pydantic import ValidationError
import jsonschema

# 仅公布固定的合同纠正提示；不把底层异常中的 SQL、地址或凭据送给策略。
_CONTRACT_ERRORS = {
    "event_not_observed": "Use event IDs already returned by detector leads or audit evidence in this run.",
    "event_outside_visible_query_range": "The requested event is outside time_range or the visible prefix; choose its actual released event-time interval.",
    "card_offset_exceeds_member_count": "The saved anomaly page offset exceeds its member count; use page.next_offset from that record.",
    "anomaly_event_lies_outside_exclusive_visibility": "anomaly event lies outside exclusive visibility. Correct the referenced state or fields before retrying.",
    "card_offset_exceeds_edge_count": "card offset exceeds edge count. Correct the referenced state or fields before retrying.",
    "case_requires_source": "case requires source. Correct the referenced state or fields before retrying.",
    "continuation_requires_all_public_initial_state_references": "continuation requires all public initial-state references. Correct the referenced state or fields before retrying.",
    "continuation_visibility_must_be_an_aligned_episode_boundary": "continuation visibility must be an aligned episode boundary. Correct the referenced state or fields before retrying.",
    "empty_event_bounds_must_both_be_null": "empty event bounds must both be null. Correct the referenced state or fields before retrying.",
    "episode_bounds_must_align_to_utc_quarter_hour_windows": "episode bounds must align to UTC quarter-hour windows. Correct the referenced state or fields before retrying.",
    "evidence_event_lies_outside_exclusive_visibility": "evidence event lies outside exclusive visibility. Correct the referenced state or fields before retrying.",
    "invalid_alert_transition": "invalid alert transition. Correct the referenced state or fields before retrying.",
    "invalid_card_page": "invalid card page. Correct the referenced state or fields before retrying.",
    "invalid_case_seeds": "invalid case seeds. Correct the referenced state or fields before retrying.",
    "invalid_episode_bounds": "invalid episode bounds. Correct the referenced state or fields before retrying.",
    "observable_not_supported_by_environment_schema": "Choose an observable type supported by context.environment.schema. Correct the referenced state or fields before retrying.",
    "raw_edge_evidence_requires_actual_event_bounds": "raw edge evidence requires actual event bounds. Correct the referenced state or fields before retrying.",
    "node_not_observed": "Use node_uuid from an already observed entity.",
    "stale_context": "stale context. Correct the referenced state or fields before retrying.",
    "task_must_freeze_complete_positive_tool_limits": "task must freeze complete positive tool limits. Correct the referenced state or fields before retrying.",
    "test_requires_frozen_experiment": "test requires frozen experiment. Correct the referenced state or fields before retrying.",
    "decision_id_reused_with_different_memory_operations": "Use a new decision_id for a different memory transaction.",
    "trigger_entity_must_already_be_observed": "Select node_uuid from entities already observed in this episode.",
    "new_trigger_deadline_must_be_in_the_future": "Set review_at after the current released data time.",
    "trigger_quota_exceeded_existing_subscriptions_are_retained": "The configured trigger quota is full. Keep existing subscriptions or cancel obsolete conditions before adding new ones.",
    "unknown_tool": "Choose a tool_name from the supplied tool registry.",
    "unknown_case": "Use an existing case_id from memory or open the case first.",
    "invalid_visible_time_range": "Choose start < end within the released data prefix.",
    "unobserved_evidence_or_anomaly": "Retrieve evidence or anomaly records before referencing them in memory.",
    "comparison_incomplete": "record this comparison as unresolved; use complete observations for supporting or refuting claims.",
    "invalid_page_token": "Use only page_token copied from next_page_token of the previous result.",
    "duplicate_decision_id": "use a new decision_id; do not reuse a prior decision ID.",
}


# 类型职责：已由合同校验生成的公开提示；跨 RPC 保留而不再次压缩。
class PublicValidationError(ValueError):
    """已由合同校验生成的公开提示；跨 RPC 保留而不再次压缩。"""


# 输入：模型适配层返回的字典；返回：固定生成失败原因，正常响应返回 None。
# 调查动作与历史摘要共用，避免把额度耗尽误报为缺少业务字段。
def generation_error(response):
    if not isinstance(response, dict):
        return None
    reason = response.get("invalid_generation_response")
    messages = {
        "thinking_limit": "generation_limit: Output budget exhausted before thinking closed; no final JSON was produced.",
        "thinking_unclosed": "thinking_unclosed: Thinking did not close; no final JSON was produced. The output limit was not reached.",
        "final_json_limit": "generation_limit: Final JSON was truncated at the output limit.",
        "output_limit": "generation_limit: Output budget exhausted without a complete final JSON object.",
    }
    if isinstance(reason, str) and reason in messages:
        return messages[reason]
    if "invalid_provider_model" in response:
        return "provider_model_error: The service returned a model different from the configured model."
    if "invalid_finish_reason" in response:
        return "generation_failed: The service did not finish normally: " + json.dumps(
            response["invalid_finish_reason"]
        )
    return None


# 输入：error：待分类或向调用方传播的异常。
#       requested：模型原始提议或服务响应，不应在补全时原地改写。
#       visible_until：当前允许公开数据的 UTC 纳秒上界，右端不含。
# 返回：字典（code, field, message, requested_action, visible_until_exclusive,
# tool_executed, memory_committed）。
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


# 类型职责：稳定错误码决定反馈；提示文字不参与错误分类。
class ContractError(PublicValidationError):
    """稳定错误码决定反馈；提示文字不参与错误分类。"""

    # 用途：初始化 ContractError 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：code：稳定错误码。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, code):
        self.code = code
        super().__init__(f"{code}: {_CONTRACT_ERRORS[code]}")


# 用途：从校验器路径提取可读字段位置，便于模型定位参数错误。
# 输入：parts：路径或字段层级的片段序列。
# 返回：'.'.join((re.sub('[^a-zA-Z0-9_\\[\\]-]', '?', str(p))[:80] for p in parts)) or
# 'arguments'。
def _field_path(parts):
    # 路径只包含有限长度的字段字符，不附带输入值或异常上下文。
    return (
        ".".join(re.sub(r"[^a-zA-Z0-9_\[\]-]", "?", str(p))[:80] for p in parts)
        or "arguments"
    )


# ── 策略可见的固定纠错反馈 ──
# 用途：区分未观察、未加载和可引用的记录，拒绝模型引用不存在的依据。
# 输入：refs：需要校验的引用集合。
#       available：当前实际可引用的对象集合。
#       field：错误所属字段或待处理字段名。
#       addressable：已保存且可通过读取工具取回的记录集合；默认 ()。
# 返回：None。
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
        "Read these record_ids with read_records before citing them in sources. "
        "Use only records whose content has actually been presented."
    )


# 用途：把内部校验失败映射为可向策略公开的固定说明。
# 输入：exc：待分类或向调用方传播的异常。
#       prefix：校验错误路径的前缀；默认 ('action', 'arguments')。
# 返回：str(exc)；或 f'Invalid decision field {path}: satisfy one alternative: ' + ' OR
# '.join(('[' + ' '.join(dict.fromkeys(errors)) + ']' for errors in alternatives.v…；或
# (f'Invalid decision field {path}: {exc.validator}.' if path.startswith('memory_ops')
# else f'Invalid tool parameter at {path}: {exc.validator}.') + …；或 其他分支见函数内 return。
def public_validation_error(exc, prefix=("action", "arguments")):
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
                    "union_tag_invalid": "Use a declared memory op with its arguments object; tool calls belong in action, not memory_ops.",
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


# 输入：exc：待分类或向调用方传播的异常。
# 返回：all((error['type'] not in {'value_error', 'assertion_error'} or
# isinstance(error.get('ctx', {}).get('error'), PublicValidationError) for error in e…；或
# isinstance(exc, (PublicValidationError, jsonschema.ValidationError))。
def is_contract_error(exc):
    """只有显式请求错误或字段约束错误可归为 invalid。"""
    if isinstance(exc, ValidationError):
        return all(
            error["type"] not in {"value_error", "assertion_error"}
            or isinstance(error.get("ctx", {}).get("error"), PublicValidationError)
            for error in exc.errors(include_input=False, include_url=False)
        )
    return isinstance(exc, (PublicValidationError, jsonschema.ValidationError))
