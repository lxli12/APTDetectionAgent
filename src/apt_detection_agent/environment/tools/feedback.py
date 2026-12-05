"""统一生成、决策校验与工具反馈，只公开单行原因和实际纠正约束。"""

from datetime import datetime, timezone
import re

import jsonschema
from pydantic import ValidationError


# 稳定原因码显式映射类别，不通过提示文字猜测错误种类。
_REASONS = {
    "malicious_close_requires_alert": ("STATE_CONFLICT", "case has no active evidence-supported alert, publish an alert before closing it as 'malicious'."),
    "current_detector_query_required": ("UNAVAILABLE", "current detector query is required first, call 'query_detector' with 'time' equal to 'current' before other investigation actions."),
    'event_not_observed': ('INVALID_REFERENCE', "'event_ids' contains an unobserved event, use IDs returned by detector leads or audit evidence."),
    'event_outside_visible_query_range': ('INVALID_ARGUMENT', "requested event is outside 'time_range' or the visible prefix, choose its released event-time interval."),
    'card_offset_exceeds_member_count': ('INVALID_ARGUMENT', "saved anomaly page offset exceeds its member count, use the returned 'next_page_token'."),
    'anomaly_event_lies_outside_exclusive_visibility': ('INVALID_REFERENCE', 'anomaly event is outside exclusive visibility, cite records from the released data prefix.'),
    'evidence_event_lies_outside_exclusive_visibility': ('INVALID_REFERENCE', 'evidence event is outside exclusive visibility, cite records from the released data prefix.'),
    'case_requires_source': ('INVALID_ARGUMENT', "opening a case requires 'sources', cite observed evidence or anomaly records."),
    'empty_event_bounds_must_both_be_null': ('INVALID_ARGUMENT', "empty event bounds must both be 'null', omit both event timestamps when there are no events."),
    'episode_bounds_must_align_to_utc_quarter_hour_windows': ('INVALID_ARGUMENT', 'episode bounds are not aligned, use UTC quarter-hour boundaries.'),
    'invalid_alert_transition': ('STATE_CONFLICT', 'alert cannot enter the requested state, modify or retract an active alert belonging to this case.'),
    'invalid_card_page': ('INVALID_ARGUMENT', "record page is invalid, use the returned 'next_page_token' with its original query."),
    'invalid_case_seeds': ('INVALID_REFERENCE', 'case seeds are invalid, use observed nodes supported by the supplied sources.'),
    'invalid_episode_bounds': ('INVALID_ARGUMENT', 'episode bounds are invalid, use a nonempty aligned interval within the dataset episode.'),
    'raw_edge_evidence_requires_actual_event_bounds': ('INVALID_ARGUMENT', 'raw edge evidence requires event bounds, supply the original event-time minimum and maximum.'),
    'node_not_observed': ('INVALID_REFERENCE', "'node_uuid' has not been observed, use an entity already returned in this investigation."),
    'stale_context': ('STATE_CONFLICT', 'decision uses stale context, submit a new decision using the latest state view.'),
    'task_must_freeze_complete_positive_tool_limits': ('INVALID_ARGUMENT', 'task tool limits are incomplete or nonpositive, prepare the task with complete positive limits.'),
    'decision_id_reused_with_different_memory_operations': ('STATE_CONFLICT', "'decision_id' was reused with different memory operations, use a new decision ID."),
    'duplicate_decision_id': ('STATE_CONFLICT', "'decision_id' was already used, submit a new decision ID."),
    'trigger_entity_must_already_be_observed': ('INVALID_REFERENCE', "trigger entity is unobserved, select 'node_uuid' from observed entities."),
    'new_trigger_deadline_must_be_in_the_future': ('INVALID_ARGUMENT', "'review_at' is not in the future, choose a time after the released data boundary."),
    'trigger_quota_exceeded_existing_subscriptions_are_retained': ('UNAVAILABLE', 'trigger quota is full, cancel obsolete conditions before adding subscriptions; existing subscriptions remain active.'),
    'unknown_tool': ('UNAVAILABLE', "'tool_name' is unknown, choose a name from the supplied tool registry."),
    'unknown_case': ('INVALID_REFERENCE', "'case_id' does not exist, use a case in the state view or open one first."),
    'unknown_task': ('INVALID_REFERENCE', "'task_id' does not exist, choose an existing task from memory."),
    'invalid_visible_time_range': ('INVALID_ARGUMENT', "'time_range' is invalid, require 'start' < 'end' within the released data prefix."),
    'unobserved_evidence_or_anomaly': ('INVALID_REFERENCE', 'source record has not been observed, retrieve its contents before citing it.'),
    'invalid_page_token': ('INVALID_ARGUMENT', "'page_token' is invalid, copy 'next_page_token' from the previous result and preserve the original query."),
    'invalid_memory_page_token': ('INVALID_ARGUMENT', "memory 'page_token' is invalid, copy 'next_page_token' from the previous memory result."),
    'memory_reader_unavailable': ('UNAVAILABLE', 'memory reader is unavailable, use existing record IDs and returned page tokens.'),
    'reference_must_exist_before_submission': ('INVALID_REFERENCE', 'referenced item does not exist before submission, create it in an earlier decision before referencing it.'),
    'hypothesis_must_exist_before_submission': ('INVALID_REFERENCE', "'hypothesis_ids' references a new or unknown hypothesis, create it before submission."),
    'target_case_mismatch': ('INVALID_REFERENCE', "target item belongs to another case, use its owning 'case_id'."),
    'notes_must_belong_to_one_case': ('INVALID_REFERENCE', "'notes' span different cases, submit notes belonging to one case."),
    'duplicate_note_in_request': ('INVALID_ARGUMENT', "'notes' repeats a note, include each 'note_id' only once."),
    'note_not_in_case': ('INVALID_REFERENCE', "'note_id' does not belong to this case, select a note owned by 'case_id'."),
    'new_note_requires_kind_and_sources': ('INVALID_ARGUMENT', "new note is missing 'kind' or 'sources', supply both fields."),
    'task_not_in_case': ('INVALID_REFERENCE', "'task_id' does not belong to this case, select a task owned by 'case_id'."),
    'task_requires_question': ('INVALID_ARGUMENT', "task has no 'question', supply the investigation question."),
    'hypothesis_not_in_case': ('INVALID_REFERENCE', "'hypothesis_ids' must identify hypothesis notes in this case, use existing notes with 'kind' equal to 'hypothesis'."),
    'self_link': ('INVALID_ARGUMENT', "'related_case_id' is the current case, select a different case."),
    'invalid_alert_nodes': ('INVALID_REFERENCE', "alert 'nodes' contains duplicate or unobserved entities, use unique observed 'node_uuid' values."),
    'node_not_supported': ('INVALID_REFERENCE', "alert node lacks supporting evidence, cite presented original evidence containing that 'node_uuid'."),
    'duplicate_source': ('INVALID_ARGUMENT', "'sources' repeats a record, include each 'record_id' only once."),
    'source_not_found': ('INVALID_REFERENCE', "source record does not exist, use an evidence or anomaly 'record_id' from this investigation."),
    'source_not_loaded': ('INVALID_REFERENCE', 'source contents have not been presented, read the record before citing it.'),
    'source_type_insufficient': ('INVALID_REFERENCE', 'sources lack original evidence, cite event or entity evidence rather than anomaly records alone.'),
    'wake_node_not_observed': ('INVALID_REFERENCE', "'wake.node_uuid' is unobserved, copy an entity ID already observed in this run."),
    'wake_must_be_future': ('INVALID_ARGUMENT', "'wake.after' is not in the future, choose a UTC time after the visible event-time boundary rather than wall-clock time."),
    'waiting_requires_wake_and_reason': ('INVALID_ARGUMENT', "'state' equal to 'waiting' requires 'reason' and 'wake', supply a future 'after' time or an observed 'node_uuid'."),
    'cancel_requires_reason': ('INVALID_ARGUMENT', "cancelling a task requires 'reason', explain why it should no longer be pursued."),
    'new_case_id_is_generated': ('INVALID_ARGUMENT', "'case_id' is generated for 'operation' equal to 'open', omit it and use the ID returned after success."),
    'case_id_required': ('INVALID_ARGUMENT', "'case_id' is missing, choose an existing case or open one first."),
    'entities_parameters': ('INVALID_ARGUMENT', "entity lookup contains incompatible parameters, use only 'operation' equal to 'entities' and 'node_uuid'."),
    'exact_event_lookup': ('INVALID_ARGUMENT', "exact event lookup contains incompatible filters, use 'event_ids' alone."),
    'record_time_unavailable': ('INVALID_ARGUMENT', "record has no usable event-time bounds, supply explicit 'start' and 'end'."),
    'empty_case_update': ('INVALID_ARGUMENT', "case update changes no question, supply the changed 'question' rather than rewriting unchanged state."),
    'invalid_utc_time': ('INVALID_ARGUMENT', "UTC time is invalid, use 'YYYY-MM-DDTHH:MM:SS[.fraction][Z]' with a valid calendar date."),
}


class FeedbackText(str):
    """携带字段位置的单行反馈，字符串正文供历史与模型直接消费。"""

    def __new__(cls, code, detail, field=None):
        """统一类别前缀与空白，字段位置独立于展示标点保存。"""
        value = super().__new__(cls, f"{code}: {' '.join(detail.split())}")
        value.code = code
        value.field = field
        return value

    def __getnewargs__(self):
        """让已有上下文副本保留反馈类别与字段位置。"""
        return self.code, self.partition(":")[2].strip(), self.field


class PublicValidationError(ValueError):
    """保留可公开原因及结构化字段位置的请求错误。"""

    def __init__(self, message, *, field=None):
        """复用原错误的字段信息，嵌套位置由调用方显式提供。"""
        feedback = message.feedback if isinstance(message, PublicValidationError) else concise_feedback(message)
        detail = feedback.partition(":")[2].strip()
        location = field or feedback.field
        if field and feedback.field:
            location = field + "." + feedback.field.removeprefix("action.")
            detail = detail.replace(f"field '{feedback.field}'", f"field '{location}'", 1)
        elif field:
            detail = f"field '{field}', {detail}"
        self.feedback = FeedbackText(feedback.code, detail, location)
        super().__init__(self.feedback)


def generation_error(response):
    """按真实结束原因区分长度耗尽、格式错误与服务异常。"""
    if not isinstance(response, dict):
        return None
    messages = {
        "thinking_limit": "LENGTH_LIMIT: thinking exhausted the output allowance, shorten thinking and produce complete final JSON within the allowance.",
        "thinking_unclosed": "FORMAT_ERROR: thinking has no closing '</think>' and no final JSON, close thinking and return one JSON object; the output limit was not reached.",
        "final_json_limit": "LENGTH_LIMIT: generation reached the output allowance before completing JSON, shorten the response and complete the object.",
        "output_limit": "LENGTH_LIMIT: generation reached the output allowance without final JSON, shorten the response and return one complete object.",
        "tool_call_limit": "LENGTH_LIMIT: generation reached the output allowance without a complete tool call, shorten thinking and arguments and issue one complete call.",
    }
    reason = response.get("invalid_generation_response")
    if isinstance(reason, str) and reason in messages:
        return messages[reason]
    if "invalid_provider_model" in response:
        return "RUNTIME_ERROR: service returned a different model, use the configured model endpoint."
    if "invalid_finish_reason" in response:
        return "RUNTIME_ERROR: generation did not finish normally, inspect the service failure before retrying."
    return None


def concise_feedback(message):
    """显式原因码决定类别，所有展示反馈统一为一行。"""
    if isinstance(message, FeedbackText):
        return message
    head, separator, detail = str(message).partition(":")
    categories = {"OK", "FORMAT_ERROR", "LENGTH_LIMIT", "INVALID_ARGUMENT", "INVALID_REFERENCE", "UNAVAILABLE", "STATE_CONFLICT", "RUNTIME_ERROR"}
    if head in categories and separator:
        return FeedbackText(head, detail.strip())
    if head in _REASONS:
        category, correction = _REASONS[head]
        return FeedbackText(category, correction)
    return FeedbackText("INVALID_ARGUMENT", detail.strip() if separator else str(message))


def action_feedback(message, requested, visible_until, *, tool_executed=False, memory_committed=False):
    """统一成功、拒绝与执行失败的反馈，保留真实执行状态和字段位置。"""
    message = message.feedback if isinstance(message, PublicValidationError) else concise_feedback(message)
    return {
        "code": message.code,
        "field": message.field,
        "message": str(message),
        "requested_action": requested,
        "visible_until_exclusive": visible_until,
        "tool_executed": tool_executed,
        "memory_committed": memory_committed,
    }


class ContractError(PublicValidationError):
    """固定合同原因码对应统一公开反馈。"""

    def __init__(self, code):
        """按固定原因码查找真实纠正约束。"""
        super().__init__(code)


def _field_path(parts):
    """限制字段路径字符及长度，不附带原始输入值。"""
    return ".".join(re.sub(r"[^a-zA-Z0-9_\[\]-]", "?", str(p))[:80] for p in parts) or "arguments"


def validate_references(refs, available, *, field, addressable=()):
    """沿用现有引用校验，区分可读取索引和未知身份。"""
    missing = set(refs) - set(available)
    if not missing:
        return
    retrievable = sorted(missing & set(addressable))
    unknown = len(missing - set(addressable))
    details = []
    if retrievable:
        details.append("index-only IDs " + ", ".join(repr(value) for value in retrievable[:8]))
    if unknown:
        details.append(f"{unknown} ID(s) absent from the visible scope")
    raise PublicValidationError(
        FeedbackText(
            "INVALID_REFERENCE",
            f"field '{field}' contains {'; '.join(details)}, read index-only records with 'read_records' before citing them; use only presented sources.",
            field,
        )
    )


def public_validation_error(exc, prefix=("action", "arguments")):
    """复用现有校验异常，提取字段及该分支真实约束，不重新校验请求。"""
    if isinstance(exc, PublicValidationError):
        return exc.feedback
    if isinstance(exc, jsonschema.ValidationError):
        while exc.validator == "oneOf" and isinstance(exc.instance, dict):
            branches = exc.schema.get("oneOf", [])
            discriminator = exc.schema.get("discriminator", {})
            tag = discriminator.get("propertyName")
            tag_value = exc.instance.get(tag)
            reference = discriminator.get("mapping", {}).get(tag_value) if isinstance(tag_value, str) else None
            path = _field_path([*prefix, *exc.absolute_path])
            token = exc.instance.get("page_token")
            if "page_token" in exc.instance and len(exc.instance) > 1 and any(
                b.get("required") == ["page_token"] and set(b.get("properties", {})) == {"page_token"} for b in branches
            ):
                cursor = token if isinstance(token, str) and re.fullmatch(r"Q[0-9]{6,12}:[0-9]{1,16}", token) else "<returned cursor>"
                example = f'{{"page_token":"{cursor}"}}'
                return FeedbackText("INVALID_ARGUMENT", f"field '{path}': to continue, pass only {example} using the returned cursor. For a new query, omit page_token.", path)
            matches = []
            for index, branch in enumerate(branches):
                if reference is not None and branch.get("$ref") == reference:
                    matches = [index]
                    break
                for key in ("tool_name", "operation"):
                    rule = branch.get("properties", {}).get(key, {})
                    values = rule.get("enum", [])
                    if key in exc.instance and (("const" in rule and exc.instance[key] == rule["const"]) or exc.instance[key] in values):
                        matches.append(index)
                        break
            if len(matches) != 1:
                forms = [b.get("properties", {}).get("operation", {}) for b in branches]
                if forms and all("const" in form for form in forms):
                    choices = ", ".join(
                        str(form["const"]) + " (" + ", ".join(k for k in b["required"] if k != "operation") + ")" for form, b in zip(forms, branches)
                    )
                    declared = {key for b in branches for key in b.get("properties", {})}
                    extra = ", ".join(repr(_field_path([k])) for k in sorted(exc.instance.keys() - declared))
                    correction = f"Remove undeclared {extra}. " if extra else ""
                    return FeedbackText("INVALID_ARGUMENT", f"field '{path}': {correction}Pass operation directly with its required fields: {choices}.", path)
                break
            errors = [e for e in exc.context if e.schema_path and e.schema_path[0] == matches[0]]
            direct = [e for e in errors if not e.path and e.validator in {"required", "additionalProperties"}]
            if direct:
                parts = []
                schema = direct[0].schema
                missing = [k for k in schema.get("required", []) if k not in exc.instance]
                extra = sorted(set(exc.instance) - set(schema.get("properties", {})))
                if missing:
                    parts.append("supply required " + ", ".join(repr(k) for k in missing))
                if extra and any(e.validator == "additionalProperties" for e in direct):
                    parts.append("remove undeclared " + ", ".join(repr(_field_path([k])) for k in extra))
                if parts:
                    return FeedbackText("INVALID_ARGUMENT", f"field '{path}': " + " and ".join(parts) + ". Pass these parameters directly.", path)
            error = next(iter(errors), None)
            if error is None:
                break
            exc = error
        path = _field_path([*prefix, *exc.absolute_path])
        if exc.validator in {"anyOf", "oneOf"} and exc.context:
            alternatives = {}
            for error in exc.context:
                alternatives.setdefault(error.schema_path[0], []).append(public_validation_error(error, prefix=prefix))
            detail = " OR ".join("(" + "; ".join(dict.fromkeys(str(e).partition(":")[2].strip() for e in errors)) + ")" for errors in alternatives.values())
            return FeedbackText("INVALID_ARGUMENT", f"field '{path}' must satisfy one alternative, {detail}", path)
        value = exc.validator_value
        if exc.validator == "required" and isinstance(exc.instance, dict):
            missing = ", ".join(repr(key) for key in value if key not in exc.instance)
            detail = f"field '{path}' is missing {missing}, supply these required fields"
        elif exc.validator == "additionalProperties" and isinstance(exc.instance, dict):
            extra = sorted(set(exc.instance) - set(exc.schema.get("properties", {})))
            allowed = ", ".join(repr(key) for key in exc.schema.get("properties", {})) or "no additional fields"
            detail = f"field '{path}' contains undeclared fields {', '.join(repr(_field_path([key])) for key in extra)}, allowed fields are {allowed}"
        elif exc.validator in {"enum", "const", "type"}:
            expected = ", ".join(repr(item) for item in value) if isinstance(value, list) else repr(value)
            detail = f"field '{path}' has an invalid {exc.validator}, expected {expected}"
        else:
            fixes = {
                "minimum": f"use a value >= {value}", "maximum": f"use a value <= {value}",
                "exclusiveMinimum": f"use a value > {value}", "exclusiveMaximum": f"use a value < {value}",
                "minItems": f"supply at least {value} items", "maxItems": f"supply at most {value} items",
                "minLength": f"supply at least {value} characters", "maxLength": f"supply at most {value} characters",
                "uniqueItems": "remove duplicate items", "pattern": f"match pattern '{value}'",
            }
            detail = f"field '{path}' violates '{exc.validator}', " + fixes.get(exc.validator, "match the declared constraint " + repr(value))
        return FeedbackText("INVALID_ARGUMENT", detail + ".", path)
    if isinstance(exc, ValidationError):
        messages = []
        fields = []
        category = "INVALID_ARGUMENT"
        for error in exc.errors(include_input=False, include_context=True, include_url=False):
            path = _field_path(error["loc"])
            fields.append(path)
            cause = error.get("ctx", {}).get("error")
            if isinstance(cause, PublicValidationError):
                category = cause.feedback.code
                correction = str(cause.feedback).partition(":")[2].strip()
            else:
                context = error.get("ctx", {})
                correction = {
                    "extra_forbidden": "remove this undeclared field", "missing": "supply this required field",
                    "literal_error": "use " + str(context.get("expected", "the declared value")),
                    "int_parsing": "supply an integer", "int_type": "supply an integer",
                    "string_type": "supply a string", "list_type": "supply a JSON array", "dict_type": "supply a JSON object",
                    "union_tag_invalid": "use discriminator " + repr(context.get("discriminator")) + " with one of " + str(context.get("expected_tags", "the declared tags")),
                    "union_tag_not_found": "supply discriminator " + repr(context.get("discriminator")) + " and that branch's fields",
                }.get(error["type"], error["msg"])
            messages.append(f"field '{path}' is invalid, {correction}")
        return FeedbackText(category, "; ".join(dict.fromkeys(messages)), fields[0] if len(fields) == 1 else None)
    return concise_feedback("INVALID_ARGUMENT: request does not match the tool contract, use the supplied decision and tool schemas.")


def is_contract_error(exc):
    """只有显式请求错误或字段约束错误可归为 invalid。"""
    if isinstance(exc, ValidationError):
        return all(
            error["type"] not in {"value_error", "assertion_error"} or isinstance(error.get("ctx", {}).get("error"), PublicValidationError)
            for error in exc.errors(include_input=False, include_url=False)
        )
    return isinstance(exc, (PublicValidationError, jsonschema.ValidationError))


def utc_ns(value):
    """UTC字符串精确解析为纳秒；允许省略Z，不经浮点时间戳。"""
    match = re.fullmatch(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?Z?", value)
    if not match:
        raise PublicValidationError("invalid_utc_time: use YYYY-MM-DDTHH:MM:SS[.fraction][Z], UTC")
    try:
        dt = datetime.strptime(match[1], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise PublicValidationError("invalid_utc_time") from exc
    delta = dt - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 10**9 + int((match[2] or "0").ljust(9, "0"))
