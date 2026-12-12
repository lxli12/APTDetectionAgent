"""统一生成、决策校验与工具反馈，只公开单行原因和实际纠正约束。"""

from datetime import datetime, timezone
import json
import re

import jsonschema
from pydantic import ValidationError


# 稳定原因码显式映射类别，不通过提示文字猜测错误种类。
_REASONS = {
    "malicious_close_requires_alert": ("STATE_CONFLICT", 'This case has no active alert. Use the owning case_id if the alert already exists. If the original events establish an attack, publish it in this case. For an unresolved interpretation, use "outcome":"inconclusive" with its evidence and gap.'),
    "current_detector_query_required": ("UNAVAILABLE", 'current detector query is required first; Call "query_detector" with "time" equal to "current" before other investigation actions.'),
    'event_not_observed': ('INVALID_REFERENCE', '"event_ids" contains an unobserved event; Use IDs returned by detector leads or audit evidence.'),
    'event_outside_visible_query_range': ('INVALID_ARGUMENT', 'requested event is outside "time_range" or the visible prefix; Choose its released event-time interval.'),
    'card_offset_exceeds_member_count': ('INVALID_ARGUMENT', 'saved anomaly page offset exceeds its member count; Use the returned "next_page_token".'),
    'anomaly_event_lies_outside_exclusive_visibility': ('INVALID_REFERENCE', 'anomaly event is outside exclusive visibility; Cite records from the released data prefix.'),
    'evidence_event_lies_outside_exclusive_visibility': ('INVALID_REFERENCE', 'evidence event is outside exclusive visibility; Cite records from the released data prefix.'),
    'case_requires_source': ('INVALID_ARGUMENT', 'opening a case requires "sources"; Cite observed evidence or anomaly records.'),
    'empty_event_bounds_must_both_be_null': ('INVALID_ARGUMENT', 'empty event bounds must both be "null"; Omit both event timestamps when there are no events.'),
    'episode_bounds_must_align_to_utc_quarter_hour_windows': ('INVALID_ARGUMENT', 'episode bounds are not aligned; Use UTC quarter-hour boundaries.'),
    'invalid_card_page': ('INVALID_ARGUMENT', 'record page is invalid; Continue with the original tool using only "page_token" set to its returned "next_page_token".'),
    'invalid_case_seeds': ('INVALID_REFERENCE', 'case seeds are invalid; Use observed nodes supported by the supplied sources.'),
    'invalid_episode_bounds': ('INVALID_ARGUMENT', 'episode bounds are invalid; Use a nonempty aligned interval within the dataset episode.'),
    'raw_edge_evidence_requires_actual_event_bounds': ('INVALID_ARGUMENT', 'raw edge evidence requires event bounds; Supply the original event-time minimum and maximum.'),
    'node_not_observed': ('INVALID_REFERENCE', '"node_uuid" has not been observed; Use an entity already returned in this investigation.'),
    'stale_context': ('STATE_CONFLICT', 'decision uses stale context; Submit a new decision using the latest state view.'),
    'task_must_freeze_complete_positive_tool_limits': ('INVALID_ARGUMENT', 'task tool limits are incomplete or nonpositive; Prepare the task with complete positive limits.'),
    'decision_id_reused_with_different_memory_operations': ('STATE_CONFLICT', '"decision_id" was reused with different memory operations; Use a new decision ID.'),
    'duplicate_decision_id': ('STATE_CONFLICT', '"decision_id" was already used; Submit a new decision ID.'),
    'trigger_entity_must_already_be_observed': ('INVALID_REFERENCE', 'trigger entity is unobserved; Select "node_uuid" from observed entities.'),
    'new_trigger_deadline_must_be_in_the_future': ('INVALID_ARGUMENT', '"review_at" is not in the future; Choose a time after the released data boundary.'),
    'trigger_quota_exceeded_existing_subscriptions_are_retained': ('UNAVAILABLE', 'trigger quota is full; Cancel obsolete conditions before adding a new subscription.'),
    'unknown_tool': ('UNAVAILABLE', '"tool_name" is unknown; Choose a name from the supplied tool registry.'),
    'unknown_case': ('INVALID_REFERENCE', '"case_id" does not exist; Use a case in the state view or open one first.'),
    'unknown_task': ('INVALID_REFERENCE', '"task_id" does not exist; Choose an existing task from memory.'),
    'invalid_visible_time_range': ('INVALID_ARGUMENT', '"time_range" is invalid; Require "start" < "end" within the released data prefix.'),
    'unobserved_evidence_or_anomaly': ('INVALID_REFERENCE', 'source record has not been observed; Retrieve its contents before citing it.'),
    'invalid_page_token': ('INVALID_ARGUMENT', 'Invalid page cursor. Copy a returned next_read action when one exists. Never construct a cursor or increment its offset.'),
    'invalid_memory_page_token': ('INVALID_ARGUMENT', 'memory "page_token" is invalid; Copy "next_page_token" from the previous memory result.'),
    'memory_reader_unavailable': ('UNAVAILABLE', 'memory reader is unavailable; Use existing record IDs and returned page tokens.'),
    'reference_must_exist_before_submission': ('INVALID_REFERENCE', 'referenced item does not exist before submission; Create it in an earlier decision before referencing it.'),
    'hypothesis_must_exist_before_submission': ('INVALID_REFERENCE', '"hypothesis_ids" references a new or unknown hypothesis; Create it before submission.'),
    'target_case_mismatch': ('INVALID_REFERENCE', 'target item belongs to another case; Use its owning "case_id".'),
    'notes_must_belong_to_one_case': ('INVALID_REFERENCE', '"notes" span different cases; Submit notes belonging to one case.'),
    'duplicate_note_in_request': ('INVALID_ARGUMENT', '"notes" repeats a note; Include each "note_id" only once.'),
    'note_not_in_case': ('INVALID_REFERENCE', '"note_id" does not belong to this case; Select a note owned by "case_id".'),
    'new_note_requires_kind_and_sources': ('INVALID_ARGUMENT', 'new note is missing "kind" or "sources"; Supply "kind" and "sources" in each new note.'),
    'task_not_in_case': ('INVALID_REFERENCE', '"task_id" does not belong to this case; Select a task owned by "case_id".'),
    'task_requires_question': ('INVALID_ARGUMENT', 'task has no "question"; Supply the investigation question.'),
    'hypothesis_not_in_case': ('INVALID_REFERENCE', '"hypothesis_ids" must identify hypothesis notes in this case; Use existing notes with "kind" equal to "hypothesis".'),
    'self_link': ('INVALID_ARGUMENT', '"related_case_id" is the current case; Select a different case.'),
    'invalid_alert_nodes': ('INVALID_REFERENCE', 'alert "nodes" contains duplicate or unobserved entities; Use unique observed "node_uuid" values.'),
    'node_not_supported': ('INVALID_REFERENCE', 'alert node lacks supporting evidence; Cite presented original evidence containing that "node_uuid".'),
    'duplicate_source': ('INVALID_ARGUMENT', '"sources" repeats a record; Include each "record_id" only once.'),
    'source_not_found': ('INVALID_REFERENCE', 'source record does not exist; Use an evidence or anomaly "record_id" from this investigation.'),
    'source_not_loaded': ('INVALID_REFERENCE', 'source contents have not been presented; Read the record before citing it.'),
    'source_type_insufficient': ('INVALID_REFERENCE', 'sources lack original evidence; Call "query_entity_events" ("process_overview", "file_lineage", or "flow_peers") and "read_detail" on its member groups, or call "read_detail" on an "ANOM" record to produce an "EV" record, then cite that "EV" record_id.'),
    'wake_node_not_observed': ('INVALID_REFERENCE', '"wake.node_uuid" is unobserved; Copy an entity ID already observed in this run.'),
    'wake_must_be_future': ('INVALID_ARGUMENT', '"wake.after" is not in the future; Choose a UTC time after the visible event-time boundary rather than wall-clock time.'),
    'waiting_requires_wake_and_reason': ('INVALID_ARGUMENT', '"state" equal to "waiting" requires "reason" and "wake"; Supply "reason" and "wake" with a future "after" time or an observed "node_uuid".'),
    'cancel_requires_reason': ('INVALID_ARGUMENT', 'cancelling a task requires "reason"; Explain why it should no longer be pursued.'),
    'new_case_id_is_generated': ('INVALID_ARGUMENT', '"case_id" is generated for "operation" equal to "open"; Omit it and use the ID returned after success.'),
    'case_id_required': ('INVALID_ARGUMENT', '"case_id" is missing; Choose an existing case or open one first.'),
    'entities_parameters': ('INVALID_ARGUMENT', 'entity lookup contains incompatible parameters; Use only "operation" equal to "entities" and "node_uuid".'),
    'exact_event_lookup': ('INVALID_ARGUMENT', 'exact event lookup contains incompatible filters; Use "event_ids" alone.'),
    'record_time_unavailable': ('INVALID_ARGUMENT', 'record has no usable event-time bounds; Supply explicit "start" and "end".'),
    'empty_case_update': ('INVALID_ARGUMENT', 'case update changes no question; Supply the changed "question" rather than rewriting unchanged state.'),
    'invalid_utc_time': ('INVALID_ARGUMENT', 'UTC time is invalid; Use a calendar timestamp "YYYY-MM-DDTHH:MM:SS[.fraction]Z", or set "time":"current" if you intend the current window. Preserve other arguments.'),
}


class FeedbackText(str):
    """携带字段位置的单行反馈，字符串正文供历史与模型直接消费。"""

    def __new__(cls, code, detail, field=None):
        """统一类别前缀与换行，保留 JSON 示例中原参数的空白。"""
        value = super().__new__(cls, f"{code}: " + detail.replace("\r", " ").replace("\n", " "))
        value.code = code
        value.field = field
        return value

    def __getnewargs__(self):
        """让已有上下文副本保留反馈类别与字段位置。"""
        return self.code, self.partition(":")[2].strip(), self.field


def rejection(code, problem, instruction, field=None):
    """用同一行分别交付拒绝原因和可独立执行的重试指令。"""
    return FeedbackText(code, f"{problem}; {instruction}", field)


def argument_edits(path, arguments, schema, operation=None):
    """从已选分支生成完整的同级字段修改指令，不补造字段值。"""
    declared = schema.get("properties", {})
    missing = [key for key in schema.get("required", ()) if key not in arguments]
    extra = sorted(arguments.keys() - declared.keys())
    keep = [json.dumps(key) for key in declared if key in arguments and (key != "operation" or operation is None)]
    problems = []
    edits = []
    if missing:
        problems.append("missing " + ", ".join(map(json.dumps, missing)))
    if extra:
        problems.append("undeclared " + ", ".join(json.dumps(_field_path([key])) for key in extra))
    if keep:
        edits.append("keep " + " and ".join(keep))
    if operation is not None:
        verb = "keep" if "operation" in arguments else "add"
        edits.append(f"{verb} \"operation\": {json.dumps(operation)}")
    required = [json.dumps(k) for k in missing if k != "operation" or operation is None]
    if required:
        edits.append("supply " + ", ".join(required))
    if extra:
        edits.append("remove " + ", ".join(json.dumps(_field_path([key])) for key in extra))
    commands = ", ".join(edits[:-1]) + ", and " + edits[-1] if len(edits) > 2 else " and ".join(edits)
    instruction = f"In {json.dumps(path)}, {commands}."
    if "time_range" in extra and "time" in declared and "time" not in arguments:
        instruction = f'In {json.dumps(path)}, move the original start and end values from "time_range" to the public "time" object. Keep the node, operation, and other filters.'
    elif operation == "update" and "nodes" in extra and "upsert_nodes" in declared and "upsert_nodes" not in arguments:
        instruction = f'In {json.dumps(path)}, move all entries from "nodes" to "upsert_nodes". Keep the alert ID, summary, node UUIDs, reasons, and sources unchanged.'
    else:
        instruction += " Preserve all unrelated fields and their values."
    return rejection("INVALID_ARGUMENT", f"field {json.dumps(path)}: " + " and ".join(problems), instruction, path)


class PublicValidationError(ValueError):
    """保留可公开原因及结构化字段位置的请求错误。"""

    def __init__(self, message, *, field=None):
        """复用原错误的字段信息，嵌套位置由调用方显式提供。"""
        feedback = message.feedback if isinstance(message, PublicValidationError) else concise_feedback(message)
        detail = feedback.partition(":")[2].strip()
        location = field or feedback.field
        if field and feedback.field:
            location = field + "." + feedback.field.removeprefix("action.")
            detail = detail.replace(json.dumps(feedback.field), json.dumps(location))
        elif field:
            detail = f"field {json.dumps(field)}, {detail}"
        self.feedback = FeedbackText(feedback.code, detail, location)
        super().__init__(self.feedback)


def generation_error(response):
    """按真实结束原因区分长度耗尽、格式错误与服务异常。"""
    if not isinstance(response, dict):
        return None
    messages = {
        "empty_final": "FORMAT_ERROR: generation returned empty final content; Retry the same request and produce one complete JSON object.",
        "thinking_limit": "LENGTH_LIMIT: thinking exhausted the output allowance, shorten thinking and produce complete final JSON within the allowance.",
        "thinking_unclosed": 'FORMAT_ERROR: thinking has no closing "</think>" and no final JSON, close thinking and return one JSON object; the output limit was not reached.',
        "final_json_limit": "LENGTH_LIMIT: generation reached the output allowance before completing JSON, shorten the response and complete the object.",
        "output_limit": "LENGTH_LIMIT: generation reached the output allowance without final JSON, shorten the response and return one complete object.",
        "no_tool_call": "FORMAT_ERROR: No tool call was received and no action was executed; Submit your next action as one tool call.",
        "generation_repetition": "FORMAT_ERROR: generation stopped on a repeated token sequence. No tool ran; Submit one complete tool call.",
        "argument_repetition": "FORMAT_ERROR: a tool argument repeatedly generated the same UUID fragment. No tool ran; Copy the observed identifier exactly and keep the request short.",
        "tool_thinking_limit": "LENGTH_LIMIT: thinking exhausted the output allowance before a tool call. No tool ran. Submit one complete tool call using the supplied schema.",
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


def reused_fragment_feedback(page):
    """区分已展示的 JSON 正文与其内部可继续读取的证据页。"""
    text = "This JSON fragment is exhausted. Do not repeat this fragment reference."
    if page.get("record_id"):
        text += " The displayed evidence record is " + page["record_id"] + "."
    if page.get("next_read"):
        text += " If the question needs the next source page, call " + json.dumps(page["next_read"], separators=(",", ":")) + "."
    return FeedbackText("RESULT_REUSED", text + " Otherwise use the delivered evidence or choose a different source.")


def concise_feedback(message):
    """显式原因码决定类别，所有展示反馈统一为一行。"""
    if isinstance(message, FeedbackText):
        return message
    head, separator, detail = str(message).partition(":")
    categories = {"OK", "FORMAT_ERROR", "LENGTH_LIMIT", "INVALID_ARGUMENT", "INVALID_REFERENCE", "UNAVAILABLE", "STATE_CONFLICT", "RUNTIME_ERROR", "DISPOSITION_REVIEW", "DISPOSITION_REVIEW_UNAVAILABLE"}
    if head in categories and separator:
        if head in {"FORMAT_ERROR", "INVALID_ARGUMENT", "INVALID_REFERENCE", "STATE_CONFLICT", "UNAVAILABLE"} and ";" not in detail:
            return rejection(head, detail.strip().rstrip("."), "Retry with the indicated correction using the supplied tool schema.")
        return FeedbackText(head, detail.strip())
    if head in _REASONS:
        category, correction = _REASONS[head]
        return FeedbackText(category, correction)
    return rejection("INVALID_ARGUMENT", (detail.strip() if separator else str(message)).rstrip("."), "Use the stated constraint to correct the arguments before retrying.")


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
    path = ""
    for part in parts:
        if isinstance(part, int):
            path += f"[{part}]"
        else:
            path += ("." if path else "") + re.sub(r"[^a-zA-Z0-9_-]", "?", str(part))[:80]
    return path or "arguments"


def validate_references(refs, available, *, field, addressable=()):
    """沿用现有引用校验，区分可读取索引和未知身份。"""
    missing = set(refs) - set(available)
    if not missing:
        return
    retrievable = sorted(missing & set(addressable))
    unknown = len(missing - set(addressable))
    details = []
    if retrievable:
        details.append("index-only IDs " + ", ".join(json.dumps(value) for value in retrievable[:8]))
    if unknown:
        details.append(f"{unknown} ID(s) absent from the visible scope")
    raise PublicValidationError(
        FeedbackText(
            "INVALID_REFERENCE",
            f'field {json.dumps(field)} contains {", ".join(details)}; Read indexed IDs with "read_detail" and submit only presented IDs in {json.dumps(field)}.',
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
            if "page_token" in exc.instance and len(exc.instance) > 1 and any(
                b.get("required") == ["page_token"] and set(b.get("properties", {})) == {"page_token"} for b in branches
            ):
                return rejection("INVALID_ARGUMENT", f"field {json.dumps(path)} mixes a cursor with query fields", "Copy the actual next_read for continuation. For a new query, omit the cursor and preserve the original query scope.", path)
            names = [b.get("properties", {}).get("tool_name", {}).get("const") for b in branches]
            if names and all(isinstance(name, str) for name in names) and "tool_name" in exc.instance and exc.instance["tool_name"] not in names:
                choices = " or ".join(map(json.dumps, names))
                return rejection("INVALID_ARGUMENT", f"unknown tool in {json.dumps(path)}",
                                 f"In {json.dumps(path)}, set \"tool_name\" to {choices} and place its parameters in sibling \"arguments\".", path)
            if branches and all("tool_name" in b.get("required", []) for b in branches) and "tool_name" not in exc.instance:
                return FeedbackText("INVALID_ARGUMENT", f"field {json.dumps(path)} lacks a tool name; Set {json.dumps(path)} to an object with sibling keys \"tool_name\" and \"arguments\", removing any extra wrapper.", path)
            matches = []
            if "node_uuids" in exc.instance and any("node_uuids" in b.get("not", {}).get("required", ()) for b in branches):
                matches = [i for i, branch in enumerate(branches) if "node_uuids" in branch.get("required", ())]
            if tag and reference is None and tag in exc.instance and discriminator.get("mapping"):
                allowed = ", ".join(map(json.dumps, discriminator["mapping"]))
                return rejection("INVALID_ARGUMENT", f"unknown discriminator in {json.dumps(path)}",
                                 f"In {json.dumps(path)}, set {json.dumps(tag)} to one of {allowed} and use that tool's arguments.", path)
            for index, branch in enumerate(branches):
                if reference is not None and branch.get("$ref") == reference:
                    matches = [index]
                    break
                for key in ("tool_name", "operation", "kind"):
                    rule = branch.get("properties", {}).get(key, {})
                    values = rule.get("enum", [])
                    if key in exc.instance and (("const" in rule and exc.instance[key] == rule["const"]) or exc.instance[key] in values):
                        matches.append(index)
                        break
            if not matches and path.endswith(".ref") and branches and all("kind" in branch.get("properties", {}) for branch in branches):
                kind = exc.instance.get("kind")
                if kind in {"anomaly", "evidence"}:
                    return rejection("INVALID_ARGUMENT", f'{path}.kind is {json.dumps(kind)}',
                                     'Set ref.kind to "record" and keep ref.id unchanged for the same displayed EV or ANOM.', path + ".kind")
                kinds = [value for branch in branches for value in (branch["properties"]["kind"].get("enum") or [branch["properties"]["kind"].get("const")])]
                return rejection("INVALID_ARGUMENT", f'{path}.kind is missing or invalid',
                                 f'Use the kind for this exact reference from {json.dumps(kinds)}. Preserve the reference ID.', path + ".kind")
            if len(matches) > 1:
                # 同一操作的多种参数形式，只在已匹配操作中复用现有错误数量选分支。
                matched_errors = {index: [] for index in matches}
                for error in exc.context:
                    if error.schema_path and error.schema_path[0] in matched_errors:
                        matched_errors[error.schema_path[0]].append(error)
                matches = [min(matched_errors, key=lambda index: len(matched_errors[index]))]
            if len(matches) != 1:
                forms = [b.get("properties", {}).get("operation", {}) for b in branches]
                if forms and all("const" in form for form in forms):
                    if "operation" not in exc.instance and "notes" in exc.instance:
                        op = "revise_note" if any(isinstance(n, dict) and "note_id" in n for n in (exc.instance["notes"] if isinstance(exc.instance["notes"], list) else [])) else "note"
                        branch = next((b for form, b in zip(forms, branches) if form["const"] == op), None)
                        if branch is not None:
                            return argument_edits(path, exc.instance, branch, op)
                    choices = ", ".join(
                        json.dumps(form["const"]) + " (" + ", ".join(json.dumps(k) for k in b["required"] if k != "operation") + ")" for form, b in zip(forms, branches)
                    )
                    declared = {key for b in branches for key in b.get("properties", {})}
                    extra = ", ".join(json.dumps(_field_path([k])) for k in sorted(exc.instance.keys() - declared))
                    correction = f"remove undeclared {extra} and " if extra else ""
                    return FeedbackText("INVALID_ARGUMENT", f"field {json.dumps(path)} does not select a declared operation; In {json.dumps(path)}, {correction}submit one \"operation\" directly with its required fields: {choices}.", path)
                declared = {key for b in branches for key in b.get("properties", {})}
                if declared and all("properties" in b for b in branches):
                    req_sets = [set(b.get("required", ())) for b in branches if b.get("required")]
                    shared = set.intersection(*req_sets) if len(req_sets) > 1 else set()
                    distinguishing = {key for keys in req_sets for key in keys - shared}
                    if (not declared.intersection(exc.instance)) or (distinguishing and not distinguishing.intersection(exc.instance)):
                        extra = ", ".join(json.dumps(_field_path([key])) for key in exc.instance if key not in declared)
                        forms = [" + ".join(map(json.dumps, b["required"])) for b in branches if b.get("required")]
                        if forms:
                            drop = f"remove {extra} and " if extra else ""
                            choices = " or ".join(dict.fromkeys(forms))
                            return rejection("INVALID_ARGUMENT", f"no valid form selected in {json.dumps(path)}",
                                             f"In {json.dumps(path)}, {drop}supply the fields for one valid form: {choices}.", path)
                break
            errors = [e for e in exc.context if e.schema_path and e.schema_path[0] == matches[0]]
            direct = [e for e in errors if not e.path and e.validator in {"required", "additionalProperties"}]
            if direct:
                schema = branches[matches[0]]
                if schema.get("properties"):
                    # 条件子句只补充必填项，合法字段仍以整个操作分支为准。
                    conditional = [key for error in direct if error.validator == "required" for key in error.validator_value]
                    schema = {**schema, "required": list(dict.fromkeys([*schema.get("required", ()), *conditional]))}
                else:
                    schema = direct[0].schema
                return argument_edits(path, exc.instance, schema, schema.get("properties", {}).get("operation", {}).get("const"))
            error = next(iter(errors), None)
            if error is None:
                break
            exc = error
        path = _field_path([*prefix, *exc.absolute_path])
        if exc.validator in {"anyOf", "oneOf"} and exc.context:
            branch_errors = {}
            for error in exc.context:
                branch_errors.setdefault(error.schema_path[0], []).append(error)
            best = min(branch_errors.values(), key=len)
            return public_validation_error(best[0], prefix=prefix)
        value = exc.validator_value
        if exc.validator == "minItems" and list(exc.absolute_path)[-1:] == ["sources"]:
            hint = "Supply a displayed source for this item. Preserve other fields. If needed, retrieve a source before retrying."
            if "notes" in exc.absolute_path:
                hint += ' No notes from this call were saved. Keep "operation":"note" when creating notes; "revise_note" requires an existing note_id.'
            return rejection("INVALID_ARGUMENT", f"field {json.dumps(path)} has no sources",
                             hint, path)
        if exc.validator == "minItems" and list(exc.absolute_path)[-1:] == ["nodes"] and exc.instance == []:
            retry = f"Supply at least one evidence-supported node in {json.dumps(path)} to publish"
            if "updates" in exc.absolute_path:
                retry += ', or omit this publish update and retain any other intended updates when calling "advance_time".'
            else:
                retry += ', or call "advance_time" with {} if no updates are intended.'
            return rejection("INVALID_ARGUMENT", f"field {json.dumps(path)} contains no alert nodes", retry, path)
        if exc.validator == "required" and isinstance(exc.instance, dict):
            if exc.schema.get("additionalProperties") is False and exc.instance.keys() - exc.schema.get("properties", {}).keys():
                return argument_edits(path, exc.instance, exc.schema, exc.schema.get("properties", {}).get("operation", {}).get("const"))
            missing = ", ".join(json.dumps(key) for key in value if key not in exc.instance)
            detail = f"field {json.dumps(path)} is missing {missing}; Supply {missing} in {json.dumps(path)}"
        elif exc.validator == "additionalProperties" and isinstance(exc.instance, dict):
            extra = sorted(set(exc.instance) - set(exc.schema.get("properties", {})))
            allowed = ", ".join(json.dumps(key) for key in exc.schema.get("properties", {})) or "no additional fields"
            detail = f"field {json.dumps(path)} contains undeclared fields {', '.join(json.dumps(_field_path([key])) for key in extra)}; Remove {', '.join(json.dumps(_field_path([key])) for key in extra)} from {json.dumps(path)} and use only {allowed}"
        elif exc.validator in {"enum", "const", "type"}:
            if exc.validator == "enum" and path.endswith(".attack_stage") and isinstance(exc.instance, str):
                stage = exc.instance
                corrections = {stage[:i] + stage[i + 1:] for i in range(1, len(stage)) if stage[i] == stage[i - 1]}
                matches = [item for item in value if isinstance(item, str) and item in corrections]
                if len(matches) == 1:
                    return rejection("INVALID_ARGUMENT", f"field {json.dumps(path)} contains {json.dumps(stage)}",
                                     f"Correct its spelling to {json.dumps(matches[0])}. Keep the nodes, reasons and sources unchanged.", path)
            expected = ", ".join(json.dumps(item) for item in value) if isinstance(value, list) else json.dumps(value)
            detail = f"field {json.dumps(path)} has an invalid {exc.validator}; Set {json.dumps(path)} to the declared {exc.validator} {expected}"
        else:
            fixes = {
                "minimum": f"use a value >= {value}", "maximum": f"use a value <= {value}",
                "exclusiveMinimum": f"use a value > {value}", "exclusiveMaximum": f"use a value < {value}",
                "minItems": f"supply at least {value} items", "maxItems": f"supply at most {value} items",
                "minLength": f"supply at least {value} characters", "maxLength": f"supply at most {value} characters",
                "uniqueItems": "remove duplicate items", "pattern": f"match pattern {json.dumps(value)}",
            }
            detail = f"field {json.dumps(path)} violates {json.dumps(exc.validator)}; For {json.dumps(path)}, " + fixes.get(exc.validator, "match the declared constraint " + json.dumps(value))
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
                # Pydantic 把枚举和判别器名称格式化为 Python 字符串字面量。
                def quoted(key, default):
                    """只转换校验器生成的受限标识符，不改写提交正文。"""
                    return re.sub(r"'([A-Za-z_][A-Za-z0-9_-]*)'", lambda m: json.dumps(m[1]), str(context.get(key, default)))

                correction = {
                    "extra_forbidden": "remove this undeclared field", "missing": "supply this required field",
                    "literal_error": "use " + quoted("expected", "the declared value"),
                    "int_parsing": "supply an integer", "int_type": "supply an integer",
                    "string_type": "supply a string", "list_type": "supply a JSON array", "dict_type": "supply a JSON object",
                    "union_tag_invalid": "use discriminator " + quoted("discriminator", "the discriminator") + " with one of " + quoted("expected_tags", "the declared tags"),
                    "union_tag_not_found": "supply discriminator " + quoted("discriminator", "the discriminator") + " and that branch's fields",
                }.get(error["type"], error["msg"])
            messages.append((path, correction))
        return rejection(category, "invalid fields " + ", ".join(dict.fromkeys(fields)), ". ".join(f"For {json.dumps(path)}, {fix.rstrip('.')}" for path, fix in dict.fromkeys(messages)) + ".", fields[0] if len(fields) == 1 else None)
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
