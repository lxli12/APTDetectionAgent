"""单动作校验：仅补机械参数；证据、时间与事务分别校验。"""

import json
from collections import ChainMap
from copy import deepcopy
from types import SimpleNamespace

import jsonschema

from apt_detection_agent.agent.interface import InternalDecisionEnvelope
from apt_detection_agent.environment.tools.feedback import FeedbackText, PublicValidationError, generation_error, public_validation_error, utc_ns
from apt_detection_agent.environment.tools.registry import MEMORY_TOOLS, restore_page_arguments
from apt_detection_agent.environment.tools.interface import resolve_detail


class ActionValidator:
    """校验模型动作并解析当前窗口、案件及证据引用。"""

    def normalize_continuation(self, action, env, memory):
        """仅为属于该工具的已知分页令牌移除冗余查询参数。"""
        args = action.get("arguments")
        name = action.get("tool_name")
        if (
            name in ("query_detector", "query_entity_events", "read_audit_events", "search_observed_entities")
            and isinstance(args, dict) and len(args) > 1 and isinstance(args.get("page_token"), str)
        ):
            pages = ChainMap(env.page_queries, getattr(memory, "query_pages", {}))
            descriptor = pages.get(args["page_token"].rsplit(":", 1)[0])
            if descriptor and descriptor.get("tool_name") == name:
                return {**action, "arguments": {"page_token": args["page_token"]}}
        return action

    def resolve(self, response, context, env, memory=None):
        """保留原始提议，在内部副本上补齐机械参数。"""
        failure = generation_error(response)
        if failure:
            raise PublicValidationError(failure)
        if isinstance(response, dict) and "invalid_raw_response" in response:
            raise PublicValidationError("FORMAT_ERROR: " + response.get("parse_error", "response contains no usable tool call") + "; Issue exactly one call using the supplied tool schema.")
        name = (
            (response.get("action") or {}).get("tool_name")
            if isinstance(response, dict) and isinstance(response.get("action"), dict)
            else None
        )
        if isinstance(name, str) and name not in context.get("available_tool_names", env.registry.specs):
            raise PublicValidationError(
                "UNAVAILABLE: tool cannot run now; Choose \"tool_name\" from " + ", ".join(json.dumps(name) for name in context.get("available_tool_names", env.registry.specs))
            )
        if memory is None and "resolution_state" in context:
            memory = SimpleNamespace(**context["resolution_state"])
        # 公共提议保持原样用于审计，下面只在副本上做机械归一与内部字段补全。
        proposed = deepcopy(response) if isinstance(response, dict) else response
        if isinstance(proposed, dict) and isinstance(proposed.get("action"), dict):
            raw_action = self.normalize_continuation(proposed["action"], env, memory)
            proposed["action"] = raw_action
            raw_args = raw_action.get("arguments")
        try:
            jsonschema.validate(proposed, context["decision_schema"])
        except jsonschema.ValidationError as exc:
            feedback = public_validation_error(exc, prefix=())
            field = feedback.field or ""
            if name == "advance_time" and isinstance(raw_args, dict) and "updates" in raw_args and (
                field == "action.arguments.updates" or field.startswith(("action.arguments.updates.", "action.arguments.updates["))
            ):
                problem = feedback.partition(": ")[2].partition("; ")[0].rstrip(".")
                if isinstance(updates := raw_args["updates"], str):
                    try:
                        json.loads(updates)
                    except json.JSONDecodeError as syntax:
                        problem = f'"{field}" could not be decoded as a JSON array ({syntax.msg} at character {syntax.pos + 1})'
                detail = (
                    f"{problem}. The batch was not executed. Submit each still-needed update as its own top-level tool call, "
                    'using "update_investigation", "manage_alert", or "manage_case" as appropriate. Submit one call at a time '
                    'and check its result. When investigation is complete and all required updates have succeeded, '
                    'call "advance_time" with exactly {}. Omit the "updates" field entirely on that final call.'
                )
                feedback = FeedbackText(feedback.code, detail, field)
            raise PublicValidationError(feedback) from exc
        action = proposed["action"]
        name, args = action["tool_name"], action["arguments"]
        if name == "read_detail":
            args = resolve_detail(args)
            action["arguments"] = args
        if name == "advance_time":
            operations = []
            for index, update in enumerate(args.get("updates", [])):
                try:
                    child = self.resolve(
                        {"action": update},
                        {
                            **context,
                            "decision_schema": context["memory_decision_schema"],
                            "available_tool_names": MEMORY_TOOLS,
                        },
                        env,
                        memory,
                    )
                    for op in child.memory_ops:
                        data = op.arguments.data
                        for field, store in (("task_id", memory.tasks), ("alert_id", memory.alerts)):
                            if field in data and data[field] not in store:
                                raise PublicValidationError("reference_must_exist_before_submission", field="action.arguments." + field)
                        for note in data.get("notes", []):
                            for field, store in (("note_id", memory.notes),):
                                if field in note and note[field] not in store:
                                    raise PublicValidationError("reference_must_exist_before_submission", field="action.arguments." + field)
                        if any(k not in memory.notes for k in data.get("hypothesis_ids", [])):
                            raise PublicValidationError("hypothesis_must_exist_before_submission")
                    operations.extend(child.memory_ops)
                except (PublicValidationError, ValueError) as exc:
                    wrapped = PublicValidationError(exc, field=f"action.arguments.updates[{index}]")
                    detail = wrapped.feedback.partition(":")[2].strip().rstrip(".")
                    hint = ', or call "advance_time" with {} when no case update is needed.'
                    raise PublicValidationError(FeedbackText(wrapped.feedback.code, detail + hint, wrapped.feedback.field)) from exc
            return InternalDecisionEnvelope.model_validate(
                {
                    **proposed,
                    "decision_id": f"DECISION-{env.decisions:06}",
                    "focus_case_id": context.get("focus_case_id"),
                    "memory_ops": operations,
                }
            )
        # 续页恢复原查询参数，不能把上一页的时间范围重解释为当前窗口。
        continuation = set(args) == {"page_token"}
        if continuation:
            pages = ChainMap(env.page_queries, getattr(memory, "query_pages", {}))
            args = restore_page_arguments(args, pages, name)
            action["arguments"] = args
        if name == "read_detail" and "result_ref" in args and args["result_ref"] not in env.overview_groups:
            if not getattr(env, "tool_route", None) or "information_need" in args:
                raise PublicValidationError("INVALID_REFERENCE: the group reference is not available; Copy a returned \"read_detail\" action with \"ref.kind\":\"group\" from an entity directory or original candidate page.")
        focus = context.get("focus_case_id")
        if memory is not None:
            for field, store in (("note_id", memory.notes), ("task_id", memory.tasks), ("alert_id", memory.alerts)):
                if args.get(field) in store:
                    owner = store[args[field]]["case_id"]
                    if args.get("case_id", owner) != owner:
                        raise PublicValidationError("target_case_mismatch")
                    focus = owner
        if memory is not None:
            owners = {memory.notes[n["note_id"]]["case_id"] for n in args.get("notes", []) if n.get("note_id") in memory.notes}
            if len(owners) > 1 or (owners and args.get("case_id", next(iter(owners))) not in owners):
                raise PublicValidationError("notes_must_belong_to_one_case")
            if owners:
                focus = next(iter(owners))
        focus = args.get("case_id", focus)
        if name == "manage_case" and args["operation"] == "open":
            if "case_id" in args:
                raise PublicValidationError(
                    "new_case_id_is_generated: omit case_id for {\"operation\": \"open\"} and use the generated case_id returned after success"
                )
            focus = f"CASE-{env.decisions:06}"
        if name in MEMORY_TOOLS or (name == "read_memory" and args["operation"] in {"case", "materials"}):
            if not focus:
                raise PublicValidationError("case_id_required: choose an existing case or open one")
            args["case_id"] = focus
        if name == "read_memory" and args["operation"] == "task" and "task_id" not in args:
            task_id = (context.get("body", {}).get("investigation", {}).get("current_task") or {}).get("task_id")
            if not task_id:
                raise PublicValidationError("INVALID_ARGUMENT: no focused ready task; use \"read_memory\" with {\"operation\":\"tasks\"} to select a task_id.")
            args["task_id"] = task_id
        operations = []
        if name in MEMORY_TOOLS:
            operations = [{"op": name, "arguments": {"case_id": focus, "operation": args["operation"], "data": args}}]
        if operations:

            def sources(value):
                """递归收集记忆操作引用的来源记录。"""
                if isinstance(value, dict):
                    for source in value.get("sources", []):
                        if "record_id" in source:
                            yield source["record_id"]
                    for key, child in value.items():
                        if key != "sources":
                            yield from sources(child)
                elif isinstance(value, list):
                    for child in value:
                        yield from sources(child)

            refs = set(sources(args))
            operations[0]["evidence_refs"] = sorted(refs & memory.evidence.keys()) if memory else []
            operations[0]["anomaly_refs"] = sorted(refs & memory.anomalies.keys()) if memory else []
        if (name in {"read_detail", "read_memory"} and ("time" in args or "event_ids" in args)) or name in {
            "query_detector", "read_audit_events", "query_entity_events", "search_observed_entities",
        }:
            window = context["window"]
            spec = args.get("time", "current")
            start, end = window["window_start"], window["window_end"]
            if name == "read_detail" and args.get("event_ids"):
                if args.keys() & {"time", "node_types", "relation_types", "dst_addr", "exclude_dst_ports"}:
                    raise PublicValidationError("exact_event_lookup: use event_ids only")
                start, end = env.replay.history_start, env.visible_until
            elif isinstance(spec, dict):
                if "record_id" in spec:
                    card = None if memory is None else memory.evidence.get(spec["record_id"], memory.anomalies.get(spec["record_id"]))
                    if not card or card.get("event_time_min") is None:
                        raise PublicValidationError("record_time_unavailable: provide explicit start/end")
                    start, end = card["event_time_min"], card["event_time_max"] + 1
                else:
                    try:
                        start = utc_ns(spec["start"])
                    except PublicValidationError as exc:
                        if spec["start"] == str(start) and spec["end"] == str(end):
                            raise PublicValidationError(FeedbackText("INVALID_ARGUMENT", 'These two bounds exactly match the current window. Replace only the invalid "time" object with "time":"current" to retain the same scope.', "action.arguments.time")) from exc
                        raise PublicValidationError(exc, field="action.arguments.time.start") from exc
                    try:
                        end = utc_ns(spec["end"])
                    except PublicValidationError as exc:
                        raise PublicValidationError(exc, field="action.arguments.time.end") from exc
            if not continuation:
                args["time_range"] = {"start": start, "end": end}
            if name == "read_detail" and "event_ids" in args:
                args.update(env.task.tool_limits["read_audit_events"])
            if name in env.task.tool_limits and not continuation:
                args.update(env.task.tool_limits[name])
        if context.get("current_detector_query_required"):
            window = context["window"]
            if (
                name != "query_detector"
                or continuation
                or args.get("time_range") != {"start": window["window_start"], "end": window["window_end"]}
            ):
                raise PublicValidationError(
                    "current_detector_query_required: first query a detector for time=current; then compare other detectors or investigate any released interval"
                )
        return InternalDecisionEnvelope.model_validate(
            {**proposed, "decision_id": f"DECISION-{env.decisions:06}", "focus_case_id": focus, "memory_ops": operations}
        )

    def validate(self, response, context, memory, env):
        """校验上下文版本、工具合同并预演记忆事务。"""
        if context["memory_version"] != memory.version:
            raise PublicValidationError("stale_context")
        decision = self.resolve(response, context, env, memory)
        if any(q.get("decision_id") == decision.decision_id for q in memory.queries):
            raise PublicValidationError("duplicate_decision_id")
        decision._prepared_action = env.validate(decision.action, deepcopy(response["action"]))
        # 工具合同通过后，再在隔离记忆副本预演；任何失败均发生在真实副作用之前。
        if decision.memory_ops:
            decision._prepared_memory = memory.preview(decision.memory_ops, env, set(context["included_record_ids"]), decision.decision_id)
        return decision
