"""单动作校验：仅补机械参数；证据、时间与事务分别校验。"""

from types import SimpleNamespace
from copy import deepcopy
from datetime import datetime, timezone
import re
import json

import jsonschema

from detectors.inference import BASELINE_FEATURES
from env.schemas import InternalDecisionEnvelope
from env.tools.feedback import PublicValidationError, public_validation_error
from env.tools.registry import MEMORY_TOOLS, restore_page_arguments


def utc_ns(value):
    """UTC字符串精确解析为纳秒；允许省略Z，不经浮点时间戳。"""
    match = re.fullmatch(
        r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?Z?", value
    )
    if not match:
        raise PublicValidationError(
            "invalid_utc_time: use YYYY-MM-DDTHH:MM:SS[.fraction][Z], UTC"
        )
    try:
        dt = datetime.strptime(match[1], "%Y-%m-%dT%H:%M:%S").replace(
            tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise PublicValidationError("invalid_utc_time") from exc
    delta = dt - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 10**9 + int(
        (match[2] or "0").ljust(9, "0")
    )


class ActionValidator:
    def resolve(self, response, context, env, memory=None):
        if isinstance(response, dict) and "invalid_raw_response" in response:
            raw = response["invalid_raw_response"]
            example = None
            if isinstance(raw, str):
                try:
                    candidate, end = json.JSONDecoder().raw_decode(
                        raw[raw.index("{") :]
                    )
                    jsonschema.validate(candidate, context["decision_schema"])
                    example = candidate
                except (ValueError, jsonschema.ValidationError):
                    pass
            detail = (
                (
                    " Corrected format (not executed): "
                    + json.dumps(example, ensure_ascii=False)
                )
                if example
                else (
                    ' Required shape: {"decision_summary":"purpose","next_action":{"tool_name":"available name","arguments":{}}}. Fill arguments from that tool schema.'
                )
            )
            raise PublicValidationError(
                "format_error: return exactly one JSON object; no leading prose, fences or tool tags."
                + detail
            )
        try:
            jsonschema.validate(response, context["decision_schema"])
        except jsonschema.ValidationError as exc:
            raise PublicValidationError(
                public_validation_error(exc, prefix=())
                + ' Required shape: {"decision_summary":"purpose","next_action":{"tool_name":"one available tool","arguments":{...}}}. '
                "Output one JSON object, no prose, fences or tool tags. Use the named tool schema; do not output memory_ops."
            ) from exc
        if memory is None and "resolution_state" in context:
            memory = SimpleNamespace(**context["resolution_state"])
        proposed = deepcopy(response)
        action = proposed["next_action"]
        name, args = action["tool_name"], action["arguments"]
        if name == "advance_time":
            operations = []
            for index, update in enumerate(args.get("updates", [])):
                try:
                    child = self.resolve(
                        {
                            "decision_summary": proposed["decision_summary"],
                            "next_action": update,
                        },
                        {
                            **context,
                            "decision_schema": context["memory_decision_schema"],
                        },
                        env,
                        memory,
                    )
                    for op in child.memory_ops:
                        data = op.arguments.data
                        for field, store in (
                            ("task_id", memory.tasks),
                            ("alert_id", memory.alerts),
                            ("completion_note_id", memory.notes),
                        ):
                            if field in data and data[field] not in store:
                                raise PublicValidationError(
                                    "reference_must_exist_before_submission: " + field
                                )
                        for note in data.get("notes", []):
                            for field, store in (
                                ("note_id", memory.notes),
                                ("task_id", memory.tasks),
                            ):
                                if field in note and note[field] not in store:
                                    raise PublicValidationError(
                                        "reference_must_exist_before_submission: "
                                        + field
                                    )
                        if any(
                            k not in memory.notes
                            for k in data.get("hypothesis_ids", [])
                        ):
                            raise PublicValidationError(
                                "hypothesis_must_exist_before_submission"
                            )
                    operations.extend(child.memory_ops)
                except (PublicValidationError, ValueError) as exc:
                    raise PublicValidationError(f"updates[{index}]: {exc}") from exc
            return InternalDecisionEnvelope.model_validate(
                {
                    **proposed,
                    "decision_id": f"DECISION-{env.decisions:06}",
                    "focus_case_id": context.get("focus_case_id"),
                    "memory_ops": operations,
                }
            )
        continuation = set(args) == {"page_token"}
        if continuation:
            args = restore_page_arguments(args)
            action["arguments"] = args
        focus = context.get("focus_case_id")
        if memory is not None:
            for field, store in (
                ("note_id", memory.notes),
                ("task_id", memory.tasks),
                ("alert_id", memory.alerts),
            ):
                if args.get(field) in store:
                    owner = store[args[field]]["case_id"]
                    if args.get("case_id", owner) != owner:
                        raise PublicValidationError("target_case_mismatch")
                    focus = owner
        if memory is not None:
            owners = {
                memory.notes[n["note_id"]]["case_id"]
                for n in args.get("notes", [])
                if n.get("note_id") in memory.notes
            }
            conclusion = args.get("conclusion_note_id")
            if conclusion in memory.notes:
                owners.add(memory.notes[conclusion]["case_id"])
            if len(owners) > 1 or (
                owners and args.get("case_id", next(iter(owners))) not in owners
            ):
                raise PublicValidationError("notes_must_belong_to_one_case")
            if owners:
                focus = next(iter(owners))
        focus = args.get("case_id", focus)
        if name == "manage_case" and args["operation"] == "open":
            if "case_id" in args:
                raise PublicValidationError("new_case_id_is_generated")
            focus = f"CASE-{env.decisions:06}"
        if name in MEMORY_TOOLS or (
            name == "read_memory" and args["operation"] == "case"
        ):
            if not focus:
                raise PublicValidationError(
                    "case_id_required: choose an existing case or open one"
                )
            args["case_id"] = focus
        operations = []
        if name in MEMORY_TOOLS:
            operations = [
                {
                    "op": name,
                    "arguments": {
                        "case_id": focus,
                        "operation": args["operation"],
                        "data": args,
                    },
                }
            ]
        if operations:

            def sources(value):
                if isinstance(value, dict):
                    for source in value.get("sources", []):
                        yield source["record_id"]
                    for key, child in value.items():
                        if key != "sources":
                            yield from sources(child)
                elif isinstance(value, list):
                    for child in value:
                        yield from sources(child)

            refs = set(sources(args))
            operations[0]["evidence_refs"] = (
                sorted(refs & memory.evidence.keys()) if memory else []
            )
            operations[0]["anomaly_refs"] = (
                sorted(refs & memory.anomalies.keys()) if memory else []
            )
        if name == "query_entity_events" and args["operation"] == "entities":
            if any(
                k in args for k in ("time", "direction", "relation_types", "page_token")
            ):
                raise PublicValidationError(
                    "entities_parameters: use only operation=entities and node_uuid"
                )
        elif (name == "read_memory" and "time" in args) or name in {
            "query_detector",
            "read_audit_events",
            "query_entity_events",
            "compare_normal_profile",
            "search_observed_entities",
        }:
            window = context["body"]["L1"]["observation"]["window"]
            spec = args.get("time", "current")
            start, end = window["window_start"], window["window_end"]
            if name == "read_audit_events" and args.get("event_ids"):
                if "time" in args or "node_types" in args:
                    raise PublicValidationError(
                        "exact_event_lookup: use event_ids only"
                    )
                start, end = env.task.start_ns, env.visible_until
            elif spec == "history":
                start, end = env.task.start_ns, env.visible_until
            elif spec == "case":
                if memory is None or focus not in memory.cases:
                    raise PublicValidationError("case_time_requires_case")
                start, end = memory.cases[focus]["event_time_start"], env.visible_until
            elif isinstance(spec, dict):
                if "record_id" in spec:
                    card = (
                        None
                        if memory is None
                        else memory.evidence.get(
                            spec["record_id"], memory.anomalies.get(spec["record_id"])
                        )
                    )
                    if not card or card.get("event_time_min") is None:
                        raise PublicValidationError(
                            "record_time_unavailable: provide explicit start/end"
                        )
                    start, end = card["event_time_min"], card["event_time_max"] + 1
                else:
                    start, end = utc_ns(spec["start"]), utc_ns(spec["end"])
            args["time_range"] = {"start": start, "end": end}
            if name in env.task.tool_limits:
                args.update(env.task.tool_limits[name])
            if name == "compare_normal_profile":
                args.setdefault("feature_set", list(BASELINE_FEATURES))
        return InternalDecisionEnvelope.model_validate(
            {
                **proposed,
                "decision_id": f"DECISION-{env.decisions:06}",
                "focus_case_id": focus,
                "memory_ops": operations,
            }
        )

    def validate(self, response, context, memory, env):
        if context["memory_version"] != memory.version:
            raise PublicValidationError("stale_context")
        decision = self.resolve(response, context, env, memory)
        if any(q.get("decision_id") == decision.decision_id for q in memory.queries):
            raise PublicValidationError("duplicate_decision_id")
        env.validate(decision.next_action)
        if decision.memory_ops:
            memory.preview(
                decision.memory_ops,
                env,
                set(context["included_record_ids"]),
                decision.decision_id,
            )
        return decision
