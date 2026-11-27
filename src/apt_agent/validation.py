"""单动作校验：仅补机械参数；证据、时间与事务分别校验。"""

# 模块关系：模型单动作 JSON → 当前工具 schema → 焦点／时间／续页机械补全 → 环境边界校验 → 记忆事务预演；此层不执行工具。

from types import SimpleNamespace
from copy import deepcopy
from datetime import datetime, timezone
import re
import json

import jsonschema

from detectors.inference import BASELINE_FEATURES
from env.schemas import InternalDecisionEnvelope
from env.tools.feedback import (
    PublicValidationError,
    public_validation_error,
    generation_error,
)
from env.tools.registry import MEMORY_TOOLS, restore_page_arguments


# 输入：value：待转换、校验或计算的输入值。
# 返回：精确的 UTC 整数纳秒；格式或日期非法时抛 PublicValidationError。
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


# 类型职责：把模型公共动作转换成可执行内部决策，并在副作用发生前检查约束。
class ActionValidator:
    # 用途：按模型合同校验动作，补全时间、焦点、分页和内部记忆操作；不执行工具。
    # 输入：response：模型原始提议或服务响应，不应在补全时原地改写。
    #       context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    #       env：实现 Environment 合同的当前调查环境。
    #       memory：调查记忆控制器或其受限视图；默认 None。
    # 返回：补全后的 InternalDecisionEnvelope，包含派生的 decision_id、focus_case_id、memory_ops 与
    # action。
    def resolve(self, response, context, env, memory=None):
        failure = generation_error(response)
        if failure:
            raise PublicValidationError(
                failure
                + ' Required final shape: {"decision_summary":"purpose","action":{"tool_name":"available name","arguments":{}}}. Keep reasoning brief and fill arguments from the tool schema.'
            )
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
                    ' Required shape: {"decision_summary":"purpose","action":{"tool_name":"available name","arguments":{}}}. Fill arguments from that tool schema.'
                )
            )
            raise PublicValidationError(
                "format_error: return exactly one JSON object; no leading prose, fences or tool tags."
                + detail
            )
        name = (
            (response.get("action") or {}).get("tool_name")
            if isinstance(response, dict) and isinstance(response.get("action"), dict)
            else None
        )
        if isinstance(name, str) and name not in context.get(
            "available_tool_names", env.registry.specs
        ):
            raise PublicValidationError(
                "tool_not_available: choose one of "
                + ", ".join(context.get("available_tool_names", env.registry.specs))
            )
        try:
            jsonschema.validate(response, context["decision_schema"])
        except jsonschema.ValidationError as exc:
            raise PublicValidationError(
                public_validation_error(exc, prefix=())
                + ' Required shape: {"decision_summary":"purpose","action":{"tool_name":"one available tool","arguments":{...}}}. '
                "Output one JSON object, no prose, fences or tool tags. Use the named tool schema; do not output memory_ops."
            ) from exc
        if memory is None and "resolution_state" in context:
            memory = SimpleNamespace(**context["resolution_state"])
        # 公共提议保持原样用于审计，下面只在副本上补内部字段。
        proposed = deepcopy(response)
        action = proposed["action"]
        name, args = action["tool_name"], action["arguments"]
        if name == "advance_time":
            if not proposed["decision_summary"].strip():
                raise PublicValidationError(
                    "window_end_reason_required: explain in decision_summary why this window can end; unfinished tasks remain saved"
                )
            operations = []
            for index, update in enumerate(args.get("updates", [])):
                try:
                    child = self.resolve(
                        {
                            "decision_summary": proposed["decision_summary"],
                            "action": update,
                        },
                        {
                            **context,
                            "decision_schema": context["memory_decision_schema"],
                            "available_tool_names": [
                                "update_investigation",
                                "manage_alert",
                            ],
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
                            for field, store in (("note_id", memory.notes),):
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
        # 续页恢复原查询参数，不能把上一页的时间范围重解释为当前窗口。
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

            # 用途：递归提取结构化 sources 中的 record_id，避免要求模型重复填写内部依据列表。
            # 输入：value：待转换、校验或计算的输入值。
            # 返回：迭代产出：source['record_id']；或 sources(child)。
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
            window = context["window"]
            spec = args.get("time", "current")
            start, end = window["window_start"], window["window_end"]
            if name == "read_audit_events" and args.get("event_ids"):
                if args.keys() & {"time", "node_types", "relation_types", "dst_addr", "exclude_dst_ports"}:
                    raise PublicValidationError(
                        "exact_event_lookup: use event_ids only"
                    )
                start, end = env.task.start_ns, env.visible_until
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
            if not continuation:
                args["time_range"] = {"start": start, "end": end}
            if name in env.task.tool_limits:
                args.update(env.task.tool_limits[name])
            if name == "compare_normal_profile":
                args.setdefault("feature_set", list(BASELINE_FEATURES))
        if context.get("current_detector_query_required"):
            window = context["window"]
            if (
                name != "query_detector"
                or continuation
                or args.get("time_range")
                != {"start": window["window_start"], "end": window["window_end"]}
            ):
                raise PublicValidationError(
                    "current_detector_query_required: first query a detector for time=current; then compare other detectors or investigate any released interval"
                )
        return InternalDecisionEnvelope.model_validate(
            {
                **proposed,
                "decision_id": f"DECISION-{env.decisions:06}",
                "focus_case_id": focus,
                "memory_ops": operations,
            }
        )

    # 用途：验证上下文版本与决策身份，解析公共动作并调用环境校验和记忆事务预演。
    # 输入：response：模型原始提议或服务响应，不应在补全时原地改写。
    #       context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    #       memory：调查记忆控制器或其受限视图。
    #       env：实现 Environment 合同的当前调查环境。
    # 返回：可执行的 InternalDecisionEnvelope；失败抛 PublicValidationError／合同错误，工具未执行。
    def validate(self, response, context, memory, env):
        if context["memory_version"] != memory.version:
            raise PublicValidationError("stale_context")
        decision = self.resolve(response, context, env, memory)
        if any(q.get("decision_id") == decision.decision_id for q in memory.queries):
            raise PublicValidationError("duplicate_decision_id")
        env.validate(decision.action)
        # 工具合同通过后，再在隔离记忆副本预演；任何失败均发生在真实副作用之前。
        if decision.memory_ops:
            memory.preview(
                decision.memory_ops,
                env,
                set(context["included_record_ids"]),
                decision.decision_id,
            )
        return decision
