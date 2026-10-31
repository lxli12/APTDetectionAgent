"""联合决策校验：请求补全、路由解析、引用范围与调查状态约束。"""

from __future__ import annotations

from copy import deepcopy
import jsonschema

from apt_agent.memory.operations import compile_decision, resolve_memory_operations
from env.schemas import PHASE_REQUIREMENTS, INVESTIGATION_BASIS_TOOLS
from env.tools.feedback import (
    ContractError,
    PublicValidationError,
    public_validation_error,
    validate_references,
)
from env.tools.registry import TOOL_GROUPS, SELECTORS


class ActionValidator:
    """解析可推导的调用元数据，并校验可见性、证据和状态转换。"""

    # ── 参数解析：只补缺省值，显式提供的参数保持原样 ──
    def resolve(self, response, context, env):
        if response.get("schema_version") == "5":
            response = resolve_proposal(response, context, env)
        decision = compile_decision(response, env.registry)
        if not decision.decision_id:
            decision.decision_id = f"DECISION-{env.decisions:06}"
        cases = {
            getattr(op.arguments, "case_id", None) for op in decision.memory_ops
        } - {None}
        if decision.focus_case_id is None:
            decision.focus_case_id = (
                next(iter(cases)) if len(cases) == 1 else context.get("focus_case_id")
            )
        action = decision.next_action
        if action.tool_name not in env.registry.specs:
            raise ContractError("unknown_tool")
        if action.tool_name not in context.get(
            "available_tool_names", env.registry.specs
        ):
            raise ContractError("tool_not_available")
        spec = env.registry.specs[action.tool_name]
        if action.workflow_phase is None:
            if action.tool_name == "advance_time":
                selected = "WAIT"
            elif spec.category == "knowledge" or action.tool_name == "fetch_knowledge":
                selected = "EXPLAIN"
            elif action.tool_name == "describe_detector":
                selected = "BOOTSTRAP"
            elif decision.focus_case_id and "INVESTIGATE" in spec.allowed_phases:
                selected = "INVESTIGATE"
            else:
                selected = "MONITOR"
            if selected not in spec.allowed_phases:
                selected = spec.allowed_phases[0]
            action.workflow_phase = selected.lower()
        if action.target_level is None:
            targets = action.arguments.get("target_refs", [])
            if "node_uuid" in action.arguments and "entity" in spec.target_levels:
                action.target_level = "entity"
            elif targets and "candidate_set" in spec.target_levels:
                action.target_level = "entity" if len(targets) == 1 else "candidate_set"
            elif (
                spec.target_levels[0] == "case"
                and not decision.focus_case_id
                and "entity" in spec.target_levels
            ):
                action.target_level = "entity"
            else:
                action.target_level = spec.target_levels[0]
        if action.temporal_scope is None:
            tr = action.arguments.get("time_range")
            window = context["body"]["L1"]["observation"].get("window") or {}
            if action.tool_name == "compare_baseline":
                action.temporal_scope = "normal_baseline"
            elif not tr or tr["start"] >= window.get("window_start", env.task.start_ns):
                action.temporal_scope = "current_window"
            elif (
                context["visible_until_exclusive"] - tr["start"]
                <= env.task.short_horizon_ns
            ):
                action.temporal_scope = "short_horizon"
            elif "released_history" in spec.temporal_scopes:
                action.temporal_scope = "released_history"
            else:
                action.temporal_scope = "case_lifetime"
        if action.knowledge_level is None:
            action.knowledge_level = "none"
        return decision

    # ── 执行前校验：引用、领域事务、工具边界 ──
    def validate(self, response, context, memory, env):
        decision = self.resolve(response, context, env)
        ids = set(context["included_record_ids"])
        if any(q.get("decision_id") == decision.decision_id for q in memory.queries):
            raise ContractError("duplicate_decision_id")
        if context["memory_version"] != memory.version:
            raise ContractError("stale_context")
        validate_references(
            decision.next_action.basis_refs,
            ids,
            field="next_action.arguments.basis_refs",
            addressable=context["addressable_record_ids"],
        )
        if (
            decision.focus_case_id
            and decision.focus_case_id not in memory.cases
            and not any(
                op.op == "open_case" and op.arguments.case_id == decision.focus_case_id
                for op in decision.memory_ops
            )
        ):
            raise ContractError("unknown_focus_case")
        if env.ablations.get("disable_memory"):
            fresh_cases = (
                {decision.focus_case_id}
                if any(o.op == "open_case" for o in decision.memory_ops)
                else set()
            )
            if (
                decision.focus_case_id
                and decision.focus_case_id not in ids | fresh_cases
            ):
                raise ContractError("case_outside_current_window_ablation_context")
        for op in decision.memory_ops:
            cid = getattr(op.arguments, "case_id", None)
            if cid and decision.focus_case_id != cid:
                raise ContractError("focus_case_mismatch")
        if decision.next_action.tool_name == "fetch_case_digest":
            target = decision.next_action.arguments["case_id"]
            if (
                target not in memory.cases
                or target not in context["addressable_record_ids"]
            ):
                raise ContractError("case_not_presented")
        env.validate(decision.next_action)

        action = decision.next_action
        for field in ("evidence_ids", "anomaly_ids", "knowledge_ids"):
            if field in action.arguments and not set(action.arguments[field]) <= set(
                context["addressable_record_ids"]
            ):
                from env.tools.feedback import PublicValidationError

                raise PublicValidationError(
                    "retrieval_target_not_presented: Copy saved record IDs from context.L2 or presented cards. "
                    "If none exist, read detector leads or audit events first. Never copy example placeholders."
                )
        selected = action.workflow_phase.upper()
        if selected not in env.registry.specs[action.tool_name].allowed_phases:
            raise ContractError("tool_phase_mismatch")

        projected = memory.preview(decision.memory_ops, env, ids, decision.decision_id)
        cid = decision.focus_case_id or context["focus_case_id"]
        case = projected.cases.get(cid)
        if (
            "focused_case" in PHASE_REQUIREMENTS.get(selected.lower(), [])
            and case is None
        ):
            raise ContractError("focus_case_required")
        self._validate_scope(action, context, env, case)
        self._validate_knowledge(action, selected, cid, ids, memory, env)
        self._validate_transition(
            decision, action, selected, cid, ids, projected, memory, env
        )
        return decision

    # ── 工具范围：实体、时间前缀及结果粒度 ──
    def _validate_scope(self, action, context, env, case):
        spec = env.registry.specs[action.tool_name]
        if action.target_level not in spec.target_levels:
            raise ContractError("target_level_incompatible_with_tool")
        if action.temporal_scope not in spec.temporal_scopes:
            raise ContractError("temporal_scope_incompatible_with_tool")
        if (
            action.target_level == "case"
            and case is None
            and action.tool_name not in ("describe_detector",)
        ):
            raise ContractError("case_target_requires_focus_case")
        if action.tool_name in (
            "query_detector",
            "scan_statistical_anomalies",
        ) and action.target_level in ("entity", "local_subgraph"):
            targets = action.arguments.get("target_refs", [])
            if not targets or (action.target_level == "entity" and len(targets) != 1):
                raise ContractError(
                    "entity_detector_action_requires_one_explicit_observed_target"
                )
            if action.target_level == "local_subgraph":
                catalog = context["body"]["L0"]["detector_catalog"]
                if not any(
                    t["template_id"] == action.arguments["detector_id"]
                    and t["granularity"] == "local_subgraph"
                    for t in catalog
                ):
                    raise ContractError("detector_does_not_produce_local_subgraphs")
        tr = action.arguments.get("time_range")
        window = context["body"]["L1"]["observation"].get("window") or {}
        if (
            tr
            and action.temporal_scope == "current_window"
            and tr["start"] < window.get("window_start", env.task.start_ns)
        ):
            raise ContractError("current_window_query_crosses_released_window_boundary")
        if (
            tr
            and action.temporal_scope == "short_horizon"
            and context["visible_until_exclusive"] - tr["start"]
            > env.task.short_horizon_ns
        ):
            raise ContractError("short_horizon_query_exceeds_frozen_task_horizon")
        if action.temporal_scope == "case_lifetime":
            if case is None:
                raise ContractError("case_lifetime_requires_focus_case")
            if tr and tr["start"] < case["event_time_start"]:
                raise ContractError("case_lifetime_query_precedes_case_evidence")

    # ── 知识访问：已有观察与显式调查缺口 ──
    def _validate_knowledge(self, action, selected, cid, ids, memory, env):
        knowledge_tool = env.registry.specs[action.tool_name].category == "knowledge"
        if knowledge_tool and (
            selected != "EXPLAIN" or action.knowledge_level == "none"
        ):
            raise ContractError("knowledge_lookup_requires_explicit_explanation_level")
        if (
            not knowledge_tool
            and action.knowledge_level != "none"
            and action.tool_name != "fetch_knowledge"
        ):
            raise ContractError("knowledge_level_mismatch")
        if "prior_evidence_or_open_case_gap" in PHASE_REQUIREMENTS.get(
            selected.lower(), []
        ):
            observed = set(action.arguments.get("evidence_refs", [])) | (
                set(action.basis_refs) & memory.evidence.keys()
            )
            explicit_gap = action.arguments.get("knowledge_gap_id")
            gap_ids = set(action.basis_refs) & memory.gaps.keys()
            if explicit_gap:
                gap_ids.add(explicit_gap)
            valid_gaps = {
                key
                for key in gap_ids
                if key in ids
                and key in memory.gaps
                and memory.gaps[key]["case_id"] == cid
                and memory.gaps[key]["status"] == "open"
            }
            if gap_ids - valid_gaps:
                raise ContractError("knowledge_gap_outside_context_or_focus_case")
            if not observed and not valid_gaps:
                raise ContractError(
                    "explain_requires_prior_evidence_or_explicit_knowledge_gap"
                )
            if not observed <= memory.evidence.keys() or not observed <= ids:
                raise ContractError("knowledge_basis_outside_observed_context")
        if action.tool_name == "expand_attack_relations" and not any(
            k in ids and c["attack_id"] == action.arguments["attack_id"]
            for k, c in memory.knowledge.items()
        ):
            raise ContractError(
                "knowledge_expansion_requires_an_observed_att_ck_object"
            )

    # ── 生命周期：调查前置条件及数据时间推进 ──
    def _validate_transition(
        self, decision, action, selected, cid, ids, projected, memory, env
    ):
        if "case_hypothesis" in PHASE_REQUIREMENTS.get(
            selected.lower(), []
        ) and not any(h["case_id"] == cid for h in projected.hypotheses.values()):
            raise ContractError("corroborate_requires_a_hypothesis")
        if action.tool_name == "advance_time" and selected != "WAIT":
            raise ContractError("time_advance_phase_mismatch")
        if (
            action.tool_name == "compare_baseline"
            and action.temporal_scope != "normal_baseline"
        ):
            raise ContractError(
                "baseline_comparison_must_declare_normal_baseline_scope"
            )
        if decision.next_action.tool_name == "trace_provenance" and not (
            decision.focus_case_id or memory.focus
        ):
            raise ContractError("deep_investigation_requires_focus_case")
        if (
            decision.next_action.tool_name in INVESTIGATION_BASIS_TOOLS
            and not decision.next_action.basis_refs
        ):
            raise ContractError("investigation_basis_required")
        if decision.next_action.tool_name == "advance_time":
            changed = {
                getattr(op.arguments, "case_id", None)
                for op in decision.memory_ops
                if op.op in ("defer_case", "close_case", "emit_alert")
            }
            for c in memory.cases.values():
                if env.ablations.get("disable_memory") and c["case_id"] not in ids:
                    continue
                pending = [
                    g
                    for g in memory.gaps.values()
                    if g["case_id"] == c["case_id"]
                    and g["status"] == "open"
                    and (
                        g["wait_until"] is None or g["wait_until"] <= env.visible_until
                    )
                ]
                if (
                    c["priority"] >= 8
                    and c["status"] in ("open", "investigating", "ready_for_review")
                    and pending
                    and c["case_id"] not in changed
                ):
                    raise ContractError("urgent_actionable_gap_before_time_advance")


def resolve_proposal(response, context, env):
    """只补机械字段；明确给出的时间范围、引用和判断均保持原意。"""
    proposed = deepcopy(response)
    if proposed.get("schema_version") != "5":
        raise PublicValidationError(
            "decision_schema_version: new runs require model interface 5"
        )
    try:
        jsonschema.Draft202012Validator(context["decision_schema"]).validate(proposed)
    except jsonschema.ValidationError as exc:
        raise PublicValidationError(
            "invalid_model_field: " + public_validation_error(exc, prefix=())
        ) from exc
    action = proposed["next_action"]
    name, args = action["tool_name"], action["arguments"]
    selector = SELECTORS.get(name)
    if selector:
        field, choices = selector
        value = args.pop(field)
        backend = choices[value]
        if name == "read_records":
            args[
                {
                    "evidence": "evidence_ids",
                    "anomaly": "anomaly_ids",
                    "knowledge": "knowledge_ids",
                }[value]
            ] = args.pop("record_ids")
    else:
        backend = TOOL_GROUPS[name][0]
    action["tool_name"] = backend
    action["basis_refs"] = args.pop("basis_refs", [])
    if "knowledge_level" in args:
        action["knowledge_level"] = args.pop("knowledge_level")
    scope = args.pop("time_scope", None)
    if scope:
        action["temporal_scope"] = scope
    window = context["body"]["L1"]["observation"].get("window") or {}
    if (
        "time_range" not in args
        and "time_range" in env.registry.specs[backend].input_schema["properties"]
    ):
        if scope not in (None, "current_window"):
            raise PublicValidationError(
                "time_range_required: historical scope needs explicit start/end"
            )
        args["time_range"] = {
            "start": window["window_start"],
            "end": window["window_end"],
        }
    limits = env.task.tool_limits.get(backend, {})
    for field, value in limits.items():
        if field in env.registry.specs[backend].input_schema["properties"]:
            args.setdefault(field, value)
    resolve_memory_operations(proposed.get("memory_ops", []), context, env.decisions)
    proposed["schema_version"] = "4"
    return proposed
