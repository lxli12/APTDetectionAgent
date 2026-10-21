"""联合决策校验：路由解析、引用范围与调查状态约束。"""

from __future__ import annotations
from env.schemas import TERMINAL_CASE_STATUSES
from env.tools import PHASE_TOOLS
from apt_agent.memory_operations import compile_decision


def phase(memory, env):
    case = memory.cases.get(memory.focus)
    if case:
        if case["status"] in TERMINAL_CASE_STATUSES | {"deferred"}:
            return "WAIT"
        if case["provisional_incident_status"] == "ready_to_alert":
            return "DECIDE"
        if case["supporting_evidence"]:
            return "CORROBORATE"
        return "INVESTIGATE"
    if any(c["status"] == "candidate" for c in memory.candidates.values()):
        return "TRIAGE"
    return "MONITOR"


class ActionValidator:
    """解析可推导的调用元数据，并校验可见性、证据和状态转换。"""

    # ── 参数解析：只补缺省值，显式提供的参数保持原样 ──
    def resolve(self, response, context, memory, env):
        decision = compile_decision(response)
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
            raise ValueError("unknown tool")
        spec = env.registry.specs[action.tool_name]
        if action.workflow_phase is None:
            if action.tool_name == "advance_time":
                selected = "WAIT"
            elif spec.category == "knowledge" or action.tool_name == "fetch_knowledge":
                selected = "EXPLAIN"
            elif action.tool_name == "describe_detector":
                selected = "BOOTSTRAP"
            elif (
                decision.focus_case_id
                and "INVESTIGATE" in PHASE_TOOLS
                and action.tool_name in PHASE_TOOLS["INVESTIGATE"]
            ):
                selected = "INVESTIGATE"
            else:
                selected = "MONITOR"
            if action.tool_name not in PHASE_TOOLS.get(selected, set()):
                selected = next(
                    k for k, names in PHASE_TOOLS.items() if action.tool_name in names
                )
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
            else:
                action.temporal_scope = "case_lifetime"
        if action.knowledge_level is None:
            action.knowledge_level = "none"
        return decision

    # ── 执行前校验：引用、领域事务、工具边界 ──
    def validate(self, response, context, memory, env):
        decision = self.resolve(response, context, memory, env)
        ids = set(context["included_record_ids"])
        if any(q.get("decision_id") == decision.decision_id for q in memory.queries):
            raise ValueError("duplicate decision id")
        if context["memory_version"] != memory.version:
            raise ValueError("stale context")
        if not set(decision.next_action.basis_refs) <= ids:
            raise ValueError("basis ref outside context")
        if (
            decision.focus_case_id
            and decision.focus_case_id not in memory.cases
            and not any(
                op.op == "open_case" and op.arguments.case_id == decision.focus_case_id
                for op in decision.memory_ops
            )
        ):
            raise ValueError("unknown focus case")
        if getattr(env, "ablations", {}).get("disable_memory"):
            fresh_cases = (
                {decision.focus_case_id}
                if any(o.op == "open_case" for o in decision.memory_ops)
                else set()
            )
            if (
                decision.focus_case_id
                and decision.focus_case_id not in ids | fresh_cases
            ):
                raise ValueError("case outside current-window ablation context")
        for op in decision.memory_ops:
            cid = getattr(op.arguments, "case_id", None)
            if cid and decision.focus_case_id != cid:
                raise ValueError("one focus case per decision")
        env.validate(decision.next_action)

        action = decision.next_action
        selected = action.workflow_phase.upper()
        if action.tool_name not in PHASE_TOOLS[selected]:
            raise ValueError("tool unavailable in current phase")

        projected = memory.preview(decision.memory_ops, env, ids, decision.decision_id)
        cid = decision.focus_case_id or context["focus_case_id"]
        case = projected.cases.get(cid)
        if (
            selected in ("INVESTIGATE", "EXPLAIN", "CORROBORATE", "DECIDE")
            and case is None
        ):
            raise ValueError("phase requires a focus case")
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
            raise ValueError("target level incompatible with tool")
        if action.temporal_scope not in spec.temporal_scopes:
            raise ValueError("temporal scope incompatible with tool")
        if (
            action.target_level == "case"
            and case is None
            and action.tool_name not in ("describe_detector",)
        ):
            raise ValueError("case target requires focus case")
        if action.tool_name in (
            "query_detector",
            "scan_statistical_anomalies",
        ) and action.target_level in ("entity", "local_subgraph"):
            targets = action.arguments.get("target_refs", [])
            if not targets or (action.target_level == "entity" and len(targets) != 1):
                raise ValueError(
                    "entity detector action requires one explicit observed target"
                )
            if action.target_level == "local_subgraph":
                catalog = context["body"]["L0"]["detector_catalog"]
                if not any(
                    t["template_id"] == action.arguments["detector_id"]
                    and t["granularity"] == "local_subgraph"
                    for t in catalog
                ):
                    raise ValueError("detector does not produce local subgraphs")
        tr = action.arguments.get("time_range")
        window = context["body"]["L1"]["observation"].get("window") or {}
        if (
            tr
            and action.temporal_scope == "current_window"
            and tr["start"] < window.get("window_start", env.task.start_ns)
        ):
            raise ValueError("current_window query crosses released window boundary")
        if (
            tr
            and action.temporal_scope == "short_horizon"
            and context["visible_until_exclusive"] - tr["start"]
            > env.task.short_horizon_ns
        ):
            raise ValueError("short_horizon query exceeds frozen task horizon")
        if action.temporal_scope == "case_lifetime":
            if case is None:
                raise ValueError("case_lifetime requires focus case")
            if tr and tr["start"] < case["event_time_start"]:
                raise ValueError("case_lifetime query precedes case evidence")

    # ── 知识访问：已有观察与显式调查缺口 ──
    def _validate_knowledge(self, action, selected, cid, ids, memory, env):
        knowledge_tool = env.registry.specs[action.tool_name].category == "knowledge"
        if knowledge_tool and (
            selected != "EXPLAIN" or action.knowledge_level == "none"
        ):
            raise ValueError("knowledge lookup requires explicit explanation level")
        if (
            not knowledge_tool
            and action.knowledge_level != "none"
            and action.tool_name != "fetch_knowledge"
        ):
            raise ValueError("non-knowledge action must use knowledge_level none")
        if selected == "EXPLAIN":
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
                raise ValueError("knowledge gap outside context or focus case")
            if not observed and not valid_gaps:
                raise ValueError(
                    "EXPLAIN requires prior evidence or explicit knowledge gap"
                )
            if not observed <= memory.evidence.keys() or not observed <= ids:
                raise ValueError("knowledge basis outside observed context")
        if action.tool_name == "expand_attack_relations" and not any(
            k in ids and c["attack_id"] == action.arguments["attack_id"]
            for k, c in memory.knowledge.items()
        ):
            raise ValueError("knowledge expansion requires an observed ATT&CK object")

    # ── 生命周期：调查前置条件及数据时间推进 ──
    def _validate_transition(
        self, decision, action, selected, cid, ids, projected, memory, env
    ):
        if selected == "CORROBORATE" and not any(
            h["case_id"] == cid for h in projected.hypotheses.values()
        ):
            raise ValueError("CORROBORATE requires a hypothesis")
        if action.tool_name == "advance_time" and selected != "WAIT":
            raise ValueError("time advance must declare WAIT")
        if (
            action.tool_name == "compare_baseline"
            and action.temporal_scope != "normal_baseline"
        ):
            raise ValueError("baseline comparison must declare normal_baseline scope")
        if decision.next_action.tool_name == "trace_provenance" and not (
            decision.focus_case_id or memory.focus
        ):
            raise ValueError("deep investigation requires focus case")
        if (
            decision.next_action.tool_name
            in ("trace_provenance", "get_entity_timeline", "compare_baseline")
            and not decision.next_action.basis_refs
        ):
            raise ValueError("investigation requires explicit basis")
        if decision.next_action.tool_name == "advance_time":
            changed = {
                getattr(op.arguments, "case_id", None)
                for op in decision.memory_ops
                if op.op in ("defer_case", "close_case", "emit_alert")
            }
            for c in memory.cases.values():
                if (
                    getattr(env, "ablations", {}).get("disable_memory")
                    and c["case_id"] not in ids
                ):
                    continue
                pending = [
                    g
                    for g in memory.gaps.values()
                    if g["case_id"] == c["case_id"]
                    and g["status"] == "open"
                    and (
                        g["wait_until"] is None
                        or g["wait_until"] <= env.replay.visible.event_ns
                    )
                ]
                if (
                    c["priority"] >= 8
                    and c["status"] in ("open", "investigating", "ready_for_review")
                    and pending
                    and c["case_id"] not in changed
                ):
                    raise ValueError("urgent actionable gap before time advance")
