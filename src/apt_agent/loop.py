"""执行调查决策循环并验证阶段允许的操作。"""

from __future__ import annotations

from pathlib import Path
import copy
import json
import time

from jsonschema import ValidationError as ToolValidationError

from apt_agent.context import ContextBuilder, ContextBudgetExceeded
from apt_agent.memory import MemoryController
from env.schemas import DecisionEnvelope, PHASE_MEMORY_OPS
from env.tools import PHASE_TOOLS, ToolRegistry, public_validation_error
from env.trace import TraceRecorder, load_checkpoint
from runtime_metrics import ResourceMeter
from storage import canonical, digest

# 推断调查动作对应的工作流阶段。

__all__ = ["PHASE_TOOLS", "phase"]


# 结合工具和案件状态确定当前调查阶段。
def phase(memory, env):
    case = memory.cases.get(memory.focus)
    if case:
        if case["status"] in ("deferred", "closed_benign", "merged"):
            return "WAIT"
        if case["provisional_incident_status"] == "ready_to_alert":
            return "DECIDE"
        if case["supporting_evidence"]:
            return "CORROBORATE"
        return "INVESTIGATE"
    if any(c["status"] == "candidate" for c in memory.candidates.values()):
        return "TRIAGE"
    return "MONITOR"


# Operations interpret prior context. WAIT also accepts a final case disposition
# in the transaction immediately preceding release of the next window.
# 限定各调查阶段允许执行的记忆操作。


# 校验策略动作与环境、记忆和工作流约束的一致性。


# 集中检查结构化动作的合法性。
class ActionValidator:
    # 核验动作范围、阶段与证据条件后交由环境验证。
    def validate(self, response, context, memory, env):
        decision = DecisionEnvelope.model_validate(response)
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
        if any(op.op not in PHASE_MEMORY_OPS[selected] for op in decision.memory_ops):
            raise ValueError("memory operation unavailable in requested phase")
        if action.tool_name not in PHASE_TOOLS[selected]:
            raise ValueError("tool unavailable in current phase")
        # Validate the transaction against prior context, then evaluate the action
        # preconditions on its projected state. Nothing is committed here.

        projected = copy.deepcopy(memory)
        projected.transaction(decision.memory_ops, env, ids, decision.decision_id)
        cid = decision.focus_case_id or context["focus_case_id"]
        case = projected.cases.get(cid)
        if (
            selected in ("INVESTIGATE", "EXPLAIN", "CORROBORATE", "DECIDE")
            and case is None
        ):
            raise ValueError("phase requires a focus case")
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
        # 知识解释动作必须具有合法调查依据与目标范围。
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
        if any(
            o.op in ("emit_alert", "update_alert", "retract_alert")
            for o in decision.memory_ops
        ) and selected not in ("DECIDE", "WAIT"):
            raise ValueError("alert mutation requires DECIDE or transition to WAIT")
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
        # 推进时间前校验案件等待状态及必要的处置条件。
        if decision.next_action.tool_name == "advance_time":
            # Future-wait gaps are valid; immediately actionable high-priority open
            # questions must be deferred/resolved explicitly by this transaction.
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
        return decision


# 实现教师生成、策略评测和在线强化学习共用的调查执行循环。


# 协调上下文构建、策略决策、记忆事务和工具执行。
class AgentRunner:
    """The single execution loop used by teachers, policy testing and on-policy RL."""

    def __init__(
        self,
        env,
        policy,
        output,
        context_builder=None,
        ablations=None,
        memory_lifecycle=None,
    ):
        self.env, self.policy, self.output = env, policy, output
        self.builder = context_builder or ContextBuilder()
        # None 保持已有调用接口；新运行可显式关闭自动降温或配置时长。
        self.memory_lifecycle = memory_lifecycle
        if memory_lifecycle is not None:
            if set(memory_lifecycle) != {"cold_after_ns", "archive_after_ns"}:
                raise ValueError("memory lifecycle requires both residency durations")
            values = list(memory_lifecycle.values())
            if not all(v is None for v in values) and (
                any(type(v) is not int or v <= 0 for v in values)
                or memory_lifecycle["archive_after_ns"]
                < memory_lifecycle["cold_after_ns"]
            ):
                raise ValueError(
                    "memory residency durations must be ordered positive integers or both null"
                )
        self.ablations = {
            name: False
            for name in ("disable_knowledge", "disable_memory", "disable_detector")
        }
        supplied = ablations or {}
        if set(supplied) - self.ablations.keys() or any(
            type(v) is not bool for v in supplied.values()
        ):
            raise ValueError("unknown ablation settings")
        self.ablations.update(supplied)
        self.builder.disable_memory = self.ablations["disable_memory"]

    # 将当前工具合同与可用能力配置给策略。
    def _configure_tools(self, env):
        env.registry = ToolRegistry(
            [
                spec
                for spec in env.registry.specs.values()
                if not (
                    self.ablations["disable_knowledge"]
                    and (spec.category == "knowledge" or spec.name == "fetch_knowledge")
                    or self.ablations["disable_detector"]
                    and spec.category == "detector"
                    or self.ablations["disable_memory"]
                    and spec.category == "memory_read"
                )
            ]
        )

    # 运行或恢复完整调查并记录决策轨迹与检查点。
    def run(self, task, resume=False, source_checkpoint=None):
        try:
            return self._run(task, resume, source_checkpoint)
        finally:
            if hasattr(self.policy, "finalize"):
                self.policy.finalize()

    def _run(self, task, resume, source_checkpoint):
        checkpoint = Path(self.output) / "checkpoint.json"
        if resume and not checkpoint.is_file():
            raise FileNotFoundError("resume requires an existing checkpoint.json")
        if resume and source_checkpoint:
            raise ValueError("choose resume or source_checkpoint, not both")
        if not resume and (Path(self.output) / "spans.jsonl").exists():
            if (Path(self.output) / "spans.jsonl").stat().st_size:
                raise ValueError("run output exists; use resume")
        settings = {
            "context_budget": self.builder.token_budget,
            "context_limits": self.builder.limits,
            "memory_lifecycle": self.memory_lifecycle,
        }
        if resume:
            header = json.loads(checkpoint.read_text())
            if header["policy_hash"] != self.policy.policy_hash:
                raise ValueError("policy changed: cannot resume rollout")
            if header.get("runner_settings", settings) != settings:
                raise ValueError("resume changes context or memory settings")
            if header["environment"]["task"] != task.model_dump():
                raise ValueError("resume task mismatch")
        meter = ResourceMeter()
        env = self.env
        observation = env.reset(task)
        meter.window_started = env.window_started_monotonic
        env.ablations = self.ablations
        self._configure_tools(env)
        memory = MemoryController(task.run_id, task.partition)

        recover_sequence = None
        if resume and checkpoint.exists():
            resume_header = json.loads(checkpoint.read_text())
            if resume_header.get("ablations") != self.ablations:
                raise ValueError("resume changes ablations")
            if resume_header["policy_hash"] != self.policy.policy_hash:
                raise ValueError("policy changed: cannot resume rollout")
            recover_sequence = resume_header["trace_sequence"]
        recorder = TraceRecorder(
            self.output,
            task.run_id,
            {
                **task.resource_hashes,
                "policy": self.policy.policy_hash,
                "ablations": digest(self.ablations),
            },
            recover_sequence,
        )
        if resume and checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            if state["policy_hash"] != self.policy.policy_hash:
                raise ValueError("policy changed: cannot reuse on-policy rollout")
            env.restore(state["environment"], retry_policy_error=True)
            memory.restore(state["memory"])
            observation = env.observe()
            if recorder.sequence != state["trace_sequence"]:
                raise ValueError("uncommitted trace tail requires explicit recovery")
        elif recorder.sequence:
            raise ValueError("run output exists; use resume")
        initial_decisions = 0
        # 从公开检查点恢复调查前缀，并保留续跑来源。
        if source_checkpoint and not resume:
            bundle = load_checkpoint(source_checkpoint, task.source_checkpoint_hash)
            state = bundle["state"]
            if state.get("ablations") != self.ablations:
                raise ValueError("continuation changes ablations")
            if digest(state["memory"]) != task.initial_memory_hash:
                raise ValueError("initial memory differs from task")
            observation = env.start_from_snapshot(state["environment"], task)
            prior = copy.deepcopy(state["memory"])
            prior["run_id"] = task.run_id
            prior["provisional_snapshots"] = []
            prior["alert_history"] = []
            # Existing active alerts are not silently new detections. A source
            # checkpoint with alerts requires their complete lineage history.
            prior["alert_history"] = copy.deepcopy(state["memory"]["alert_history"])
            memory.restore(prior)
            initial_decisions = env.decisions
            recorder.append(
                "initial_state",
                {
                    "source_checkpoint_hash": task.source_checkpoint_hash,
                    "source_span_hash": bundle["source_span_hash"],
                    "source_memory_hash": digest(state["memory"]),
                    "initial_memory_hash": digest(memory.snapshot()),
                    "memory": memory.snapshot(),
                    "visible_until_exclusive": env.replay.visible.event_ns,
                    "initial_policy_decisions": initial_decisions,
                    "initial_incidents": [
                        c["provisional_malicious_nodes"]
                        for c in memory.cases.values()
                        if c["provisional_malicious_nodes"]
                        and c["status"] not in ("closed_benign", "merged")
                    ],
                },
            )
        elif task.source_checkpoint_hash and not resume:
            raise ValueError("source checkpoint required by task")
        elif resume:
            initial_decisions = resume_header.get("initial_decisions", 0)
        self._configure_tools(env)
        env.memory_reader = lambda cid: memory.cases[cid]
        if hasattr(self.policy, "reset"):
            self.policy.reset(task)
        if resume and hasattr(self.policy, "restore"):
            if not state.get("policy_state"):
                raise ValueError("checkpoint lacks policy sampling state")
            self.policy.restore(state["policy_state"], recorder.read())
        # 重复构建上下文、调用策略、应用记忆事务并执行工具直到结束。
        while not env.done:
            started = time.perf_counter()
            prior_window = observation.get("window")
            try:
                context = self.builder.build(observation, memory, env.registry)
            except ContextBudgetExceeded:
                env.stop("context_budget", "token")
                break
            context_seconds = time.perf_counter() - started
            recorder.append_file("context_packages.jsonl", context)
            if not env.invocation():
                break
            parent = recorder.append(
                "decision_start",
                {
                    "context_hash": context["context_hash"],
                    "memory_version": memory.version,
                },
            )
            response = None
            decision = None
            policy_meta = {}
            result = None
            stage = "policy"
            policy_started = time.perf_counter()
            policy_seconds = None
            try:
                if hasattr(self.policy, "first_corrected_decision"):
                    output = self.policy.first_corrected_decision
                    del self.policy.first_corrected_decision
                else:
                    output = self.policy.act(context, env.registry.descriptors())
                policy_seconds = time.perf_counter() - policy_started
                response = (
                    output["decision"]
                    if isinstance(output, dict) and "decision" in output
                    else output
                )
                policy_meta = (
                    output.get("usage", {}) if isinstance(output, dict) else {}
                )
                env.input_tokens += policy_meta.get("input_tokens", 0)
                recorder.append(
                    "llm",
                    {
                        "response": response,
                        "context": context,
                        "usage": policy_meta,
                        "provider_metadata": (
                            output.get("provider_metadata")
                            if isinstance(output, dict)
                            else None
                        ),
                        "token_trace": (
                            output.get("token_trace")
                            if isinstance(output, dict)
                            else None
                        ),
                    },
                    parent,
                )
                if env.input_tokens >= task.budgets.max_input_tokens:
                    env.stop("token_budget", "token")
                    raise ValueError("input token budget exceeded")
                stage = "validation"
                decision = ActionValidator().validate(response, context, memory, env)
                stage = "memory"
                prior = memory.version
                memory.transaction(
                    decision.memory_ops,
                    env,
                    set(context["included_record_ids"]),
                    decision.decision_id,
                    env.decisions - initial_decisions - 1,
                )
                recorder.append(
                    "memory_transaction",
                    {
                        "before": prior,
                        "after": memory.version,
                        "operations": [o.model_dump() for o in decision.memory_ops],
                        "provisional": (
                            memory.provisional_snapshots[-1]
                            if decision.memory_ops
                            else None
                        ),
                    },
                    parent,
                )
                stage = "tool"
                observation = env.step(decision.next_action)
                result = env.last_result
                if result.status == "tool_error":
                    env.stop("tool_error")
                if decision.focus_case_id and memory.focus != decision.focus_case_id:
                    memory.focus = decision.focus_case_id
                    memory.version += 1
            except Exception as exc:
                # 只把决策合同错误交回策略纠正。服务/代码故障立即停止，
                # 不反复消耗 API，也不把上一轮工具结果记成新观察。
                if stage == "validation" and isinstance(
                    exc, (ValueError, ToolValidationError)
                ):
                    intended = (
                        response.get("next_action")
                        if isinstance(response, dict)
                        else None
                    )
                    observation = env.reject(intended, public_validation_error(exc))
                    result = env.last_result
                    recorder.append(
                        "validation_error",
                        {
                            "error_type": type(exc).__name__,
                            "error": public_validation_error(exc),
                        },
                        parent,
                    )
                else:
                    if not env.done:
                        env.stop(
                            "policy_error" if stage == "policy" else "runtime_error"
                        )
                    observation = env.observe()
                    # 错误文本可能包含 URL/凭据/SQL；轨迹只记录阶段和类型。
                    recorder.append(
                        "execution_error",
                        {
                            "stage": stage,
                            "error_type": type(exc).__name__,
                        },
                        parent,
                    )
            if policy_seconds is None:
                policy_seconds = time.perf_counter() - policy_started
            if result:
                recorder.append("tool", result.model_dump(), parent)
                memory.ingest(env)
                if result.tool_name == "advance_time" and result.status == "ok":
                    wake = {} if self.ablations["disable_memory"] else memory.wake(env)
                    if self.memory_lifecycle is None:
                        memory.maintain_lifecycle(env.replay.visible.event_ns)
                    elif self.memory_lifecycle["cold_after_ns"] is not None:
                        memory.maintain_lifecycle(
                            env.replay.visible.event_ns, **self.memory_lifecycle
                        )
                    if wake:
                        recorder.append("wake", wake, parent)
                recorder.append(
                    "cards",
                    {
                        "knowledge": [
                            env.knowledge[x].model_dump()
                            for x in result.knowledge_card_ids
                        ],
                        "evidence": [
                            env.evidence[x].model_dump()
                            for x in result.evidence_card_ids
                        ],
                        "anomalies": [
                            env.anomalies[x].model_dump()
                            for x in result.anomaly_card_ids
                        ],
                    },
                    parent,
                )
            memory.version += 1
            memory.queries.append(
                {
                    "decision_id": decision.decision_id if decision else None,
                    "tool": result.tool_name if result else None,
                    "status": result.status if result else None,
                    "workflow_phase": (
                        decision.next_action.workflow_phase if decision else None
                    ),
                }
            )
            record = {
                "context": context,
                "decision": decision.model_dump() if decision else response,
                "result": result.model_dump() if result else None,
                "memory_version": memory.version,
                "memory_hash": digest(memory.snapshot()),
                "usage": policy_meta,
                "elapsed_seconds": time.perf_counter() - started,
                "context_seconds": context_seconds,
                "policy_seconds": policy_seconds,
            }
            meter.decision(record["elapsed_seconds"], policy_meta)
            if result and result.tool_name == "advance_time" and result.status == "ok":
                next_window = observation.get("window")
                if (
                    next_window is None
                    or prior_window is None
                    or next_window["window_start"] != prior_window["window_start"]
                ):
                    meter.close_window(env.previous_window_finished_monotonic)
                    if next_window is not None:
                        meter.window_started = env.window_started_monotonic
            recorder.append("decision_end", record, parent)
            recorder.append_file("trajectory.jsonl", record)
            state = {
                "policy_hash": self.policy.policy_hash,
                "runner_settings": settings,
                "ablations": self.ablations,
                "trace_sequence": recorder.sequence,
                "environment": env.snapshot(),
                "memory": memory.snapshot(),
                "visible_until_exclusive": env.replay.visible.event_ns,
                "initial_decisions": initial_decisions,
                "policy_state": (
                    self.policy.snapshot() if hasattr(self.policy, "snapshot") else None
                ),
            }
            recorder.write("checkpoint.json", state)
            state_hash = digest(state)
            recorder.write("checkpoints/" + state_hash[7:] + ".json", state)
            recorder.append_file(
                "checkpoint_index.jsonl",
                {
                    "state_hash": state_hash,
                    "sequence_id": recorder.sequence,
                    "visible_until_exclusive": env.replay.visible.event_ns,
                },
            )
            observation = env.observe()
        recorder.write("final_alerts.json", memory.active_alerts())
        recorder.write("cases.json", memory.cases)
        for name, rows in [
            ("alert_history.jsonl", memory.alert_history),
            ("memory_deltas.jsonl", memory.history),
            ("provisional_snapshots.jsonl", memory.provisional_snapshots),
            ("anomaly_cards.jsonl", list(memory.anomalies.values())),
            ("evidence_cards.jsonl", list(memory.evidence.values())),
            ("knowledge_cards.jsonl", list(memory.knowledge.values())),
        ]:
            with (recorder.root / name).open("w") as f:
                for row in rows:
                    f.write(canonical(row) + "\n")
        recorder.write(
            "manifest.json",
            {
                "task": task.model_dump(),
                "policy_hash": self.policy.policy_hash,
                "runner_settings": settings,
                "ablations": self.ablations,
                "tool_registry_hash": env.registry.hash,
                "done": env.done,
                "status": (
                    "failed"
                    if env.reason in {"policy_error", "runtime_error", "tool_error"}
                    else "completed" if env.reason == "stream_exhausted" else "stopped"
                ),
                "termination_reason": env.reason,
                "production_data": env.adapter.production,
                "execution_profile": env.detector_window_timings[-1]["profile"],
                "warm_cached": env.detector_window_timings[-1]["warm_cached"],
                "hardware_profile": env.detector_window_timings[-1].get(
                    "hardware_profile", {}
                ),
                "concurrency_profile": env.detector_window_timings[-1].get(
                    "concurrency_profile", {}
                ),
            },
        )
        recorder.write("tool_usage.json", env.snapshot()["counters"])
        recorder.write(
            "token_usage.json",
            {
                "input_tokens": env.input_tokens,
                "output_tokens": sum(
                    r["payload"].get("usage", {}).get("output_tokens", 0)
                    for r in recorder.read()
                    if r["kind"] == "llm"
                ),
                "cached_input_tokens": sum(
                    r["payload"].get("usage", {}).get("cached_input_tokens", 0)
                    for r in recorder.read()
                    if r["kind"] == "llm"
                ),
            },
        )
        recorder.write(
            "api_cost.json",
            {
                "api_cost_usd": None,
                "reason": "No provider billing rates configured; token usage retained.",
            },
        )
        meter.close_window()
        telemetry = meter.report()
        state = env.snapshot()
        counters = state["counters"]
        categories = counters["categories"]
        telemetry.update(
            policy_decisions=env.decisions,
            tool_calls_attempted=env.calls,
            tool_calls_successful=counters["successful"],
            tool_calls_failed_or_invalid=counters["failed"],
            analytical_tool_calls=categories["detector"]
            + categories["provenance"]
            + categories["knowledge"],
            knowledge_retrieval_calls=categories["knowledge"],
            memory_retrieval_calls=categories["memory_read"],
            memory_write_operations=sum(
                len(s["payload"]["operations"])
                for s in recorder.read()
                if s["kind"] == "memory_transaction"
            ),
            control_actions=categories["control"],
            detector_tool_calls=categories["detector"],
            provenance_tool_calls=categories["provenance"],
            unique_nodes_retrieved=len(env.observed_nodes),
            unique_edges_retrieved=len(env.observed_edges),
            released_unique_nodes=state["released_unique_nodes"],
            released_unique_edges=state["released_unique_edges"],
            tool_output_bytes=counters["output_bytes"],
            input_tokens=env.input_tokens,
            successful_empty_query_calls=counters["empty_queries"],
            successful_query_calls=counters["successful_queries"],
            budget_exhaustion=counters["exhaustion"],
            replayed_span_seconds=(env.replay.visible.event_ns - task.start_ns) / 1e9,
            execution_profile=state["detector_window_timings"][-1]["profile"],
            warm_cached=state["detector_window_timings"][-1]["warm_cached"],
            hardware_profile=state["detector_window_timings"][-1].get(
                "hardware_profile", {}
            ),
            concurrency_profile=state["detector_window_timings"][-1].get(
                "concurrency_profile", {}
            ),
            detector_window_timings=state["detector_window_timings"],
            training_diagnostic=state["detector_window_timings"][-1].get(
                "training_diagnostic", False
            ),
            context_seconds=[
                s["payload"]["context_seconds"]
                for s in recorder.read()
                if s["kind"] == "decision_end" and "context_seconds" in s["payload"]
            ],
            policy_seconds=[
                s["payload"]["policy_seconds"]
                for s in recorder.read()
                if s["kind"] == "decision_end" and "policy_seconds" in s["payload"]
            ],
            tool_timings=[
                {
                    "tool": s["payload"]["tool_name"],
                    "seconds": s["payload"]["usage"]["latency_ms"] / 1000,
                }
                for s in recorder.read()
                if s["kind"] == "tool" and "latency_ms" in s["payload"]["usage"]
            ],
            measurement_scope="current_process_segment" if resume else "full_run",
        )
        token_usage = json.loads((recorder.root / "token_usage.json").read_text())
        telemetry.update(token_usage)
        recorder.write("resource_usage.json", telemetry)
        for snapshot in memory.provisional_snapshots:
            recorder.append_file(
                "state_hashes.jsonl",
                {
                    "decision_index": snapshot["decision_index"],
                    "state_hash": snapshot["state_hash"],
                },
            )
        self.memory, self.recorder = memory, recorder
        return {
            "alerts": memory.active_alerts(),
            "history": memory.alert_history,
            "memory": memory.snapshot(),
            "environment": env.snapshot(),
            "spans": recorder.read(),
        }
