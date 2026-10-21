"""调查执行：ActionValidator 解析与校验动作；AgentRunner 编排调用、记录和检查点。"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import copy
import json
import time
from urllib.error import HTTPError
from apt_agent.context import ContextBuilder, ContextBudgetExceeded
from apt_agent.memory import MemoryController
from apt_agent.interfaces import Memory, StepResult, Environment, Model
from apt_agent.validation import ActionValidator
import logging

logger = logging.getLogger("apt_agent.agent")
from apt_agent.loop_control import LoopControl
from env.schemas import TERMINAL_CASE_STATUSES
from env.feedback import public_validation_error, is_contract_error
from env.trace import TraceRecorder, load_checkpoint
from runtime_metrics import ResourceMeter
from storage import digest, file_hash


@dataclass
class RunState:
    """一次运行的依赖引用与最新观察；领域状态仍由 MemoryController 管理。"""

    env: Environment
    memory: Memory
    recorder: TraceRecorder
    meter: ResourceMeter
    settings: dict
    initial_decisions: int
    observation: dict
    resumed: bool
    loop_control: LoopControl = field(default_factory=LoopControl)


class APTDetectionAgent:
    """教师生成、策略测试和同策略强化学习共用的调查执行循环。"""

    def __init__(
        self,
        env: Environment,
        policy: Model,
        output,
        context_builder=None,
        ablations=None,
        memory_lifecycle=None,
        retain_checkpoints=False,
        memory_factory=MemoryController,
        validator=None,
        component_config=None,
    ):
        self.env, self.policy, self.output = env, policy, output
        self.memory_factory = memory_factory
        self.validator = validator or ActionValidator()
        self.component_config = component_config or {}
        self.state = None
        self._recorder = None
        self.task = None
        self.builder = context_builder or ContextBuilder()
        self.memory_lifecycle = memory_lifecycle
        if type(retain_checkpoints) is not bool:
            raise ValueError("retain_checkpoints must be boolean")
        self.retain_checkpoints = retain_checkpoints
        if memory_lifecycle is not None:
            if set(memory_lifecycle) - {"archive_after_ns"}:
                raise ValueError("memory lifecycle accepts archive_after_ns only")
            duration = memory_lifecycle.get("archive_after_ns")
            if duration is not None and (type(duration) is not int or duration <= 0):
                raise ValueError("archive_after_ns must be positive or null")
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

    def _configure_tools(self, env):
        env.registry = env.registry.filtered(
            [
                spec.name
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

    def reset(self, task, *, resume=False, source_checkpoint=None):
        """初始化或恢复一次 Episode；不执行模型决策。"""
        if self.state is not None:
            raise RuntimeError(
                "agent already initialized; create a new instance for another episode"
            )
        self.task = task
        self.state = self._initialize_run(task, resume, source_checkpoint)
        logger.info("Episode %s initialized (resume=%s)", task.run_id, resume)
        return self.state.observation

    def step(self) -> StepResult:
        """执行一次联合决策，返回公开观察及结构化终止状态。"""
        if self.state is None:
            raise RuntimeError("reset must precede step")
        if not self.env.done:
            self._step(self.task, self.state)
        observation = self.env.observe()
        return StepResult(
            observation=observation,
            done=self.env.done,
            reason=observation.get("termination_reason") or self.env.reason,
        )

    def finish(self):
        if self.state is None or not self.env.done:
            raise RuntimeError("finish requires a terminated episode")
        return self._finish_run(self.task, self.state)

    def close(self):
        if self._recorder is not None:
            self._recorder.close()
        if hasattr(self.policy, "finalize"):
            self.policy.finalize()

    # ── 初始化与恢复：公开任务、工具状态、调查记忆和运行身份 ──
    def _initialize_run(self, task, resume, source_checkpoint):
        checkpoint = Path(self.output) / "state/checkpoint.json"
        if resume and not checkpoint.exists():
            checkpoint = Path(self.output) / "checkpoint.json"
        if resume and not checkpoint.is_file():
            raise FileNotFoundError("resume requires an existing checkpoint.json")
        if resume and source_checkpoint:
            raise ValueError("choose resume or source_checkpoint, not both")
        if not resume and any(
            (Path(self.output) / name).exists()
            for name in ("events.jsonl", "trace.json", "spans.jsonl")
        ):
            raise ValueError("run output exists; use resume")
        memory = self.memory_factory(task.run_id, task.partition)
        settings = {
            "decision_schema_version": "4",
            "implementation_hash": digest(
                {
                    str(path.relative_to(Path(__file__).parent.parent)): file_hash(path)
                    for folder in ("apt_agent", "env")
                    for path in sorted(
                        (Path(__file__).parent.parent / folder).glob("*.py")
                    )
                }
            ),
            "context_budget": self.builder.token_budget,
            "context_limits": self.builder.limits,
            "model_context": self.builder.model_context,
            "memory_lifecycle": self.memory_lifecycle,
            "trajectory_schema_version": 3,
            "components": self.component_config,
            "memory_contract": memory.capabilities(),
            "memory_implementation": type(memory).__module__
            + "."
            + type(memory).__qualname__,
            "formatter_version": self.builder.formatter.version,
        }
        if resume:
            header = json.loads(checkpoint.read_text())
            if header["policy_hash"] != self.policy.policy_hash:
                raise ValueError("policy changed: cannot resume rollout")
            if header.get("runner_settings") != settings:
                raise ValueError("resume changes context or memory settings")
            if header["environment"]["task"] != task.model_dump():
                raise ValueError("resume task mismatch")
        meter = ResourceMeter()
        env = self.env
        observation = env.reset(task)
        meter.window_started = env.window_started_monotonic
        env.ablations = self.ablations
        self._configure_tools(env)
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
        self._recorder = recorder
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
        if source_checkpoint and not resume:
            bundle = load_checkpoint(source_checkpoint, task.source_checkpoint_hash)
            state = bundle["state"]
            for key in (
                "decision_schema_version",
                "trajectory_schema_version",
                "implementation_hash",
                "memory_contract",
                "memory_implementation",
            ):
                if state.get("runner_settings", {}).get(key) != settings[key]:
                    raise ValueError(
                        "source checkpoint uses a different runtime contract"
                    )
            if state.get("ablations") != self.ablations:
                raise ValueError("continuation changes ablations")
            if digest(state["memory"]) != task.initial_memory_hash:
                raise ValueError("initial memory differs from task")
            observation = env.start_from_snapshot(state["environment"], task)
            prior = copy.deepcopy(state["memory"])
            prior["run_id"] = task.run_id
            prior["provisional_snapshots"] = []
            prior["alert_history"] = []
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
                        and c["status"] not in TERMINAL_CASE_STATUSES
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
        return RunState(
            env,
            memory,
            recorder,
            meter,
            settings,
            initial_decisions,
            observation,
            resume,
            LoopControl(**state["loop_control"]) if resume else LoopControl(),
        )

    # ── 单步执行：观察 → 模型提议 → 校验 → 执行 → 记录 ──
    def _step(self, task, run):
        env, memory, recorder, meter = run.env, run.memory, run.recorder, run.meter
        initial_decisions, observation = (
            run.initial_decisions,
            run.observation,
        )
        observation = {
            **observation,
            "loop_control": run.loop_control.observation(task.budgets),
        }
        started = time.perf_counter()
        prior_window = observation.get("window")
        try:
            context = self.builder.build(observation, memory, env.registry)
        except ContextBudgetExceeded:
            env.stop("context_budget", "token")
            return
        context_seconds = time.perf_counter() - started
        if not env.invocation():
            return
        parent = recorder.append(
            "decision_start",
            {
                "context_hash": context["context_hash"],
                "context": context,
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
            if isinstance(response, dict) and "decision_summary" in response:
                response = {"schema_version": "4", **response}
            policy_meta = output.get("usage", {}) if isinstance(output, dict) else {}
            env.input_tokens += policy_meta.get("input_tokens", 0)
            recorder.append(
                "llm",
                {
                    "response": response,
                    "raw_response": (
                        output.get("raw_response")
                        if isinstance(output, dict)
                        else output
                    ),
                    "context_ref": parent,
                    "usage": policy_meta,
                    "provider_metadata": (
                        output.get("provider_metadata")
                        if isinstance(output, dict)
                        else None
                    ),
                    "token_trace": (
                        output.get("token_trace") if isinstance(output, dict) else None
                    ),
                },
                parent,
            )
            if env.input_tokens >= task.budgets.max_input_tokens:
                env.stop("token_budget", "token")
                raise ValueError("input token budget exceeded")
            stage = "validation"
            decision = self.validator.validate(response, context, memory, env)
            phase_prefix = env.observe()["visible_until_exclusive"]
            run.loop_control.validate(
                decision, phase_prefix, task.budgets.max_consecutive_phase_steps
            )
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
            if result.status == "ok":
                run.loop_control.record_success(decision, phase_prefix)
            if result.status == "tool_error":
                env.stop("tool_error")
            if decision.focus_case_id and memory.focus != decision.focus_case_id:
                memory.focus = decision.focus_case_id
                memory.version += 1
        except Exception as exc:
            if stage == "validation" and is_contract_error(exc):
                intended = (
                    response.get("next_action") if isinstance(response, dict) else None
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
                if (
                    stage == "policy"
                    and getattr(self.policy, "last_raw_response", None) is not None
                ):
                    recorder.append(
                        "model_response_error",
                        {
                            "raw_response": self.policy.last_raw_response,
                            "error_type": type(exc).__name__,
                        },
                        parent,
                    )
                logger.exception("Episode stopped in %s", stage)
                if not env.done:
                    env.stop("policy_error" if stage == "policy" else "runtime_error")
                observation = env.observe()
                recorder.append(
                    "execution_error",
                    {
                        "stage": stage,
                        "error_type": type(exc).__name__,
                        **(
                            {"http_status": exc.code}
                            if isinstance(exc, HTTPError)
                            and isinstance(exc.code, int)
                            and 100 <= exc.code <= 599
                            else {}
                        ),
                    },
                    parent,
                )
        if policy_seconds is None:
            policy_seconds = time.perf_counter() - policy_started
        self._ingest_result(run, result, parent)
        memory.record_query(
            decision, result, context, env.observe()["visible_until_exclusive"]
        )
        record = {
            "context_ref": parent,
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
        logger.debug(
            "Decision %s: tool=%s status=%s memory_version=%s",
            env.decisions,
            result.tool_name if result else None,
            result.status if result else env.reason,
            memory.version,
        )
        self._save_checkpoint(run)
        observation = env.observe()
        run.observation = observation

    def _ingest_result(self, run, result, parent):
        env, memory, recorder = run.env, run.memory, run.recorder
        if result:
            recorder.append("tool", result.model_dump(), parent)
            memory.ingest(env)
            if result.tool_name == "advance_time" and result.status == "ok":
                wake = {} if self.ablations["disable_memory"] else memory.wake(env)
                memory.maintain_lifecycle(
                    env.replay.visible.event_ns, **(self.memory_lifecycle or {})
                )
                if wake:
                    recorder.append("wake", wake, parent)
            recorder.append(
                "cards",
                {
                    "knowledge": [
                        env.knowledge[x].model_dump() for x in result.knowledge_card_ids
                    ],
                    "evidence": [
                        env.evidence[x].model_dump() for x in result.evidence_card_ids
                    ],
                    "anomalies": [
                        env.anomalies[x].model_dump() for x in result.anomaly_card_ids
                    ],
                },
                parent,
            )

    def _save_checkpoint(self, run):
        env, memory, recorder = run.env, run.memory, run.recorder
        settings, initial_decisions = run.settings, run.initial_decisions
        state = {
            "policy_hash": self.policy.policy_hash,
            "runner_settings": settings,
            "loop_control": run.loop_control.snapshot(),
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
        recorder.write("state/checkpoint.json", state)
        if self.retain_checkpoints:
            recorder.write("state/checkpoints/" + digest(state)[7:] + ".json", state)

    # ── 收尾：结果摘要、时间资源与停止原因 ──
    def _finish_run(self, task, run):
        env, memory, recorder, meter, settings = (
            run.env,
            run.memory,
            run.recorder,
            run.meter,
            run.settings,
        )
        recorder.write(
            "investigation.json",
            {
                "cases": memory.cases,
                "alerts": memory.active_alerts(),
                "alert_history": memory.alert_history,
            },
        )
        recorder.write(
            "run.json",
            {
                "task": task.model_dump(),
                "policy_hash": self.policy.policy_hash,
                "runner_settings": settings,
                "loop_control": run.loop_control.snapshot(),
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
                    "hardware_profile",
                    {},
                ),
                "concurrency_profile": env.detector_window_timings[-1].get(
                    "concurrency_profile",
                    {},
                ),
            },
        )
        token_usage = {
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
        }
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
                "hardware_profile",
                {},
            ),
            concurrency_profile=state["detector_window_timings"][-1].get(
                "concurrency_profile",
                {},
            ),
            detector_window_timings=state["detector_window_timings"],
            training_diagnostic=state["detector_window_timings"][-1].get(
                "training_diagnostic",
                False,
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
            measurement_scope="current_process_segment" if run.resumed else "full_run",
        )
        telemetry.update(token_usage)
        recorder.write(
            "metrics.json",
            {
                "runtime": telemetry,
                "tools": counters,
                "api_cost_usd": None,
                "cost_note": "Provider billing rates are not configured.",
                "evaluation_status": "pending",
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
