"""调查 Agent：按观察、决策、记忆提交、工具执行顺序推进并保存恢复状态。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
import copy
import json
import logging
import time

from apt_agent.context import ContextBudgetExceeded
from apt_agent.interfaces import Environment, Memory, MemoryFactory, Model, StepResult
from apt_agent.loop import LoopControl
from env.event_store import EventRecorder, durable_json, sync_directory
from env.schemas import TERMINAL_CASE_STATUSES, ToolCall, task_inputs
from env.tools.feedback import (
    PublicValidationError,
    is_contract_error,
    public_validation_error,
)
from env.trace import load_checkpoint
from runtime_metrics import ResourceMeter, timed
from storage import digest

logger = logging.getLogger("apt_agent.agent")


@dataclass
class RunState:
    """一次运行的依赖引用与最新观察；领域状态仍由 MemoryController 管理。"""

    memory: Memory
    recorder: EventRecorder
    meter: ResourceMeter
    settings: dict
    initial_decisions: int
    observation: dict
    resumed: bool
    window_summary: str = "No model assessment for this window yet."
    printed_window: int | None = None
    loop_control: LoopControl = field(default_factory=LoopControl)


class APTDetectionAgent:
    """教师生成、策略测试和同策略强化学习共用的调查执行循环。"""

    def __init__(
        self,
        env: Environment,
        policy: Model,
        output,
        context_builder,
        memory_factory: MemoryFactory,
        validator,
        ablations=None,
        memory_lifecycle=None,
        retain_checkpoints=False,
        component_config=None,
    ):
        self.env, self.policy, self.output = env, policy, output
        self.memory_factory = memory_factory
        self.validator = validator
        self.component_config = component_config or {}
        self.state = None
        self._recorder = None
        self.task = None
        self.builder = context_builder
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
        try:
            if self._recorder is not None:
                self._recorder.close()
        finally:
            try:
                self.policy.close()
            finally:
                self.env.close()

    # ── 初始化与恢复：公开任务、工具状态、调查记忆和运行身份 ──
    def _initialize_run(self, task, resume, source_checkpoint):
        checkpoint = Path(self.output) / "state/checkpoint.json"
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
            "context_budget": self.builder.token_budget,
            "tool_exposure": self.builder.tool_exposure,
            "model_context": self.builder.model_context,
            "memory_lifecycle": self.memory_lifecycle,
            "components": self.component_config,
            "memory_contract": memory.capabilities(),
            "memory_implementation": type(memory).__module__
            + "."
            + type(memory).__qualname__,
        }
        state = json.loads(checkpoint.read_text()) if resume else None
        if resume:
            self._validate_resume(state, task, settings)
        meter = ResourceMeter()
        env = self.env
        env.configure_storage(Path(self.output) / "state/detector")
        observation = env.reset(task, defer_window=bool(resume or source_checkpoint))
        meter.window_started = env.window_started_monotonic
        env.configure_investigation(self.ablations)
        recover_sequence = state["trace_sequence"] if resume else None
        recorder = EventRecorder(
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
        if resume:
            env.restore(state["environment"])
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
                    "visible_until_exclusive": env.visible_until,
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
            initial_decisions = state["initial_decisions"]
        env.configure_investigation(
            self.ablations,
            lambda arguments: memory.read_memory(
                arguments, task.tool_limits["read_memory"]["limit"]
            ),
        )
        self.policy.reset(task)
        if resume:
            self.policy.restore(state["policy_state"], recorder.read())
        run = RunState(
            memory,
            recorder,
            meter,
            settings,
            initial_decisions,
            observation,
            resume,
            LoopControl(),
        )
        if not resume:
            self._save_checkpoint(run)
        if env.pending_advance:
            # 已提交窗口不在恢复时重复输出；新窗口重新收集模型判断。
            run.printed_window = env.visible_until
            self._open_next_window(run)
        return run

    def _validate_resume(self, state, task, settings):
        """恢复时核对任务、模型和状态合同，不限制源码修复。"""
        if state["policy_hash"] != self.policy.policy_hash:
            raise ValueError("policy changed: cannot resume rollout")
        previous_settings = {
            key: value
            for key, value in (state.get("runner_settings") or {}).items()
            if key != "implementation_hash"
        }
        current_settings = settings
        if previous_settings != current_settings:
            raise ValueError("resume changes context or memory settings")
        if task_inputs(state["environment"]["task"]) != task_inputs(task.model_dump()):
            raise ValueError("resume task mismatch")
        if state.get("ablations") != self.ablations:
            raise ValueError("resume changes ablations")

    @staticmethod
    def _record_model_response(recorder, output, parent):
        recorder.append(
            "llm",
            {
                "response": output.decision,
                "raw_response": output.raw_response,
                "context_ref": parent,
                "usage": output.usage,
                "provider_metadata": output.provider_metadata,
                "token_trace": output.token_trace,
            },
            parent,
        )

    # ── 单步执行：观察 → 模型提议 → 校验 → 执行 → 记录 ──
    def _step(self, task, run):
        env, memory, recorder = self.env, run.memory, run.recorder
        observation = run.observation
        recovery = run.loop_control.route(env.visible_until, task.budgets)
        if recovery:
            next_case = self.builder.scheduler.select(
                memory, env.visible_until, excluded=run.loop_control.yielded_case_ids
            )
            recovery["next_case_id"] = next_case
            recovery["action"] = "switch_case" if next_case else "advance_window"
            parent = recorder.append("local_recovery", recovery)
            try:
                if next_case:
                    memory.set_focus(next_case, env.visible_until)
                    recorder.append(
                        "recovery_result",
                        {
                            "result": None,
                            "next_case_id": next_case,
                            "memory_hash": digest(memory.snapshot()),
                        },
                        parent,
                    )
                else:
                    # Scheduling only: do not invent a closure, verdict, hypothesis or model decision.
                    prior_window = observation.get("window")
                    observation = env.step(
                        ToolCall(tool_name="advance_time", arguments={})
                    )
                    result = env.last_result
                    memory.ingest(env)
                    wake = {}
                    if result.status != "ok" and not env.done:
                        env.stop(
                            "tool_error"
                            if result.status == "tool_error"
                            else "recovery_error"
                        )
                    recorder.append(
                        "recovery_result",
                        {
                            "result": result.model_dump(),
                            "prior_window": prior_window,
                            "window": observation.get("window"),
                            "wake": wake,
                            "memory_hash": digest(memory.snapshot()),
                        },
                        parent,
                    )
            except Exception as exc:
                logger.exception("Episode stopped during local recovery")
                recorder.append(
                    "recovery_result",
                    {
                        "result": None,
                        "error_type": type(exc).__name__,
                        **self._rpc_error_fields(exc),
                        "memory_hash": digest(memory.snapshot()),
                    },
                    parent,
                )
                observation = self._error_observation("runtime_error", exc)
            run.observation = observation = env.observe()
            if not next_case and env.last_result and env.last_result.status == "ok":
                self._save_checkpoint(run)
                self._open_next_window(run)
            return
        observation = {
            **observation,
            "loop_control": run.loop_control.observation(task.budgets),
        }
        started = time.perf_counter()
        prior_window = observation.get("window")
        try:
            context = self.builder.build(observation, memory, env.registry)
        except ContextBudgetExceeded:
            if not self._summarize_context(run):
                env.stop("context_budget", "token")
                return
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
            output = self.policy.act(context)
            policy_seconds = time.perf_counter() - policy_started
            response = output.decision
            policy_meta = output.usage
            self._record_model_response(recorder, output, parent)
            if not env.record_input_tokens(policy_meta.get("input_tokens", 0)):
                raise ValueError("input token budget exceeded")
            stage = "validation"
            decision = self.validator.validate(response, context, memory, env)
            if decision.focus_case_id in run.loop_control.yielded_case_ids:
                raise PublicValidationError(
                    "This case yielded for the current window. Work on the selected case; "
                    "its evidence and unresolved questions are retained for a later window."
                )
            stage = "memory"
            self._commit_memory(run, decision, context, parent)
            stage = "tool"
            observation = env.step(
                decision.next_action, memory_committed=bool(decision.memory_ops)
            )
            result = env.last_result
            if result.status == "ok":
                run.loop_control.record_success(decision)
            elif result.status in {"invalid", "not_ready"}:
                run.loop_control.record_rejection(decision.focus_case_id)
            if result.status == "tool_error":
                env.stop("tool_error")
            if decision.focus_case_id:
                memory.set_focus(decision.focus_case_id, env.visible_until)
        except Exception as exc:
            if stage == "validation" and is_contract_error(exc):
                intended = (
                    response.get("next_action") if isinstance(response, dict) else None
                )
                error = public_validation_error(exc) + (
                    " No proposed memory updates were committed and the tool was not executed. "
                    "Correct the indicated fields using the current context; the scheduler will move on after the local correction allowance."
                )
                observation = env.reject(intended, error)
                run.loop_control.record_rejection(
                    context.get("focus_case_id"),
                    format_error=isinstance(response, dict)
                    and "invalid_raw_response" in response,
                )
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
                if stage == "policy" and self.policy.last_raw_response is not None:
                    recorder.append(
                        "model_response_error",
                        {
                            "raw_response": self.policy.last_raw_response,
                            "error_type": type(exc).__name__,
                        },
                        parent,
                    )
                logger.exception("Episode stopped in %s", stage)
                # 首错误先落入轨迹，停止RPC失败时不能丢失原始故障。
                recorder.append(
                    "execution_error",
                    {
                        "stage": stage,
                        "error_type": type(exc).__name__,
                        **self._rpc_error_fields(exc),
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
                observation = self._error_observation(
                    "policy_error" if stage == "policy" else "runtime_error", exc
                )
        if policy_seconds is None:
            policy_seconds = time.perf_counter() - policy_started
        self._ingest_result(run, result, parent)
        memory.record_query(
            decision,
            result,
            context,
            env.observe()["visible_until_exclusive"],
            requested=response,
        )
        self._complete_step(
            run,
            decision,
            response,
            result,
            parent,
            policy_meta,
            started,
            context_seconds,
            policy_seconds,
            prior_window,
            observation,
        )

    def _summarize_context(self, run):
        """仅在完整当前输入装不下时概括旧发现；不改原笔记或判断状态。"""
        memory, env = run.memory, self.env
        focus = self.builder.scheduler.select(
            memory, env.visible_until, excluded=run.loop_control.yielded_case_ids
        )
        if focus is None:
            return False
        eligible = [
            n
            for n in memory.notes.values()
            if n["case_id"] == focus and n["kind"] == "finding" and not n.get("task_id")
        ]
        old = eligible[:-2]
        if not old:
            return False
        source_hash = digest(old)
        if memory.summaries.get(focus, {}).get("source_hash") == source_hash:
            return False
        schema = {
            "type": "object",
            "properties": {"summary": {"type": "string", "minLength": 1}},
            "required": ["summary"],
            "additionalProperties": False,
        }
        messages = [
            {
                "role": "system",
                "content": "Compress these older investigation findings into a concise factual summary. Preserve counterevidence, uncertainty, entity identity and unresolved distinctions. Do not infer new facts or verdicts. Return only a JSON object with summary.",
            },
            {"role": "user", "content": json.dumps(old, ensure_ascii=False)},
        ]
        count = (
            self.builder.message_counter(messages)
            if self.builder.message_counter
            else self.builder.count(json.dumps(messages))
        )
        if count > self.builder.token_budget or not env.invocation():
            return False
        output = self.policy.act({"messages": messages, "decision_schema": schema})
        import jsonschema

        valid = True
        try:
            jsonschema.validate(output.decision, schema)
        except jsonschema.ValidationError:
            valid = False
        env.record_input_tokens(output.usage.get("input_tokens", 0))
        run.recorder.append(
            "context_compaction",
            {
                "case_id": focus,
                "source_hash": source_hash,
                "note_ids": [n["note_id"] for n in old],
                "messages": messages,
                "raw_response": output.raw_response,
                "response": output.decision,
                "usage": output.usage,
                "accepted": valid,
            },
        )
        if not valid:
            return False
        memory.summaries[focus] = {
            "source_hash": source_hash,
            "note_ids": [n["note_id"] for n in old],
            "text": output.decision["summary"],
            "sources": list(
                dict.fromkeys(s["record_id"] for n in old for s in n["sources"])
            ),
        }
        return True

    @staticmethod
    def _rpc_error_fields(error):
        """只记录接口与固定错误码，首错误定位不依赖另存完整报文。"""
        method, code = getattr(error, "method", None), getattr(error, "code", None)
        return (
            {"rpc_method": method, "rpc_code": code}
            if isinstance(method, str) and isinstance(code, str)
            else {}
        )

    def _error_observation(self, reason, original):
        """尝试正常停止；远端不可用时保留首异常，不伪造完成或检查点。"""
        try:
            if not self.env.done:
                self.env.stop(reason)
            return self.env.observe()
        except Exception as cleanup:
            logger.exception("Episode error cleanup failed")
            raise original from cleanup

    def _complete_step(
        self,
        run,
        decision,
        response,
        result,
        parent,
        policy_meta,
        started,
        context_seconds,
        policy_seconds,
        prior_window,
        observation,
    ):
        """记录本次决策统计、窗口耗时和持久检查点。"""
        env, memory, recorder, meter = self.env, run.memory, run.recorder, run.meter
        record = {
            "context_ref": parent,
            "requested_decision": response,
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
        recorder.append("decision_end", record, parent)
        if decision:
            run.window_summary = decision.decision_summary
            if result and result.status == "ok":
                alerts = [
                    op
                    for op in decision.memory_ops
                    if op.op in {"emit_alert", "update_alert"}
                ]
                for alert in alerts:
                    logger.warning(
                        "⚠️ %s: %s",
                        alert.op,
                        json.dumps(alert.arguments.model_dump(), ensure_ascii=False),
                    )
        if result and result.status == "tool_error":
            logger.error("Tool execution failed: %s %s", result.tool_name, result.error)

        logger.debug(
            "Decision %s: tool=%s status=%s memory_version=%s",
            env.decisions,
            result.tool_name if result else None,
            result.status if result else env.reason,
            memory.version,
        )
        if result and result.tool_name == "advance_time" and result.status == "ok":
            self._save_checkpoint(run)
            self._open_next_window(run)
        observation = env.observe()
        run.observation = observation

    def _commit_memory(self, run, decision, context, parent):
        memory, recorder, env = run.memory, run.recorder, self.env
        prior = memory.version
        memory.transaction(
            decision.memory_ops,
            env,
            set(context["included_record_ids"]),
            decision.decision_id,
            env.decisions - run.initial_decisions - 1,
        )
        recorder.append(
            "memory_transaction",
            {
                "before": prior,
                "after": memory.version,
                "operations": [o.model_dump() for o in decision.memory_ops],
                "resolved_decision": decision.model_dump(),
                "harness_inputs": {
                    "decision_number": env.decisions,
                    "tool_limits": env.task.tool_limits,
                },
                "provisional": (
                    memory.provisional_snapshots[-1] if decision.memory_ops else None
                ),
            },
            parent,
        )

    def _ingest_result(self, run, result, parent):
        env, memory, recorder = self.env, run.memory, run.recorder
        if result:
            recorder.append("tool", result.model_dump(), parent)
            memory.ingest(env)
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

    @timed("checkpoint.agent_total")
    def _save_checkpoint(self, run):
        env, memory, recorder = self.env, run.memory, run.recorder
        settings, initial_decisions = run.settings, run.initial_decisions
        state = {
            "policy_hash": self.policy.policy_hash,
            "runner_settings": settings,
            "ablations": self.ablations,
            "trace_sequence": recorder.sequence,
            "environment": env.snapshot(),
            "memory": memory.snapshot(),
            "visible_until_exclusive": env.visible_until,
            "initial_decisions": initial_decisions,
            "policy_state": self.policy.snapshot(),
        }

        for name in ("observations", "responses", "records", "contexts"):
            folder = Path(self.output) / name
            if folder.is_dir():
                sync_directory(folder)
        durable_json(Path(self.output) / "state/checkpoint.json", state)
        if self.retain_checkpoints:
            durable_json(
                Path(self.output) / "state/checkpoints" / (digest(state)[7:] + ".json"),
                state,
            )

    def _open_next_window(self, run):
        """已提交调查之后开放新窗口；失败保留刚完成的 Agent 提交。"""
        env, memory = self.env, run.memory
        self._print_window_summary(run)
        run.observation = env.open_next_window()
        run.window_summary = "No model assessment for this window yet."
        run.meter.close_window(env.previous_window_finished_monotonic)
        if not env.done:
            run.meter.window_started = env.window_started_monotonic
            memory.ingest(env)
            wake = {} if self.ablations["disable_memory"] else memory.wake(env)
            memory.maintain_lifecycle(
                env.visible_until, **(self.memory_lifecycle or {})
            )
            run.recorder.append(
                "window_opened", {"window": run.observation.get("window"), "wake": wake}
            )

    def _print_window_summary(self, run):
        boundary = self.env.visible_until
        if run.printed_window != boundary:
            logger.info(
                "Window ending at %s: %s",
                datetime.fromtimestamp(boundary / 1e9, timezone.utc).isoformat(),
                run.window_summary,
            )
            run.printed_window = boundary

    # ── 收尾：结果摘要、时间资源与停止原因 ──
    def _build_reports(self, task, run, events):
        env, memory, meter = self.env, run.memory, run.meter
        investigation = {
            "cases": memory.cases,
            "alerts": memory.active_alerts(),
            "alert_history": memory.alert_history,
        }
        summary = {
            "task": task.model_dump(),
            "policy_hash": self.policy.policy_hash,
            "runner_settings": run.settings,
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
            "production_data": env.production_data,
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
        }
        totals = self._event_totals(events)
        token_usage = {"input_tokens": env.input_tokens, **totals["usage"]}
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
            memory_write_operations=totals["memory_write_operations"],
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
            replayed_span_seconds=sum(
                row["window_end_ns"] - row["window_start_ns"]
                for row in state["detector_window_timings"]
            )
            / 1e9,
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
            context_seconds=totals["context_seconds"],
            policy_seconds=totals["policy_seconds"],
            tool_timings=totals["tool_timings"],
            measurement_scope="current_process_segment" if run.resumed else "full_run",
        )
        telemetry.update(token_usage)
        metrics = {
            "runtime": telemetry,
            "tools": counters,
            "api_cost_usd": None,
            "cost_note": "Provider billing rates are not configured.",
            "evaluation_status": "pending",
        }
        result = {
            "alerts": memory.active_alerts(),
            "history": memory.alert_history,
            "memory": memory.snapshot(),
            "environment": state,
            "spans": events,
        }

        return {
            "investigation.json": investigation,
            "run.json": summary,
            "metrics.json": metrics,
        }, result

    def _finish_run(self, task, run):
        self._print_window_summary(run)
        events = run.recorder.read()
        reports, result = self._build_reports(task, run, events)
        for name, report in reports.items():
            run.recorder.write(name, report)
        return result

    @staticmethod
    def _event_totals(events):
        totals = {
            "usage": {"output_tokens": 0, "cached_input_tokens": 0},
            "memory_write_operations": 0,
            "context_seconds": [],
            "policy_seconds": [],
            "tool_timings": [],
        }
        for event in events:
            payload, kind = event["payload"], event["kind"]
            if kind in {"llm", "context_compaction"}:
                for key in totals["usage"]:
                    totals["usage"][key] += payload.get("usage", {}).get(key, 0)
            elif kind == "memory_transaction":
                totals["memory_write_operations"] += len(payload["operations"])
            elif kind == "decision_end":
                for key in ("context_seconds", "policy_seconds"):
                    if key in payload:
                        totals[key].append(payload[key])
            elif kind == "tool" and "latency_ms" in payload["usage"]:
                totals["tool_timings"].append(
                    {
                        "tool": payload["tool_name"],
                        "seconds": payload["usage"]["latency_ms"] / 1000,
                    }
                )
        return totals
