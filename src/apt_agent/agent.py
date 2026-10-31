"""调查 Agent：按观察、决策、记忆提交、工具执行顺序推进并保存恢复状态。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError
import copy
import json
import logging
import time

from apt_agent.context import ContextBudgetExceeded
from apt_agent.interfaces import Memory, MemoryFactory, StepResult, Environment, Model
from apt_agent.loop import LoopControl
from env.tools.feedback import public_validation_error, is_contract_error
from env.schemas import TERMINAL_CASE_STATUSES, ToolCall
from env.trace import TraceRecorder, load_checkpoint
from env.performance import timed
from runtime_metrics import ResourceMeter
from storage import digest, file_hash

logger = logging.getLogger("apt_agent.agent")


@dataclass
class RunState:
    """一次运行的依赖引用与最新观察；领域状态仍由 MemoryController 管理。"""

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
        context_builder,
        memory_factory: MemoryFactory,
        validator,
        ablations=None,
        memory_lifecycle=None,
        retain_checkpoints=False,
        component_config=None,
        resume_repair_from=None,
    ):
        self.env, self.policy, self.output = env, policy, output
        self.memory_factory = memory_factory
        self.validator = validator
        self.component_config = component_config or {}
        self.resume_repair_from = resume_repair_from
        self.state = None
        self._recorder = None
        self._checkpoint_journal = None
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
        try:
            try:
                if self._checkpoint_journal is not None:
                    self._checkpoint_journal.close()
            finally:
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
        has_journal = any((self.output / "state/checkpoint-journal").glob("*.json"))
        if resume and not checkpoint.is_file() and not has_journal:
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
            "decision_schema_version": "5",
            "implementation_hash": digest(
                {
                    str(path.relative_to(Path(__file__).parent.parent)): file_hash(path)
                    for folder in ("apt_agent", "env")
                    for path in sorted(
                        (Path(__file__).parent.parent / folder).rglob("*.py")
                    )
                }
            ),
            "context_budget": self.builder.token_budget,
            "context_limits": self.builder.limits,
            "tool_exposure": self.builder.tool_exposure,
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
        recovery_base = None
        execution_failure = None
        repair_source = None
        discard_pending = False
        state = (
            json.loads(checkpoint.read_text())
            if resume and checkpoint.exists()
            else None
        )
        if resume and has_journal:
            if not getattr(self.env, "async_checkpoints", False):
                raise ValueError(
                    "pending checkpoint journal requires incremental_async mode; journal retained"
                )
            from apt_agent.checkpoint_journal import resume_state

            state, recovery_base = resume_state(self.output)
        if resume:
            self._validate_resume(state, task, settings)
            if self.resume_repair_from:
                repair_source = state
            counters = state["environment"]["counters"]
            if counters["done"] and counters["reason"] in {
                "policy_error",
                "tool_error",
            }:
                execution_failure = state
            if state["environment"].get("checkpoint_recovery") == "last_durable":
                # 窗口尚未完整落盘：只恢复持久前缀，不保留这些未提交的模型决策。
                discard_pending = True
                state = recovery_base
                has_journal = False
                resume = state is not None
                if resume:
                    self._validate_resume(
                        state,
                        task,
                        settings,
                        allow_repaired_implementation=(
                            execution_failure is not None or repair_source is not None
                        ),
                    )
        meter = ResourceMeter()
        env = self.env
        observation = env.reset(task)
        meter.window_started = env.window_started_monotonic
        env.ablations = self.ablations
        self._configure_tools(env)
        recover_sequence = (
            state["trace_sequence"] if resume else (0 if discard_pending else None)
        )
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
        if discard_pending:
            from apt_agent.checkpoint_journal import archive_pending

            archive_pending(self.output, recorder.attempt_id, recover_sequence)
            logger.info(
                "Restored durable trace prefix %s; uncommitted results archived",
                recover_sequence,
            )
        if resume:
            if has_journal:
                env.recover_checkpoint(
                    state["environment"],
                    recovery_base["environment"] if recovery_base else None,
                    retry_execution_error=True,
                )
            else:
                env.restore(state["environment"], retry_execution_error=True)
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
            failed_state = execution_failure or repair_source or state
            counters = failed_state["environment"]["counters"]
            if self.resume_repair_from or (
                counters["done"]
                and counters["reason"] in {"policy_error", "tool_error"}
            ):
                # 保留故障前缀，记录显式恢复的源码身份与原始消耗，便于复核。
                recorder.append(
                    "execution_resume",
                    {
                        "checkpoint_trace_sequence": failed_state["trace_sequence"],
                        "restored_trace_sequence": state["trace_sequence"],
                        "termination_reason": counters["reason"],
                        "repair_from": self.resume_repair_from,
                        "previous_implementation_hash": failed_state["runner_settings"][
                            "implementation_hash"
                        ],
                        "implementation_hash": settings["implementation_hash"],
                        "counters": counters,
                    },
                )
        self._configure_tools(env)
        env.memory_reader = memory.case_digest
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
            LoopControl(**state["loop_control"]) if resume else LoopControl(),
        )
        if resume and has_journal:
            self._save_checkpoint(run)
            self._checkpoint_journal.flush()
        return run

    def _validate_resume(
        self, state, task, settings, *, allow_repaired_implementation=False
    ):
        """在恢复组件前统一核对运行身份，拒绝混用合同或资源。"""
        if state["policy_hash"] != self.policy.policy_hash:
            raise ValueError("policy changed: cannot resume rollout")
        previous_settings = dict(state.get("runner_settings") or {})
        current_settings = dict(settings)
        counters = state["environment"]["counters"]
        repair_from = getattr(self, "resume_repair_from", None)
        if repair_from and not allow_repaired_implementation:
            if previous_settings.get("implementation_hash") != repair_from:
                raise ValueError("resume repair source implementation differs")
            allow_repaired_implementation = True
        # 已终止的执行故障允许加载修复源码；模型、配置、数据和预算仍须完全一致。
        if allow_repaired_implementation or (
            counters["done"] and counters["reason"] in {"policy_error", "tool_error"}
        ):
            previous_settings.pop("implementation_hash", None)
            current_settings.pop("implementation_hash", None)
        if previous_settings != current_settings:
            raise ValueError("resume changes context or memory settings")
        if state["environment"]["task"] != task.model_dump():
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
        initial_decisions, observation = (
            run.initial_decisions,
            run.observation,
        )
        recovery = run.loop_control.route(env.visible_until, task.budgets)
        if recovery:
            next_case = self.builder.scheduler.select(
                memory, env.visible_until, excluded=run.loop_control.yielded_cases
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
                    if result.status == "ok":
                        wake = (
                            {} if self.ablations["disable_memory"] else memory.wake(env)
                        )
                        memory.maintain_lifecycle(
                            env.visible_until, **(self.memory_lifecycle or {})
                        )
                    if result.status != "ok" and not env.done:
                        env.stop(
                            "tool_error"
                            if result.status == "tool_error"
                            else "recovery_error"
                        )
                    if result.status == "ok":
                        run.meter.close_window(env.previous_window_finished_monotonic)
                        if observation.get("window") is not None:
                            run.meter.window_started = env.window_started_monotonic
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
            self._save_checkpoint(run)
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
            env.input_tokens += policy_meta.get("input_tokens", 0)
            self._record_model_response(recorder, output, parent)
            if env.input_tokens >= task.budgets.max_input_tokens:
                env.stop("token_budget", "token")
                raise ValueError("input token budget exceeded")
            stage = "validation"
            if response.get("schema_version") != "5":
                from env.tools.feedback import PublicValidationError

                raise PublicValidationError(
                    "decision_schema_version: model output must use interface 5"
                )
            decision = self.validator.validate(response, context, memory, env)
            phase_prefix = env.observe()["visible_until_exclusive"]
            if decision.focus_case_id in run.loop_control.yielded_cases:
                from env.tools.feedback import PublicValidationError

                raise PublicValidationError(
                    "This case yielded for the current window. Work on the selected case; "
                    "its evidence and unresolved questions are retained for a later window."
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
                    "resolved_decision": decision.model_dump(),
                    "harness_inputs": {
                        "decision_number": env.decisions,
                        "tool_limits": env.task.tool_limits,
                    },
                    "provisional": (
                        memory.provisional_snapshots[-1]
                        if decision.memory_ops
                        else None
                    ),
                },
                parent,
            )
            stage = "tool"
            observation = env.step(
                decision.next_action, memory_committed=bool(decision.memory_ops)
            )
            result = env.last_result
            if result.status == "ok":
                run.loop_control.record_success(decision, phase_prefix)
            elif result.status in {"invalid", "not_ready"}:
                run.loop_control.record_rejection(decision.focus_case_id, phase_prefix)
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
                    context.get("focus_case_id"), env.visible_until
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
        env, memory, recorder = self.env, run.memory, run.recorder
        if result:
            recorder.append("tool", result.model_dump(), parent)
            memory.ingest(env)
            if result.tool_name == "advance_time" and result.status == "ok":
                wake = {} if self.ablations["disable_memory"] else memory.wake(env)
                memory.maintain_lifecycle(
                    env.visible_until, **(self.memory_lifecycle or {})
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

    @timed("checkpoint.agent_total")
    def _save_checkpoint(self, run):
        env, memory, recorder = self.env, run.memory, run.recorder
        settings, initial_decisions = run.settings, run.initial_decisions
        state = {
            "policy_hash": self.policy.policy_hash,
            "runner_settings": settings,
            "loop_control": run.loop_control.snapshot(),
            "ablations": self.ablations,
            "trace_sequence": recorder.sequence,
            "environment": env.snapshot(),
            "memory": memory.snapshot(),
            "visible_until_exclusive": env.visible_until,
            "initial_decisions": initial_decisions,
            "policy_state": self.policy.snapshot(),
        }
        if getattr(env, "async_checkpoints", False):
            from apt_agent.checkpoint_journal import CheckpointJournal

            if self._checkpoint_journal is None:
                self._checkpoint_journal = CheckpointJournal(
                    self.output, env.checkpoint_ready, retain=self.retain_checkpoints
                )
            self._checkpoint_journal.submit(state, recorder.previous)
            return
        recorder.write("state/checkpoint.json", state)
        if self.retain_checkpoints:
            recorder.write("state/checkpoints/" + digest(state)[7:] + ".json", state)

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
        if self._checkpoint_journal is not None:
            self._checkpoint_journal.flush()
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
            if kind == "llm":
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
