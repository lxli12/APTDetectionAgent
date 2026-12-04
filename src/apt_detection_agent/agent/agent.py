"""调查 Agent：按观察、决策、记忆提交、工具执行顺序推进并保存恢复状态。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from urllib.error import HTTPError

from apt_detection_agent.agent.context import ContextBudgetExceeded
from apt_detection_agent.agent.logging import format_generation_usage, format_tool_name
from apt_detection_agent.agent.interface import Environment, Memory, MemoryFactory, StepResult
from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES
from apt_detection_agent.agent.policy import Model
from apt_detection_agent.agent.runner import LoopControl
from apt_detection_agent.agent.trace import CHECKPOINT_SCHEMA_VERSION, detector_resources, durations, load_checkpoint, public_window, tool_use_report, window_report
from apt_detection_agent.environment.event_store import EventRecorder
from apt_detection_agent.agent.tool_route import route_specs
from apt_detection_agent.environment.tools.registry import ToolRegistry
from apt_detection_agent.utils.configuration import MethodPaths, ResumeStateMismatch, ablation_settings, summary_target_tokens
from apt_detection_agent.environment.tools.feedback import is_contract_error, public_validation_error, generation_error
from apt_detection_agent.environment.tools.interface import ToolCall
from apt_detection_agent.environment.windows import task_inputs
from apt_detection_agent.utils.runtime import ResourceMeter, timed
from apt_detection_agent.utils.storage import canonical, digest, durable_json, utc_time

logger = logging.getLogger("apt_detection_agent.agent")


@dataclass
class RunState:
    """一次运行的依赖引用与最新观察；领域状态仍由 MemoryController 管理。"""

    memory: Memory
    recorder: EventRecorder
    meter: ResourceMeter
    settings: dict
    initial_decisions: int
    initial_counters: dict
    observation: dict
    resumed: bool
    windows: dict = field(default_factory=dict)
    reported_windows: dict = field(default_factory=dict)
    window_segment_started: float | None = None
    compaction_seconds: float = 0.0
    loop_control: LoopControl = field(default_factory=LoopControl)
    source_checkpoint: str | None = None


class APTDetectionAgent:
    """模型轨迹生成、策略测试和强化学习共用的调查执行循环。"""

    def __init__(
        self,
        env: Environment,
        policy: Model,
        output,
        context_builder,
        memory_factory: MemoryFactory,
        validator,
        ablations=None,
        memory_config=None,
        model_name=None,
    ):
        """注入环境、策略、上下文、记忆和校验组件，固定运行选项。"""
        self.env, self.policy, self.output = env, policy, Path(output)
        self.paths = MethodPaths(Path(output), "agent")
        self.memory_factory = memory_factory
        self.validator = validator
        self.memory_config = memory_config or {}
        self.model_name = model_name or getattr(policy, "model", type(policy).__name__)
        self.state = None
        self._recorder = None
        self.task = None
        self.builder = context_builder
        self.execution_devices = None
        self.ablations = ablation_settings(ablations if ablations is not None else self.builder.ablations)
        self.builder.ablations = self.ablations

    def reset(self, task, *, resume=False, source_checkpoint=None):
        """初始化或恢复一次 Episode；不执行模型决策。"""
        if self.state is not None:
            raise RuntimeError("agent already initialized; create a new instance for another episode")
        self.task = task
        logger.info("正在准备调查：%s", task.run_id)
        self.state = self._initialize_run(task, resume, source_checkpoint)
        logger.info(
            "调查%s：%s；数据集=%s；模型=%s；窗口从 %s 开始",
            "恢复" if resume else "启动",
            task.run_id,
            task.partition,
            self.model_name,
            task.start_window,
        )
        execution = self.env.detectors.concurrency_profile
        logger.info("检测器=%s；并行数=%s；输出=%s", ", ".join(execution["order"]), execution["workers"], self.output)
        if not self.env.done:
            self._print_window_start(self.state)
        return self.state.observation

    def step(self) -> StepResult:
        """执行一次联合决策，返回公开观察及结构化终止状态。"""
        if self.state is None:
            raise RuntimeError("reset must precede step")
        if not self.env.done:
            self._step(self.task, self.state)
        observation = self.env.observe()
        return StepResult(observation=observation, done=self.env.done, reason=observation.get("termination_reason") or self.env.reason)

    def finish(self):
        """结束调查并汇总最终报告及资源用量。"""
        if self.state is None or not self.env.done:
            raise RuntimeError("finish requires a terminated episode")
        return self._finish_run(self.task, self.state)

    def close(self):
        """依次关闭事件记录、策略和环境资源。"""
        try:
            if self.state is not None:
                self.state.memory.close()
            if self._recorder is not None:
                self._recorder.close()
        finally:
            try:
                try:
                    if getattr(self.env, "tool_route", None):
                        self.env.tool_route.close()
                finally:
                    self.policy.close()
            finally:
                self.env.close()

    def _initialize_run(self, task, resume, source_checkpoint):
        """按新运行、原地恢复或独立续跑装配状态，并绑定记忆读取接口。"""
        source_checkpoint = str(Path(source_checkpoint).resolve()) if source_checkpoint else None
        checkpoint = self.paths.runtime / "checkpoint.json"
        if resume and not checkpoint.is_file():
            raise FileNotFoundError("resume requires an existing checkpoint.json")
        if resume and source_checkpoint:
            raise ValueError("choose resume or source_checkpoint, not both")
        if not resume and any((self.paths.traces / name).exists() for name in ("calls", "trace.json")):
            raise ValueError("run output exists; use resume")
        memory = self.memory_factory(task.run_id, task.partition)
        settings = {
            "context_budget": self.builder.token_budget,
            "compaction": self.builder.compaction_identity,
            "model_context": self.builder.model_context,
            "memory": self.memory_config,
            "memory_contract": memory.capabilities(),
            "memory_implementation": type(memory).__module__ + "." + type(memory).__qualname__,
            "mini_agent": self.env.tool_route.config if getattr(self.env, "tool_route", None) else None,
        }
        try:
            state = load_checkpoint(checkpoint) if resume else None
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ResumeStateMismatch("checkpoint is unreadable") from error
        if resume:
            logger.info("检查点读取完成；正在核对冻结调查设置")
            try:
                self._validate_resume(state, task, settings)
            except (KeyError, TypeError) as error:
                raise ResumeStateMismatch("checkpoint fields are incomplete") from error
        meter = ResourceMeter()
        env = self.env
        env.configure_storage(Path(self.output) / "runtime/environment/windows")
        observation = env.reset(task, defer_window=bool(resume or source_checkpoint))
        meter.window_started = env.window_started_monotonic
        env.configure_investigation(self.ablations)
        recover_sequence = state["trace_sequence"] if resume else None
        recorder = EventRecorder(
            self.paths.traces,
            task.run_id,
            {**task.resource_hashes, "policy": self.policy.policy_ref, "ablations": digest(self.ablations)},
            recover_sequence,
            model_name=self.model_name,
            model_context=self.builder.model_context,
            episode_id=task.episode_id or f"{task.partition}/windows/{task.start_window:06d}+{task.window_count or 'all'}",
        )
        self._recorder = recorder
        if resume:
            logger.info("正在恢复检测器与环境状态")
            try:
                env.restore(state["environment"], retry_execution_error=True)
                logger.info("环境状态恢复完成；正在恢复调查记忆")
                memory.restore(state["memory"])
                logger.info("调查记忆恢复完成；正在恢复策略随机状态与调查进度")
            except (ValueError, KeyError, TypeError, FileNotFoundError, EOFError) as error:
                raise ResumeStateMismatch("saved environment or memory cannot be restored") from error
            observation = env.observe()
            if recorder.sequence != state["trace_sequence"]:
                raise ResumeStateMismatch("uncommitted trace tail requires explicit recovery")
        elif recorder.sequence:
            raise ValueError("run output exists; use resume")
        initial_decisions = 0
        if source_checkpoint and not resume:
            state = load_checkpoint(source_checkpoint)
            if state["ablations"] != self.ablations:
                raise ResumeStateMismatch("STATE_CONFLICT: source checkpoint uses different ablations; start a new investigation or use a checkpoint with the same components.")
            if state["window_index"] != task.start_window:
                raise ValueError("checkpoint must precede the requested start window")
            observation = env.start_from_snapshot(state["environment"], task)
            prior = copy.deepcopy(state["memory"])
            prior["run_id"] = task.run_id
            prior["provisional_snapshots"] = []
            memory.restore(prior)
            initial_decisions = env.decisions
            recorder.set_window(env.replay.sequence, env.manifest)
            recorder.append(
                "initial_state",
                {
                    "source_checkpoint": str(Path(source_checkpoint).resolve()),
                    "source_window": state["window_index"],
                    "memory": memory.snapshot(),
                    "visible_until_exclusive": env.visible_until,
                    "initial_policy_decisions": initial_decisions,
                    "initial_incidents": [
                        case["provisional_malicious_nodes"]
                        for case in memory.cases.values()
                        if case["provisional_malicious_nodes"] and case["status"] not in CLOSED_CASE_STATUSES
                    ],
                },
            )
        elif resume:
            initial_decisions = state["initial_decisions"]
        else:
            if task.start_window != 1:
                raise ValueError("starting after window 1 requires its saved checkpoint")
            recorder.set_window(env.replay.sequence, env.manifest)
        env.configure_investigation(
            self.ablations, lambda arguments: memory.read_memory(arguments, task.tool_limits["read_memory"]["memory_entries_per_page"])
        )
        if getattr(env, "tool_route", None):
            env.registry = ToolRegistry(route_specs(env.registry.specs.values()), env.registry.executors)
            route_state = state.get("tool_route") if state else None
            if route_state and not resume:
                route_state = {**route_state, "trace_sequence": None, "sequence": 0, "policy_state": None}
            env.tool_route.start(task, route_state)
        self.policy.reset(task)
        if resume:
            self.policy.restore(state["policy_state"], recorder.read())
            recorder.set_window(env.replay.sequence, env.manifest)
        run = RunState(
            memory=memory,
            recorder=recorder,
            meter=meter,
            settings=settings,
            initial_decisions=initial_decisions,
            initial_counters=(state["initial_counters"] if resume else copy.deepcopy(env.snapshot(include_components=False)["counters"])),
            observation=observation,
            resumed=resume,
            source_checkpoint=(state.get("source_checkpoint") if resume else source_checkpoint),
            loop_control=(LoopControl(**state["loop_control"]) if resume else LoopControl()),
        )
        run.windows = state.get("window_timings", {}) if resume else {}
        run.window_segment_started = time.perf_counter() if resume or source_checkpoint else env.window_started_monotonic
        durable_json(self.paths.predictions / "alerts.json", list(memory.alerts.values()))
        if resume:
            run.reported_windows = window_report(run.windows)
            durable_json(self.paths.results / "window_timings.json", run.reported_windows)
        if not resume:
            self._save_checkpoint(run, window_start=True)
        if env.pending_advance:
            self._open_next_window(run)
        return run

    def _validate_resume(self, state, task, settings):
        """恢复时核对任务、模型和状态合同，不限制源码修复。"""
        if state["policy_ref"] != self.policy.policy_ref:
            raise ResumeStateMismatch("policy changed: cannot resume rollout")
        previous_settings = state["runner_settings"]
        current_settings = settings
        if previous_settings != current_settings:
            raise ResumeStateMismatch("resume changes context or memory settings")
        if task_inputs(state["environment"]["task"]) != task_inputs(task.model_dump()):
            raise ResumeStateMismatch("resume task mismatch")
        if state.get("ablations") != self.ablations:
            raise ResumeStateMismatch("resume changes ablations")

    @staticmethod
    def _record_model_response(recorder, output, parent):
        """保存模型原始输出、解析结果、用量和 token 轨迹。"""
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

    def _step(self, task, run):
        """路由窗口控制，依次构建上下文、生成、校验、提交记忆并执行工具。"""
        env, memory, recorder = self.env, run.memory, run.recorder
        observation = run.observation
        run.loop_control.route(env.visible_until)
        observation = {**observation, "loop_control": run.loop_control.observation(task.budgets)}
        started = time.perf_counter()
        compaction_before = run.compaction_seconds
        try:
            context = self.builder.build(observation, memory, env.registry, result_presenter=env.present_result, allow_paging=True)
        except ContextBudgetExceeded as exceeded:
            failure = str(exceeded)
            before_tokens = exceeded.serialized_token_count
            while self._summarize_context(run):
                try:
                    context = self.builder.build(observation, memory, env.registry, result_presenter=env.present_result, allow_paging=True)
                    self._record_compaction_effect(run, before_tokens, context["serialized_token_count"])
                    break
                except ContextBudgetExceeded as exceeded:
                    self._record_compaction_effect(run, before_tokens, exceeded.serialized_token_count)
                    before_tokens = exceeded.serialized_token_count
                    failure = str(exceeded)
                    continue
            else:
                if env.done:
                    return
                logger.error("%s", failure)
                recorder.append("context_budget_exceeded", {"detail": failure})
                self._save_checkpoint(run)
                env.stop("context_budget", "token")
                return
        if (
            not self.ablations["no_history_compaction"] and not self.ablations["no_action_history"]
            and self._history_needs_compaction(context)
        ):
            while self._summarize_context(run):
                before_sections = self._section_sizes(context)
                before_tokens = context["serialized_token_count"]
                try:
                    context = self.builder.build(observation, memory, env.registry, result_presenter=env.present_result, allow_paging=True)
                except ContextBudgetExceeded as exceeded:
                    self._record_compaction_effect(run, before_tokens, exceeded.serialized_token_count)
                    logger.error("%s", exceeded)
                    recorder.append("context_budget_exceeded", {"detail": str(exceeded)})
                    self._save_checkpoint(run)
                    env.stop("context_budget", "token")
                    return
                self._record_compaction_effect(run, before_tokens, context["serialized_token_count"], before_sections, self._section_sizes(context))
                if context["serialized_token_count"] <= self.builder.token_budget * self.builder.compaction["target_ratio"]:
                    break
                if context["serialized_token_count"] >= before_tokens:
                    logger.info("本次摘要未缩短输入，不连续重复压缩；原始记录保留")
                    break
        if env.done:
            return
        context_seconds = time.perf_counter() - started - (run.compaction_seconds - compaction_before)
        env.invocation()
        parent = recorder.append(
            "decision_start", {"context": context, "step_index": env.decisions - run.initial_decisions, "memory_version": memory.version}
        )
        response = None
        decision = None
        policy_meta = {}
        result = None
        memory_changes = []
        alert_offset = len(memory.alert_history)
        stage = "policy"
        policy_started = time.perf_counter()
        policy_seconds = None
        try:
            logger.info("窗口%s｜决策%s｜等待模型输出", env.replay.sequence, env.decisions - run.initial_decisions)
            try:
                output = self.policy.act(context)
            except KeyboardInterrupt as exc:
                recorder.append("decision_interrupted", {"stage": "policy", "partial_response": getattr(exc, "partial_response", None)}, parent)
                raise
            memory.record_display({**context["display_receipt"], "context_path": str(recorder.active_path.resolve())})
            env.record_display(context["display_receipt"]["environment"])
            policy_seconds = time.perf_counter() - policy_started
            response = output.decision
            policy_meta = output.usage
            self._record_model_response(recorder, output, parent)
            charged_input = policy_meta.get("input_tokens")
            env.record_input_tokens(context["serialized_token_count"] if charged_input is None else charged_input)
            stage = "validation"
            decision = self.validator.validate(response, context, memory, env)
            # 校验和事务预演均成功后，先提交记忆，再执行同名工具或其他读取动作。
            stage = "memory"
            memory_changes = self._commit_memory(run, decision, context, parent)
            stage = "tool"
            observation = env.step(decision.action, memory_committed=bool(decision.memory_ops))
            result = env.last_result
            if result.status == "ok":
                selection = result.payload.get("selection", {})
                if selection.get("selection_complete") is False and selection.get("feedback"):
                    run.loop_control.record_rejection()
                else:
                    run.loop_control.record_success()
            elif result.status in {"invalid", "not_ready"}:
                run.loop_control.record_rejection()
            if result.status == "tool_error":
                env.stop("tool_error")
            if decision.focus_case_id and result.status == "ok":
                memory.set_focus(decision.focus_case_id, env.visible_until)
                if decision.action.tool_name == "read_memory" and decision.action.arguments.get("operation") == "task":
                    memory.select_task(decision.action.arguments["task_id"], env.visible_until)
        except Exception as exc:
            if stage == "validation" and is_contract_error(exc):
                intended = response.get("action") if isinstance(response, dict) else None
                error = public_validation_error(exc)
                observation = env.reject(intended, error)
                run.loop_control.record_rejection()
                result = env.last_result
                recorder.append("validation_error", {"error_type": type(exc).__name__, "error": public_validation_error(exc)}, parent)
            else:
                if stage == "policy" and self.policy.last_raw_response is not None:
                    recorder.append(
                        "model_response_error", {"raw_response": self.policy.last_raw_response, "error_type": type(exc).__name__}, parent
                    )
                logger.exception("Episode stopped in %s", stage)
                # 首错误先落入轨迹，停止RPC失败时不能丢失原始故障。
                recorder.append(
                    "execution_error",
                    {
                        "stage": stage,
                        "error_type": type(exc).__name__,
                        **(
                            {"http_status": exc.code}
                            if isinstance(exc, HTTPError) and isinstance(exc.code, int) and 100 <= exc.code <= 599
                            else {}
                        ),
                    },
                    parent,
                )
                observation = self._error_observation("policy_error" if stage == "policy" else "runtime_error", exc)
        if policy_seconds is None:
            policy_seconds = time.perf_counter() - policy_started
        alert_versions = memory.alert_history[alert_offset:]
        if result and result.status == "ok" and alert_versions:
            result.payload["alert_changes"] = [{key: row[key] for key in ("alert_id", "case_id", "version")} for row in alert_versions]
        self._ingest_result(run, result, parent)
        memory.record_query(
            decision,
            result,
            context,
            env.observe()["visible_until_exclusive"],
            requested=response,
            result_ref=recorder.result_reference(result.status == "invalid" and not result.feedback["tool_executed"]) if result else None,
            memory_changes=memory_changes,
        )
        self._complete_step(
            run, decision, response, result, parent, policy_meta, started, context_seconds, policy_seconds,
            run.compaction_seconds - compaction_before, alert_versions,
        )

    def _history_needs_compaction(self, context):
        """材料分页完成后，只在历史使最终请求跨过软阈值时启动主动摘要。"""
        trigger = self.builder.token_budget * self.builder.compaction["trigger_ratio"]
        if context["serialized_token_count"] < trigger:
            return False
        messages = list(context["messages"])
        body = json.loads(messages[-1]["content"])
        body["history"] = {"summaries": [], "recent_decisions": []}
        messages[-1] = {**messages[-1], "content": json.dumps(body, ensure_ascii=False, separators=(",", ":"))}
        if self.builder.message_counter:
            without_history = self.builder.message_counter(messages, tools=context["tools"])
        else:
            without_history = self.builder.count(canonical({"messages": messages, "tools": context["tools"]}))
        return without_history < trigger

    def _section_sizes(self, context):
        """仅在发生压缩时测量已序列化输入区段，区段估计不含消息包装。"""
        body = json.loads(context["messages"][-1]["content"])
        history = body.get("history", {})
        parts = {"actions": history.get("recent_decisions"), "summaries": history.get("summaries"),
                 "investigation": body.get("investigation"), "observation": body.get("observation")}
        sections = {key: self.builder.count(json.dumps(value, ensure_ascii=False, separators=(",", ":"))) for key, value in parts.items()}
        displayed = context["display_receipt"]["records"]
        members = {(record_id, field, member) for record_id, card in displayed.items()
                   for field in ("edge_ids", "node_uuids") for member in card[field]}
        return sections, members

    def _record_compaction_effect(self, run, before_tokens, after_tokens, before_sections=None, after_sections=None):
        """复用已有输入计数，保存并展示历史压缩后的上下文实际变化。"""
        released = before_tokens - after_tokens
        effect = {"before_tokens": before_tokens, "after_tokens": after_tokens, "released_tokens": released}
        if before_sections is not None and after_sections is not None:
            effect.update(before_sections=before_sections[0], after_sections=after_sections[0],
                          newly_displayed_members=len(after_sections[1] - before_sections[1]))
        run.recorder.append("context_compaction_effect", effect)
        logger.info(
            "窗口%s｜压缩后重建调查上下文｜输入 token=%s → %s｜变化=%+d",
            self.env.replay.sequence, before_tokens, after_tokens, -released,
        )

    def _summarize_context(self, run):
        """调用模型摘要连续历史，原动作、反馈和正式记忆均不覆盖。"""
        if self.ablations["no_history_compaction"] or self.ablations["no_action_history"]:
            return False
        memory = run.memory
        state = memory.summaries.setdefault("history", {"count": 0, "segments": [], "calls": 0})
        prepared = self.builder.build_compaction(
            {**run.observation, "loop_control": run.loop_control.observation(self.task.budgets)},
            memory,
            self.env.registry,
            result_presenter=self.env.present_result,
        )
        if prepared is None:
            return False
        context, end, first_index = prepared
        first = context["body"]["scope"]["first_decision_id"]
        last = context["body"]["scope"]["last_decision_id"]
        provenance = {
            "first_decision_id": first,
            "last_decision_id": last,
            "start_index": first_index,
            "window_start": None,
        }
        for attempt in range(self.builder.compaction["retry_limit"] + 1):
            state["calls"] += 1
            provenance["summary_id"] = f"SUMMARY-{state['calls']:06}"
            provenance["call_type"] = "summary"
            if context["serialized_token_count"] > context["token_budget"]:
                return False
            started = time.perf_counter()
            logger.info(
                "窗口%s｜正在压缩历史｜摘要=%s｜尝试=%s｜摘要请求输入 token=%s",
                self.env.replay.sequence, provenance["summary_id"], attempt + 1, context["serialized_token_count"],
            )
            try:
                output = self.policy.act(context)
            except Exception as exc:
                elapsed = time.perf_counter() - started
                run.compaction_seconds += elapsed
                run.recorder.append(
                    "context_compaction",
                    {
                        **provenance,
                        "context": context,
                        "accepted": False,
                        "response": None,
                        "error": str(exc),
                        "raw_response": getattr(self.policy, "last_raw_response", None),
                        "policy_seconds": elapsed,
                    },
                )
                logger.warning("历史摘要请求失败，保留已验证状态：%s", exc)
                return False
            elapsed = time.perf_counter() - started
            run.compaction_seconds += elapsed
            response = output.decision
            accepted = (
                isinstance(response, dict)
                and set(response) == {"summary"}
                and isinstance(response["summary"], str)
                and self.builder.count(response["summary"]) <= self.builder.compaction["max_summary_tokens"]
            )
            previous = memory.summaries.get("history", {}).get("segments", [])
            if accepted and end == first_index and not context["body"]["scope"].get("next_action_offset") and self.builder.count(response["summary"]) >= sum(self.builder.count(row["text"]) for row in previous):
                accepted = False
                error = "LENGTH_LIMIT: recompressing 'previous_summary' must reduce its token count, remove repetition and preserve unresolved work."
            elif accepted:
                error = None
            elif isinstance(response, dict) and set(response) == {"summary"} and isinstance(response["summary"], str):
                target = summary_target_tokens(self.builder.compaction)
                error = f"LENGTH_LIMIT: summary contains {self.builder.count(response['summary'])} tokens, exceeding {self.builder.compaction['max_summary_tokens']}; shorten the supplied summary to about {target} tokens."
            else:
                error = generation_error(response) or 'FORMAT_ERROR: expected exactly {"summary":"..."}; return one complete JSON object.'
            run.recorder.append(
                "context_compaction",
                {
                    **provenance,
                    "context": context,
                    "accepted": accepted,
                    "response": response,
                    "error": error,
                    "raw_response": output.raw_response,
                    "usage": output.usage,
                    "provider_metadata": output.provider_metadata,
                    "token_trace": output.token_trace,
                    "policy_seconds": elapsed,
                },
            )
            usage = format_generation_usage(output.usage)
            logger.info(
                "窗口%s｜历史压缩%s｜摘要=%s｜耗时=%.2f秒%s",
                self.env.replay.sequence,
                "通过" if accepted else "未通过",
                provenance["summary_id"],
                elapsed,
                "｜" + usage if usage else "",
            )
            if accepted:
                memory.save_summary({**provenance, "scope": context["body"]["scope"], "text": response["summary"]}, end)
                return True
            if attempt < self.builder.compaction["retry_limit"]:
                context = self.builder.compaction_retry(context, error, response)
        logger.warning("历史压缩连续%d次未产生可用摘要；保留原始历史，由实际输入容量决定能否继续", self.builder.compaction["retry_limit"] + 1)
        return False

    def _error_observation(self, reason, original):
        """尝试保存终止状态；清理失败时保留原始异常，不伪造检查点。"""
        try:
            if not self.env.done:
                self.env.stop(reason)
            return self.env.observe()
        except Exception as cleanup:
            logger.exception("Episode error cleanup failed")
            raise original from cleanup

    def _complete_step(self, run, decision, response, result, parent, policy_meta, started, context_seconds, policy_seconds, compaction_seconds, alert_versions=()):
        """记录本次决策统计、窗口耗时和持久检查点。"""
        env, memory, recorder, meter = self.env, run.memory, run.recorder, run.meter
        record = {
            "context_ref": parent,
            "requested_decision": response,
            "decision": decision.model_dump() if decision else response,
            "result": result.model_dump() if result else None,
            "memory_version": memory.version,
            "usage": policy_meta,
            "elapsed_seconds": time.perf_counter() - started,
            "context_seconds": context_seconds,
            "policy_seconds": policy_seconds,
            "compaction_seconds": compaction_seconds,
        }
        meter.decision(record["elapsed_seconds"], policy_meta)
        recorder.append("decision_end", record, parent)
        if result and result.status == "tool_error":
            logger.error("Tool execution failed: %s %s", result.tool_name, result.error)

        usage = format_generation_usage(policy_meta)
        logger.info(
            "窗口%s/%s｜决策%s｜工具=%s｜结果=%s｜耗时=%.2f秒%s",
            env.replay.sequence,
            len(env.replay.windows),
            env.decisions - run.initial_decisions,
            format_tool_name(result.tool_name if result else "未执行", decision.action.arguments if decision else {}),
            result.status if result else env.reason,
            record["elapsed_seconds"],
            "｜" + usage if usage else "",
        )
        if decision and result and result.status == "ok" and decision.focus_case_id:
            case = run.memory.cases.get(decision.focus_case_id)
            if case and (decision.memory_ops or result.tool_name in {"manage_case", "update_investigation", "manage_alert"}):
                logger.info("案件%s｜状态=%s｜问题=%s", case["case_id"], case["status"], case["question"])
        if result and result.status == "invalid":
            logger.warning("动作被拒绝：%s", result.error)
        run.observation = env.observe()
        self._save_checkpoint(run)
        if alert_versions:
            durable_json(self.paths.predictions / "alerts.json", list(memory.alerts.values()))
            for row in alert_versions:
                operation = "撤回" if row["status"] == "retracted" else "发布" if row["version"] == 1 else "修订"
                logger.info("⚠️ %s告警｜窗口%s｜告警=%s｜案件=%s｜版本=%s｜状态=%s｜恶意节点=%s",
                            operation, env.replay.sequence, row["alert_id"], row["case_id"], row["version"], row["status"], len(row["nodes"]))
        if result and result.tool_name == "advance_time" and result.status == "ok":
            self._open_next_window(run)

    def _commit_memory(self, run, decision, context, parent):
        """提交已预演的事务并记录本轮记忆变更及其调用依据。"""
        if not decision.memory_ops:
            return []
        memory, recorder, env = run.memory, run.recorder, self.env
        prior = memory.version
        before = {name: copy.deepcopy(getattr(memory, name)) for name in ("notes", "tasks", "alerts")}
        memory.transaction(
            decision.memory_ops, env, set(context["included_record_ids"]), decision.decision_id, env.decisions - run.initial_decisions
        )
        recorder.append(
            "memory_transaction",
            {
                "before": prior,
                "after": memory.version,
                "operations": [o.model_dump() for o in decision.memory_ops],
                "resolved_decision": decision.model_dump(),
                "harness_inputs": {"decision_number": env.decisions},
                "provisional": memory.provisional_snapshots[-1],
            },
            parent,
        )

        return [
            {"kind": name, "record_id": key, "case_id": value["case_id"], **({"state": value["state"]} if "state" in value else {})}
            for name, prior_records in before.items()
            for key, value in getattr(memory, name).items()
            if prior_records.get(key) != value
        ]

    def _ingest_result(self, run, result, parent):
        """单独记录决策拒绝，或持久化真实工具结果并接入记忆。"""
        env, memory, recorder = self.env, run.memory, run.recorder
        if result:
            if result.status == "invalid" and not result.feedback["tool_executed"]:
                recorder.append("decision_rejection", result.model_dump(), parent)
                return
            recorder.append("tool", result.model_dump(), parent)
            memory.ingest(env)
            recorder.append(
                "cards",
                {
                    "evidence": [env.evidence[x].model_dump() for x in result.evidence_card_ids],
                    "anomalies": [env.anomalies[x].model_dump() for x in result.anomaly_card_ids],
                },
                parent,
            )

    @timed("checkpoint.agent_total")
    def _save_checkpoint(self, run, *, window_start=False):
        """保存最新恢复位置；每个窗口另存调查开始前的检查点。"""
        env, memory, recorder = self.env, run.memory, run.recorder
        settings, initial_decisions = run.settings, run.initial_decisions
        state = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "policy_ref": self.policy.policy_ref,
            "model_name": self.model_name,
            "source_checkpoint": run.source_checkpoint,
            "runner_settings": settings,
            "ablations": self.ablations,
            "trace_sequence": recorder.sequence,
            "run_root": str(self.output.resolve()),
            "window_index": env.replay.sequence,
            "phase": "window_start" if window_start else "window_completed" if env.pending_advance else "decision_completed",
            "initial_counters": run.initial_counters,
            "environment": env.snapshot(),
            "memory": memory.snapshot(),
            "visible_until_exclusive": env.visible_until,
            "initial_decisions": initial_decisions,
            "policy_state": self.policy.snapshot(),
            "loop_control": run.loop_control.snapshot(),
            "tool_route": self.env.tool_route.snapshot() if getattr(self.env, "tool_route", None) else None,
        }

        window_id = str(env.replay.sequence)
        if env.manifest:
            row = run.windows.setdefault(window_id, {
                "window_id": env.replay.sequence, "window_start_ns": env.manifest["window_start"],
                "window_end_ns": env.manifest["window_end"], "agent_seconds": 0.0,
                "decision_start": env.decisions, "decisions": 0, "completed": False,
                "detector": env.detector_window_timings[-1],
            })
            now = time.perf_counter()
            if run.window_segment_started is not None and not row["completed"]:
                row["agent_seconds"] += now - run.window_segment_started
            run.window_segment_started = now
            row["decisions"] = env.decisions - row["decision_start"]
            row["completed"] = row["completed"] or env.pending_advance
        state["window_timings"] = run.windows
        if window_start:
            # win-000010 是第 10 窗开始调查前的状态；从 10 跑 1 窗只处理第 10 窗。
            durable_json(self.paths.runtime / "checkpoints" / f"win-{env.replay.sequence:06d}.json", state)
        durable_json(self.paths.runtime / "checkpoint.json", state)
        if env.manifest:
            run.reported_windows[window_id] = public_window(row)
        durable_json(self.paths.results / "window_timings.json", run.reported_windows)

    def _open_next_window(self, run):
        """已提交调查之后开放新窗口；失败保留刚完成的 Agent 提交。"""
        env, memory = self.env, run.memory
        if self.task.window_count is not None and env.replay.sequence >= (self.task.start_window + self.task.window_count - 1):
            env.stop("window_range_complete")
            run.observation = env.observe()
            self._save_checkpoint(run)
            return
        run.observation = env.open_next_window()
        run.meter.close_window(env.previous_window_finished_monotonic)
        if not env.done:
            run.window_segment_started = env.window_started_monotonic
            run.meter.window_started = env.window_started_monotonic
            memory.ingest(env)
            wake = {} if self.ablations["no_event_wakeup"] else memory.wake(env)
            run.recorder.set_window(env.replay.sequence, env.manifest)
            run.recorder.append("window_opened", {"window": run.observation.get("window"), "wake": wake})
            self._save_checkpoint(run, window_start=True)
            self._print_window_start(run)

    def _print_window_start(self, run):
        """在调查开始时展示当前数据窗口的事件时间范围，区别于日志实际时间。"""
        window = run.observation["window"]
        logger.info(
            "窗口%s/%s｜开始调查｜事件时间范围 [%s, %s)",
            self.env.replay.sequence,
            len(self.env.replay.windows),
            datetime.fromtimestamp(window["window_start"] / 1e9, timezone.utc).isoformat(),
            datetime.fromtimestamp(window["window_end"] / 1e9, timezone.utc).isoformat(),
        )

    def _build_reports(self, task, run, events):
        """从已提交事件与最终状态汇总调查输出和实际资源用量。"""
        env, memory, meter = self.env, run.memory, run.meter
        investigation = {"cases": memory.cases, "alerts": memory.active_alerts(), "alert_history": memory.alert_history}
        summary = {
            "task": task.model_dump(),
            "model_name": self.model_name,
            "source_checkpoint": getattr(run, "source_checkpoint", None),
            "policy_ref": self.policy.policy_ref,
            "runner_settings": run.settings,
            "loop_control": run.loop_control.snapshot(),
            "ablations": self.ablations,
            "tool_registry_hash": env.registry.hash,
            "done": env.done,
            "status": (
                "failed"
                if env.reason in {"policy_error", "runtime_error", "tool_error", "summary_error"}
                else ("completed" if env.reason in {"stream_exhausted", "window_range_complete"} else "stopped")
            ),
            "termination_reason": env.reason,
            "production_data": env.production_data,
            "execution_profile": env.detector_window_timings[-1]["profile"],
            "warm_cached": env.detector_window_timings[-1]["warm_cached"],
            "hardware_profile": env.detector_window_timings[-1].get("hardware_profile", {}),
            "concurrency_profile": env.detector_window_timings[-1].get("concurrency_profile", {}),
        }
        totals = self._event_totals(events)
        meter.close_window()
        runtime = {key: value for key, value in meter.report().items()
                   if value is not None and key not in {"decision_latency_seconds", "window_latency_seconds", "active_measurement_method"}}
        runtime.update(
            active_seconds=sum(row["agent_seconds"] for row in run.windows.values()),
            active_measurement_method="checkpointed investigation intervals excluding downtime and publication waits",
            measurement_scope="current_process_segment" if run.resumed else "full_run",
            execution_profile=summary["execution_profile"],
            hardware_profile=summary["hardware_profile"],
            concurrency_profile=summary["concurrency_profile"],
        )
        state = env.snapshot()
        runtime["replayed_span_seconds"] = sum(row["window_end_ns"] - row["window_start_ns"] for row in run.windows.values()) / 1e9
        if self.execution_devices is not None:
            runtime["requested_gpu_devices"] = self.execution_devices
        runtime["decisions"] = durations(totals["decision_seconds"])
        runtime["windows"] = durations([row["agent_seconds"] for row in run.windows.values() if row["completed"]])
        runtime["context_assembly"] = durations(totals["context_seconds"])
        runtime["detectors"] = detector_resources(run.windows)
        models = {}
        for role, usage in totals["models"].items():
            models[role] = {k: v for k, v in usage.items() if v is not None} if usage["calls"] else {"calls": 0}
        models["summary"]["failures"] = totals["summary_failures"]
        effects = totals["compaction_effects"]
        models["summary"]["context_increases"] = sum(e["released_tokens"] < 0 for e in effects)
        if getattr(env, "tool_route", None):
            models["mini_agent"] = {k: v for k, v in env.tool_route.resources.items() if v is not None}
        metrics = {"runtime": runtime, "models": models}
        catalog = (item["detector_id"] for item in run.observation.get("catalog", []) if item.get("ready"))
        tool_use = tool_use_report(events, env.registry, catalog)
        counters = state["counters"]
        tool_use["totals"].update(
            queries_without_retrieved_nodes_or_edges=counters["empty_queries"] - run.initial_counters.get("empty_queries", 0),
            successful_query_calls=counters["successful_queries"] - run.initial_counters.get("successful_queries", 0),
            output_bytes=counters["output_bytes"] - run.initial_counters.get("output_bytes", 0),
            memory_write_operations=totals["memory_write_operations"],
            unique_nodes_retrieved=len(env.observed_nodes), unique_edges_retrieved=len(env.observed_edges),
            released_unique_nodes=state["released_unique_nodes"], released_unique_edges=state["released_unique_edges"],
        )
        counts = tool_use["totals"]
        for field, numerator, denominator in (
            ("tool_error_rate", "tool_calls_failed_or_invalid", "tool_calls_attempted"),
            ("empty_returned_page_rate", "empty_returned_query_pages", "measured_query_pages"),
            ("node_retrieval_ratio", "unique_nodes_retrieved", "released_unique_nodes"),
            ("edge_retrieval_ratio", "unique_edges_retrieved", "released_unique_edges"),
        ):
            if counts[denominator]:
                counts[field] = counts[numerator] / counts[denominator]
        if runtime["active_seconds"]:
            runtime["effective_edges_per_second"] = counts["released_unique_edges"] / runtime["active_seconds"]
        if runtime["replayed_span_seconds"]:
            runtime["real_time_factor"] = runtime["active_seconds"] / runtime["replayed_span_seconds"]
        result = {
            "alerts": memory.active_alerts(),
            "history": memory.alert_history,
            "memory": memory.snapshot(),
            "environment": state,
            "spans": events,
        }

        return {"investigation.json": investigation, "run.json": summary, "resources.json": metrics, "tool_use.json": tool_use}, result

    def _finish_run(self, task, run):
        """记录结束状态并导出本次运行的最终报告。"""
        events = run.recorder.read()
        reports, result = self._build_reports(task, run, events)
        self.paths.predictions.mkdir(parents=True, exist_ok=True)
        (self.paths.predictions / "report.md").write_text(render_report(run.memory), encoding="utf-8")
        for name, report in reports.items():
            directory = {
                "investigation.json": self.paths.predictions,
                "run.json": self.paths.runtime,
                "resources.json": self.paths.results,
                "tool_use.json": self.paths.results,
            }[name]
            durable_json(directory / name, report)
        return result

    @staticmethod
    def _event_totals(events):
        """从事件序列累计调查与摘要生成用量及工具耗时。"""
        fields = ("input_tokens", "output_tokens", "cached_input_tokens", "thinking_seconds")
        models = {role: dict.fromkeys((*fields, "calls", "policy_seconds"), 0) for role in ("decision", "summary")}
        totals = {"models": models, "summary_failures": 0, "compaction_effects": [],
                  "memory_write_operations": 0, "decision_seconds": [], "context_seconds": []}
        for event in events:
            payload, kind = event["payload"], event["kind"]
            if kind in {"llm", "context_compaction"}:
                role = "decision" if kind == "llm" else "summary"
                model = models[role]
                model["calls"] += 1
                for key in fields:
                    value = payload.get("usage", {}).get(key)
                    model[key] = model[key] + value if model[key] is not None and value is not None else None
                if role == "summary":
                    totals["summary_failures"] += not payload["accepted"]
                    models[role]["policy_seconds"] += payload.get("policy_seconds", 0)
            elif kind == "decision_end":
                if "context_seconds" in payload:
                    totals["context_seconds"].append(payload["context_seconds"])
                if "elapsed_seconds" in payload:
                    totals["decision_seconds"].append(payload["elapsed_seconds"])
                models["decision"]["policy_seconds"] += payload.get("policy_seconds", 0)
            elif kind == "context_compaction_effect":
                totals["compaction_effects"].append(payload)
            elif kind == "memory_transaction":
                totals["memory_write_operations"] += len(payload["operations"])
        return totals


def render_report(memory):
    """从已提交案件及有效告警生成报告，不重新调用模型。"""
    sections = []
    for case in sorted(memory.cases.values(), key=lambda c: c.get("report_number", float("inf"))):
        cid = case["case_id"]
        title = f"Attack {case['report_number']}" if "report_number" in case else f"Case {cid}"
        lines = [f"# {title}", "", f"Case: {cid} — {case['status']}", "", case["question"]]
        if case.get("event_time_start") is not None:
            lines += ["", f"Investigation starts: {utc_time(case['event_time_start'])}"]
        if case.get("conclusion"):
            lines += ["", "Conclusion: " + case["conclusion"], "Sources: " + ", ".join(ref["record_id"] for ref in case["conclusion_sources"])]
        for note in memory.notes.values():
            if note["case_id"] == cid:
                lines += [
                    "",
                    f"{note['kind']} ({note['note_id']}, {note['status']}, {note['judgment']}): {note['text']}",
                    "Sources: " + ", ".join(ref["record_id"] for ref in note["sources"]),
                ]
        alerts = [a for a in memory.alerts.values() if a["case_id"] == cid and a["status"] == "active"]
        if not alerts and "report_number" in case:
            lines += ["", "No active alert; previous reporting has been withdrawn."]
        for alert in alerts:
            lines += ["", f"## Alert {alert['alert_id']}", "", alert["summary"], "", "| UUID | Role | Evidence |", "|---|---|---|"]
            for node in alert["nodes"]:
                lines.append(
                    "| "
                    + " | ".join(
                        [node["node_uuid"], node["reason"].replace("|", "\\|"), ", ".join(s["record_id"] for s in node["sources"])]
                    )
                    + " |"
                )
        for link in case.get("links", []):
            lines += ["", f"Related case {link['related_case_id']}: {link['reason']}"]
        for task in memory.tasks.values():
            if task["case_id"] != cid:
                continue
            if task["state"] in {"ready", "waiting"}:
                lines += ["", f"Open question ({task['state']}): {task['question']}"]
            elif task["state"] == "done":
                lines += ["", f"Completed task: {task['question']}", task["conclusion"], "Sources: " + ", ".join(ref["record_id"] for ref in task["sources"])]
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + "\n"
