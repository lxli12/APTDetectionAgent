"""调查 Agent：按观察、决策、记忆提交、工具执行顺序推进并保存实验产物。"""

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
from apt_detection_agent.agent.interface import Environment, Memory, MemoryFactory, StepResult
from apt_detection_agent.agent.logging import format_generation_usage, format_tool_name
from apt_detection_agent.agent.policy import Model
from apt_detection_agent.agent.reviewer_agent import ReviewerAgent
from apt_detection_agent.agent.runner import LoopControl
from apt_detection_agent.agent.tool_route import route_specs
from apt_detection_agent.agent.trace import detector_resources, durations, preparation_resources, tool_use_report, window_report, write_alert_versions
from apt_detection_agent.environment.event_store import EventRecorder
from apt_detection_agent.environment.tools.feedback import PublicValidationError, generation_error, is_contract_error, public_validation_error
from apt_detection_agent.environment.tools.registry import ToolRegistry
from apt_detection_agent.models.messages import CONTEXT_PROTOCOL, history_assistant
from apt_detection_agent.utils.configuration import MethodPaths, ablation_settings
from apt_detection_agent.utils.runtime import ResourceMeter
from apt_detection_agent.utils.storage import digest, durable_json, utc_time, canonical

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
    windows: dict = field(default_factory=dict)
    window_segment_started: float | None = None
    agent_elapsed_seconds: float = 0.0
    compaction_seconds: float = 0.0
    case_disposition_seconds: float = 0.0
    loop_control: LoopControl = field(default_factory=LoopControl)
    soft_compaction_stall: tuple | None = None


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
        reviewer_agent=None,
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
        self._logged_queries = set()
        self._logged_window = None
        self.ablations = ablation_settings(ablations if ablations is not None else self.builder.ablations)
        self.reviewer = ReviewerAgent(policy, context_builder, validator, env, config=reviewer_agent, ablations=self.ablations)
        self.reviewer_agent = {**self.reviewer.config, "enabled": self.reviewer.reviewer_agent_enabled}
        self.builder.reviewer_agent_enabled = self.reviewer.reviewer_agent_enabled
        self.builder.ablations = self.ablations

    def reset(self, task):
        """从头初始化一次 Episode；不执行模型决策。"""
        if self.state is not None:
            raise RuntimeError("agent already initialized; create a new instance for another episode")
        self.task = task
        logger.info("正在准备调查：%s", task.run_id)
        self.state = self._initialize_run(task)
        logger.info(
            "调查启动：%s；数据集=%s；模型=%s；窗口从 %s 开始",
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
        """结束调查并汇总调查产物及资源用量。"""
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

    def _initialize_run(self, task):
        """装配全新调查，绑定记忆读取和轨迹记录，不导出恢复快照。"""
        if any((self.paths.traces / name).exists() for name in ("calls", "trace.json")):
            raise ValueError("run output exists; start a new investigation directory")
        memory = self.memory_factory(task.run_id, task.partition)
        settings = {
            "context_protocol": CONTEXT_PROTOCOL,
            "reviewer_agent": self.reviewer_agent,
            "context_budget": self.builder.token_budget,
            "compaction": self.builder.compaction_identity,
            "model_context": self.builder.model_context,
            "memory": self.memory_config,
            "memory_contract": memory.capabilities(),
            "memory_implementation": type(memory).__module__ + "." + type(memory).__qualname__,
            "filter_agent": self.env.tool_route.config if getattr(self.env, "tool_route", None) else None,
        }
        meter = ResourceMeter()
        env = self.env
        env.configure_storage(Path(self.output) / "runtime/environment/windows")
        observation = env.reset(task)
        meter.window_started = env.window_started_monotonic
        env.configure_investigation(self.ablations)
        recorder = EventRecorder(
            self.paths.traces,
            task.run_id,
            {**task.resource_hashes, "policy": self.policy.policy_ref, "context_protocol": CONTEXT_PROTOCOL, "ablations": digest(self.ablations)},
            model_name=self.model_name,
            model_context=self.builder.model_context,
            episode_id=task.episode_id or f"{task.partition}/windows/{task.start_window:06d}+{task.window_count or 'all'}",
        )
        self._recorder = recorder
        if recorder.sequence:
            raise ValueError("run output exists; start a new investigation directory")
        recorder.set_window(env.replay.sequence, env.manifest)
        env.configure_investigation(
            self.ablations, lambda arguments: memory.read_memory(arguments, task.tool_limits["read_memory"]["memory_entries_per_page"])
        )
        if getattr(env, "tool_route", None):
            env.registry = ToolRegistry(route_specs(env.registry.specs.values()), env.registry.executors)
            env.tool_route.start(task)
        self.policy.reset(task)
        run = RunState(
            memory=memory,
            recorder=recorder,
            meter=meter,
            settings=settings,
            initial_decisions=0,
            initial_counters=copy.deepcopy(env.snapshot(include_components=False)["counters"]),
            observation=observation,
        )
        self.paths.alert_history.mkdir(parents=True, exist_ok=True)
        run.window_segment_started = time.perf_counter()
        self._update_window_timing(run)
        return run

    @staticmethod
    def _record_model_response(recorder, output, parent):
        """保存模型原始输出、解析结果、用量和 token 轨迹。"""
        recorder.append(
            "llm",
            {
                "response": output.decision,
                "raw_response": output.raw_response,
                "native_message": output.native_message,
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
        disposition_before = run.case_disposition_seconds
        compacted = False
        try:
            context = self.builder.build(observation, memory, env.registry, result_presenter=env.present_result, allow_paging=True)
        except ContextBudgetExceeded as exceeded:
            failure = str(exceeded)
            before_tokens = exceeded.serialized_token_count
            while self._summarize_context(run):
                compacted = True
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
                self._update_window_timing(run)
                env.stop("context_budget", "token")
                return
        soft_limit = self.builder.token_budget * self.builder.compaction["trigger_ratio"]
        progress = (env.visible_until, len(memory.presented_records), len(memory.investigation_records))
        if (
            not compacted and not self.ablations["no_history_compaction"] and not self.ablations["no_action_history"]
            and context["serialized_token_count"] >= soft_limit and run.soft_compaction_stall != progress
        ):
            run.soft_compaction_stall = progress
            history = memory.summaries.get("history", {})
            segments, covered = history.get("segments", ()), history.get("count", 0)
            public_state = memory.public_state
            if self._summarize_context(run, soft=True):
                before_tokens = context["serialized_token_count"]
                try:
                    context = self.builder.build(observation, memory, env.registry, result_presenter=env.present_result, allow_paging=True)
                except ContextBudgetExceeded as exceeded:
                    memory.save_summary(segments[0] if segments else None, covered)
                    memory.public_state = public_state
                    logger.warning("软预算摘要未能构建可用上下文，继续使用原请求：%s", exceeded)
                else:
                    self._record_compaction_effect(run, before_tokens, context["serialized_token_count"])
                    if context["serialized_token_count"] < soft_limit:
                        run.soft_compaction_stall = None
        if env.done:
            return
        context_seconds = time.perf_counter() - started - (run.compaction_seconds - compaction_before)
        env.invocation()
        parent = recorder.append(
            "decision_start", {"context": context, "step_index": env.decisions - run.initial_decisions, "memory_version": memory.version}
        )
        response = None
        output = None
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
            env.record_display({**context["display_receipt"]["environment"], "presented_pages": memory.presented_pages})
            page = context["display_receipt"]["observation"].get("page") or {}
            raw_result = observation.get("last_result") or {}
            raw_page = raw_result.get("page") or {}
            if {"start", "end", "total"} <= raw_page.keys():
                projected = context["display_receipt"]["observation"].get("payload", {})
                deferred = page.get("records_deferred") or any(isinstance(projected.get(key), dict) and "read" in projected[key] for key in ("distribution", "records", "scores"))
                shown = f"{page['start']}–{page['end']}/{page.get('total', '?')}" if {"start", "end"} <= page.keys() and not deferred else "正文未交付" if deferred else "无成员范围"
                logger.info("%s｜后台取出 %s–%s/%s (%s)｜实际交付 %s (%s)", raw_result.get("call_id"), raw_page["start"], raw_page["end"], raw_page["total"], raw_page.get("unit", ""), shown, page.get("unit", ""))
            policy_seconds = time.perf_counter() - policy_started
            response = output.decision
            policy_meta = output.usage
            self._record_model_response(recorder, output, parent)
            charged_input = policy_meta.get("input_tokens")
            env.record_input_tokens(context["serialized_token_count"] if charged_input is None else charged_input)
            stage = "validation"
            decision = self.validator.validate(response, context, memory, env)
            self.reviewer.review_disposition(run, decision, parent)
            # 合同、事务预演和必要的案件处置复核通过后才允许真实记忆提交。
            stage = "memory"
            memory_changes = self._commit_memory(run, decision, context, parent)
            stage = "tool"
            if len(memory.alert_history) > alert_offset:
                scopes = [self._alert_report_scope(alert) for alert in memory.alert_history[alert_offset:]]
                annotations = scopes[-1] if decision.action.tool_name == "manage_alert" else {"alert_reports": scopes}
                observation = env.step(decision._prepared_action, memory_committed=True, annotations=annotations)
            else:
                observation = env.step(decision._prepared_action, memory_committed=bool(decision.memory_ops))
            result = env.last_result
            run.loop_control.record_result(decision.action, result)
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
                if isinstance(intended, dict) and intended.get("tool_name") == "manage_alert" and isinstance(intended.get("arguments"), dict):
                    args = intended["arguments"]
                    aid = args.get("alert_id")
                    cid = args.get("case_id") or context.get("focus_case_id")
                    if (args.get("operation") == "update" and isinstance(aid, str) and aid not in memory.alerts
                            and isinstance(cid, str) and cid in memory.cases and (args.get("nodes") or args.get("upsert_nodes"))
                            and not any(a["status"] == "active" and a["case_id"] == cid for a in memory.alerts.values())):
                        error = public_validation_error(PublicValidationError(
                            f'INVALID_REFERENCE: Alert {aid} does not exist, and {cid} has no active alert. '
                            f'Resubmit using operation="publish" and case_id="{cid}"; omit alert_id and keep all proposed nodes, reasons, sources, and summary in the publish call.'
                        ))
                observation = env.reject(intended, error)
                if isinstance(intended, dict) and isinstance(intended.get("tool_name"), str):
                    sig = digest([intended["tool_name"], canonical(intended.get("arguments")), getattr(error, "code", str(error))])
                    run.loop_control.record_rejection(intended["tool_name"], sig)
                else:
                    run.loop_control.record_rejection()
                result = env.last_result
                recorder.append("validation_error", {"error_type": type(exc).__name__, "error": error}, parent)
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
        finally:
            if decision is not None and decision._prepared_memory is not None:
                decision._prepared_memory = None
        if policy_seconds is None:
            policy_seconds = time.perf_counter() - policy_started
        alert_versions = memory.alert_history[alert_offset:]
        self._ingest_result(run, result, parent)
        memory.record_query(
            decision,
            result,
            context,
            env.observe()["visible_until_exclusive"],
            requested=response,
            result_ref=recorder.result_reference(result.status == "invalid" and not result.feedback["tool_executed"]) if result else None,
            memory_changes=memory_changes,
            model_message=history_assistant(output.raw_response, output.native_message) if output is not None and isinstance(response, dict) and response.get("action") else None,
        )
        self._complete_step(
            run, decision, response, result, parent, policy_meta, started, context_seconds, policy_seconds,
            run.compaction_seconds - compaction_before, alert_versions, run.case_disposition_seconds - disposition_before,
        )

    def _alert_report_scope(self, alert):
        """从已提交告警的原始证据给出核对范围，保留模型对攻击角色的判断。"""
        submitted = set(alert["predicted_malicious_nodes"])
        relations = {}
        for edge in alert["evidence_edges"]:
            source, destination = edge["src_uuid"], edge["dst_uuid"]
            if source in submitted and destination not in submitted:
                relations.setdefault(edge["relation"], set()).add(destination)
            elif destination in submitted and source not in submitted:
                relations.setdefault(edge["relation"], set()).add(source)
        receipt = {"alert_id": alert["alert_id"]}
        if not relations:
            return receipt
        remaining = self.env.task.tool_limits["read_detail"]["record_members_per_page"]
        visible = {}
        for relation, nodes in sorted(relations.items()):
            if remaining:
                visible[relation] = sorted(nodes)[:remaining]
                remaining -= len(visible[relation])
        truncated = sum(map(len, relations.values())) > sum(map(len, visible.values()))
        receipt.update(
            cited_endpoints_outside_nodes=visible,
            report_scope="Compare the reported attack steps with cited_endpoints_outside_nodes. The listed UUIDs are already in the cited events. If a reported step assigns the same role to a group, use one manage_alert update with this alert_id and upsert_nodes for every remaining UUID with that role. Keep existing nodes. Reuse a short reason and displayed EV for entries with the same evidence. Leave unrelated endpoints as evidence.",
        )
        if truncated:
            receipt["report_scope"] += " This list is partial. Use the original cited EVs to examine further endpoints when needed."
        return receipt

    def _record_compaction_effect(self, run, before_tokens, after_tokens):
        """复用已有输入计数，保存并展示历史压缩后的上下文实际变化。"""
        released = before_tokens - after_tokens
        run.recorder.append(
            "context_compaction_effect",
            {"before_tokens": before_tokens, "after_tokens": after_tokens, "released_tokens": released},
        )
        logger.info(
            "窗口%s｜压缩后重建调查上下文｜输入 token=%s → %s｜减少=%s",
            self.env.replay.sequence, before_tokens, after_tokens, released,
        )

    def _summarize_context(self, run, *, soft=False, window_boundary=False):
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
            window_boundary=window_boundary,
            allow_summary_only=not soft and not window_boundary,
        )
        if prepared is None:
            return False
        context, end, first_index = prepared
        scope = context["body"]["scope"]
        limit = self.builder.compaction["max_summary_tokens"]
        if not soft:
            require_shrink = end == first_index and not scope.get("next_action_offset")
            if require_shrink:
                # 硬超限时只重压旧摘要必须取得进展，避免无法恢复调查。
                limit = sum(self.builder.count(row["text"]) for row in state["segments"]) - 1
            return limit >= 0 and self._summary_round(run, context, end, first_index, limit, require_shrink=require_shrink) is not None

        # 仅统计本批实际发给模型的动作和旧摘要正文，分母在三轮内保持不变。
        visible = json.loads(context["messages"][-1]["content"])
        actions = visible["actions"]
        source_tokens = self.builder.count(json.dumps(actions, ensure_ascii=False, separators=(",", ":"))) if actions else 0
        source_tokens += sum(self.builder.count(row["summary"]) for row in visible["relevant_summaries"])
        target = int(source_tokens * self.builder.compaction["batch_target_ratio"])
        rounds = self.builder.compaction["soft_round_limit"]
        body = context["body"]
        for number in range(1, rounds + 1):
            context = self.builder.compaction_input(body, target=target)
            length = self._summary_round(run, context, end, first_index, limit, target=target, require_shrink=number > 1)
            if length is None:
                return number > 1
            logger.info("软阈值摘要第%d/%d轮通过｜初始材料=%d｜本轮正文=%d｜停止目标≤%d token", number, rounds, source_tokens, length, target)
            if length <= target:
                break
            saved = state["segments"][0]
            end = state["count"]
            body = {"scope": saved["scope"], "previous_summary": saved["text"]}
            limit = length - 1
        return True

    def _summary_round(self, run, context, end, first_index, limit, *, target=None, require_shrink=False):
        """生成一轮摘要并在本轮内纠错，返回已保存的正文长度或失败标记。"""
        memory = run.memory
        state = memory.summaries["history"]
        provenance = {
            "first_decision_id": context["body"]["scope"]["first_decision_id"],
            "last_decision_id": context["body"]["scope"]["last_decision_id"],
            "start_index": first_index,
            "window_start": None,
        }
        for attempt in range(self.builder.compaction["retry_limit"] + 1):
            state["calls"] += 1
            provenance["summary_id"] = f"SUMMARY-{state['calls']:06}"
            provenance["call_type"] = "summary"
            if context["serialized_token_count"] > context["token_budget"]:
                return None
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
                return None
            elapsed = time.perf_counter() - started
            run.compaction_seconds += elapsed
            response = output.decision
            valid_format = (
                isinstance(response, dict)
                and set(response) == {"summary"}
                and isinstance(response["summary"], str)
            )
            length = self.builder.count(response["summary"]) if valid_format else None
            accepted = valid_format and (not require_shrink or length <= limit)
            retry_target = target
            if accepted:
                error = None
                if length > limit:
                    logger.info("摘要正文超过软目标 %d token；保留完整摘要 %d token", limit, length)
            elif valid_format:
                retry_target = min(limit, length // 2)
                error = (
                    f"LENGTH_LIMIT: current summary: {length} tokens; maximum for this round: {limit}. "
                    f"Reduce the current text by at least 50%, to {retry_target} tokens or fewer."
                )
                if target is not None:
                    retry_target = min(retry_target, target)
                logger.info("摘要长度未通过｜%s", error)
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
                return length
            if attempt < self.builder.compaction["retry_limit"]:
                shrink_output = error.startswith("LENGTH_LIMIT:") and bool(context["body"].get("actions"))
                retry = self.builder.compaction_retry(context, error, None if shrink_output else response, target=retry_target)
                if retry["body"].get("actions") and (shrink_output or retry["serialized_token_count"] > retry["token_budget"]):
                    prepared = self.builder.build_compaction(
                        run.observation, memory, self.env.registry, retry_context=retry, target=retry_target,
                        shrink_output_retry=shrink_output,
                    )
                    if prepared is None:
                        return None
                    retry, end, first_index = prepared
                if error.startswith("LENGTH_LIMIT:") and not valid_format:
                    available = self.builder.context_capacity - retry["serialized_token_count"]
                    preferred = self.builder.model_context.get("max_output_tokens", retry["max_output_tokens"])
                    retry["max_output_tokens"] = min(available, max(preferred, retry["max_output_tokens"]))
                if (
                    error.startswith("LENGTH_LIMIT:") and retry["messages"] == context["messages"]
                    and retry["max_output_tokens"] == context["max_output_tokens"]
                ):
                    break
                context = retry
                provenance["last_decision_id"] = context["body"]["scope"]["last_decision_id"]
        logger.warning("历史压缩连续%d次未产生可用摘要；保留原始历史和已接受的摘要", attempt + 1)
        return None

    def _error_observation(self, reason, original):
        """取得终止观察；清理失败时保留原始异常。"""
        try:
            if not self.env.done:
                self.env.stop(reason)
            return self.env.observe()
        except Exception as cleanup:
            logger.exception("Episode error cleanup failed")
            raise original from cleanup

    def _complete_step(self, run, decision, response, result, parent, policy_meta, started, context_seconds, policy_seconds, compaction_seconds, alert_versions=(), case_disposition_seconds=0.0):
        """保存决策轨迹并更新内存中的窗口耗时。"""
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
            "case_disposition_seconds": case_disposition_seconds,
        }
        meter.decision(record["elapsed_seconds"], policy_meta)
        recorder.append("decision_end", record, parent)
        if result and result.status == "tool_error":
            logger.error("Tool execution failed: %s %s", result.tool_name, result.error)

        arguments = decision.action.arguments if decision else {}
        tool_name = result.tool_name if result else "未执行"
        if self._logged_window != env.replay.sequence:
            self._logged_queries.clear()
            self._logged_window = env.replay.sequence
        signature = (tool_name, json.dumps(arguments, sort_keys=True, ensure_ascii=False))
        repeated = signature in self._logged_queries
        if result and result.status == "ok" and tool_name in {"query_detector", "query_entity_events", "read_audit_events", "read_detail"} and not arguments.get("page_token"):
            self._logged_queries.add(signature)
        usage = format_generation_usage(policy_meta)
        logger.info(
            "窗口%s/%s｜决策%s｜工具=%s｜结果=%s｜耗时=%.2f秒%s",
            env.replay.sequence,
            len(env.replay.windows),
            env.decisions - run.initial_decisions,
            format_tool_name(tool_name, arguments, result, run.observation.get("window"), repeated),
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
        if alert_versions:
            write_alert_versions(self.paths, alert_versions, len(memory.alert_history) - len(alert_versions))
            published = time.perf_counter()
            published_at = utc_time(time.time_ns())
            self._update_window_timing(run, at=published)
            window = run.windows[str(env.replay.sequence)]
            published_versions = {row["alert_id"]: row for row in alert_versions}
            window.setdefault("alert_publications", []).extend(
                {"alert_id": row["alert_id"], "version": row["version"], "published_at_utc": published_at,
                 "agent_elapsed_seconds": run.agent_elapsed_seconds}
                for row in published_versions.values()
            )
            for row in alert_versions:
                if row["version"] == 1:
                    operation, change = "发布", f"节点={len(row['nodes'])}"
                else:
                    prior = next(
                        (x for x in memory.alert_history if x["alert_id"] == row["alert_id"] and x["version"] == row["version"] - 1),
                        None,
                    )
                    before = {n["node_uuid"] for n in (prior or {}).get("nodes", [])}
                    after = {n["node_uuid"] for n in row["nodes"]}
                    added, removed = len(after - before), len(before - after)
                    operation = "修订"
                    change = "｜".join(filter(None, [f"+{added}" if added else "", f"-{removed}" if removed else "", f"节点={len(after)}"]))
                logger.info("⚠️ %s告警｜窗口%s｜告警=%s｜案件=%s｜版本=%s｜%s",
                            operation, env.replay.sequence, row["alert_id"], row["case_id"], row["version"], change)
        else:
            self._update_window_timing(run)
        if result and result.tool_name == "advance_time" and result.status == "ok":
            self._open_next_window(run)

    def _commit_memory(self, run, decision, context, parent):
        """提交已预演的事务并记录本轮记忆变更及其调用依据。"""
        if not decision.memory_ops:
            return []
        memory, recorder, env = run.memory, run.recorder, self.env
        prior = memory.version
        changes = decision._prepared_memory.investigation_records
        memory.commit_preview(decision._prepared_memory)
        decision._prepared_memory = None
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
            {"kind": name, "record_id": row["record_id"], "case_id": value["case_id"], **({"state": value["state"]} if "state" in value else {})}
            for row in changes
            if (name := row["collection"]) in {"notes", "tasks", "alerts"}
            if (value := row["value"]) is not None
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

    def _update_window_timing(self, run, *, at=None, completed=False):
        """累计窗口开放后的调查时间，关闭后暂停累计并排除窗口准备等待。"""
        env = self.env
        if not env.manifest:
            return
        now = time.perf_counter() if at is None else at
        window_id = str(env.replay.sequence)
        if window_id not in run.windows:
            run.windows[window_id] = {
                "window_id": env.replay.sequence, "window_start_ns": env.manifest["window_start"],
                "window_end_ns": env.manifest["window_end"], "agent_seconds": 0.0,
                "decision_start": env.decisions, "decisions": 0, "completed": False,
                "detector": env.detector_window_timings[-1],
                "agent_elapsed_start_seconds": run.agent_elapsed_seconds,
                "opened_at_utc": utc_time(time.time_ns() - int((now - run.window_segment_started) * 1e9)),
            }
        row = run.windows[window_id]
        if run.window_segment_started is not None and not row["completed"]:
            elapsed = now - run.window_segment_started
            row["agent_seconds"] += elapsed
            run.agent_elapsed_seconds += elapsed
        run.window_segment_started = None if completed else now
        row["decisions"] = env.decisions - row["decision_start"]
        if completed:
            row["completed"] = env.pending_advance
            row["closed_at_utc"] = utc_time(time.time_ns() - int((time.perf_counter() - now) * 1e9))

    def _save_window_timings(self, run):
        """仅在窗口边界及调查结束时发布已累计的窗口统计。"""
        durable_json(self.paths.results / "window_timings.json", window_report(run.windows))

    def _open_next_window(self, run):
        """保存当前窗口统计后开放新窗口，维持调查的时间可见边界。"""
        env, memory = self.env, run.memory
        if self.task.window_count is not None and env.replay.sequence >= (self.task.start_window + self.task.window_count - 1):
            self._update_window_timing(run, completed=True)
            self._save_window_timings(run)
            env.stop("window_range_complete")
            run.observation = env.observe()
            return
        if env.replay.sequence >= len(env.replay.windows):
            self._update_window_timing(run, completed=True)
            self._save_window_timings(run)
            env.stop("stream_exhausted")
            run.observation = env.observe()
            return
        if not self.ablations["no_action_history"] and not self.ablations["no_history_compaction"]:
            target = max(0, len(memory.queries) - 1)
            while memory.summaries.get("history", {}).get("count", 0) < target:
                if not self._summarize_context(run, window_boundary=True):
                    covered = memory.summaries.get("history", {}).get("count", 0)
                    run.recorder.append("window_handoff_deferred", {"covered": covered, "pending": target - covered})
                    logger.warning("跨窗摘要未完成；保留 %d 条未摘要历史及已有摘要，继续开放下一窗", target - covered)
                    break
            memory.begin_window()
        elif self.ablations["no_action_history"]:
            memory.begin_window()
        self._update_window_timing(run, completed=True)
        self._save_window_timings(run)
        run.observation = env.open_next_window()
        run.meter.close_window(env.previous_window_finished_monotonic)
        if not env.done:
            run.window_segment_started = env.window_started_monotonic
            run.meter.window_started = env.window_started_monotonic
            memory.ingest(env)
            wake = {} if self.ablations["no_event_wakeup"] else memory.wake(env)
            run.recorder.set_window(env.replay.sequence, env.manifest)
            run.recorder.append("window_opened", {"window": run.observation.get("window"), "wake": wake})
            self._update_window_timing(run)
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
        summary = {
            "task": task.model_dump(),
            "model_name": self.model_name,
            "policy_ref": self.policy.policy_ref,
            "runner_settings": run.settings,
            "loop_control": run.loop_control.snapshot(),
            "ablations": self.ablations,
            "tool_registry_hash": env.registry.hash,
            "done": env.done,
            "status": (
                "failed"
                if env.reason in {"policy_error", "runtime_error", "tool_error", "summary_error", "window_handoff_error"}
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
            active_measurement_method="sum of Agent investigation intervals including alert output; excluding startup, window preparation waits and boundary statistics writes",
            measurement_scope="full_run",
            execution_profile=summary["execution_profile"],
            hardware_profile=summary["hardware_profile"],
            concurrency_profile=summary["concurrency_profile"],
        )
        state = env.snapshot()
        summary["detector_store"] = state["detector_store"]
        runtime["replayed_span_seconds"] = sum(row["window_end_ns"] - row["window_start_ns"] for row in run.windows.values()) / 1e9
        if self.execution_devices is not None:
            runtime["requested_gpu_devices"] = self.execution_devices
        runtime["decisions"] = durations(totals["decision_seconds"])
        runtime["windows"] = durations([row["agent_seconds"] for row in run.windows.values() if row["completed"]])
        runtime["context_assembly"] = durations(totals["context_seconds"])
        runtime["detectors"] = detector_resources(run.windows)
        runtime.update(preparation_resources(run.windows))
        models = {}
        for role, usage in totals["models"].items():
            models[role] = {k: v for k, v in usage.items() if v is not None} if usage["calls"] else {"calls": 0}
        models["summary"]["failures"] = totals["summary_failures"]
        models["case_disposition"]["rejections"] = totals["case_disposition_rejections"]
        effects = totals["compaction_effects"]
        models["summary"]["context_increases"] = sum(e["released_tokens"] < 0 for e in effects)
        if getattr(env, "tool_route", None):
            models["filter_agent"] = {k: v for k, v in env.tool_route.resources.items() if v is not None}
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

        return {"cases.json": memory.cases, "run.json": summary, "resources.json": metrics, "tool_use.json": tool_use}, result

    def _finish_run(self, task, run):
        """记录结束状态并导出案件及运行统计。"""
        if run.window_segment_started is not None:
            self._update_window_timing(run, completed=True)
        self._save_window_timings(run)
        events = run.recorder.read()
        reports, result = self._build_reports(task, run, events)
        for name, report in reports.items():
            directory = {
                "cases.json": self.paths.investigation,
                "run.json": self.paths.runtime,
                "resources.json": self.paths.results,
                "tool_use.json": self.paths.results,
            }[name]
            durable_json(directory / name, report)
        return result

    @staticmethod
    def _event_totals(events):
        """从事件序列累计调查与摘要生成用量及工具耗时。"""
        fields = ("input_tokens", "output_tokens", "cached_input_tokens", "thinking_tokens", "final_tokens", "thinking_seconds", "final_seconds")
        models = {role: dict.fromkeys((*fields, "calls", "policy_seconds"), 0) for role in ("decision", "summary", "case_disposition")}
        totals = {"models": models, "summary_failures": 0, "compaction_effects": [],
                  "memory_write_operations": 0, "decision_seconds": [], "context_seconds": [], "case_disposition_rejections": 0}
        for event in events:
            payload, kind = event["payload"], event["kind"]
            if kind == "case_disposition":
                totals["case_disposition_rejections"] += not payload["accepted"]
                model = models["case_disposition"]
                attempts = payload.get("attempts", [])
                model["calls"] += len({item["attempt"] for item in attempts})
                for attempt in attempts:
                    if "usage" not in attempt:
                        continue
                    for key in fields:
                        value = attempt["usage"].get(key)
                        model[key] = model[key] + value if model[key] is not None and value is not None else None
                model["policy_seconds"] += payload.get("policy_seconds", 0)
            elif kind in {"llm", "context_compaction"}:
                role = {"llm": "decision", "context_compaction": "summary"}[kind]
                model = models[role]
                model["calls"] += 1
                for key in fields:
                    value = payload.get("usage", {}).get(key)
                    model[key] = model[key] + value if model[key] is not None and value is not None else None
                if role == "summary":
                    totals["summary_failures"] += not payload["accepted"]
                if role != "decision":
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
