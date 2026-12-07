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

import jsonschema

from apt_detection_agent.agent.context import AlertReviewConfig, ContextBudgetExceeded
from apt_detection_agent.models.messages import CONTEXT_PROTOCOL, history_assistant
from apt_detection_agent.agent.logging import format_generation_usage, format_tool_name
from apt_detection_agent.agent.interface import Environment, Memory, MemoryFactory, StepResult
from apt_detection_agent.environment.tools.interface import model_schema
from apt_detection_agent.agent.memory.retrieval import freeze_fragment
from apt_detection_agent.agent.policy import Model
from apt_detection_agent.agent.runner import LoopControl
from apt_detection_agent.agent.trace import detector_resources, durations, preparation_resources, tool_use_report, window_report, write_alert_versions
from apt_detection_agent.environment.event_store import EventRecorder
from apt_detection_agent.agent.tool_route import route_specs
from apt_detection_agent.environment.tools.registry import ToolRegistry
from apt_detection_agent.utils.configuration import MethodPaths, ablation_settings
from apt_detection_agent.environment.tools.feedback import is_contract_error, public_validation_error, generation_error, PublicValidationError
from apt_detection_agent.utils.runtime import ResourceMeter
from apt_detection_agent.utils.storage import digest, durable_json, utc_time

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
    alert_review_seconds: float = 0.0
    case_disposition_seconds: float = 0.0
    loop_control: LoopControl = field(default_factory=LoopControl)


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
        alert_review=None,
    ):
        """注入环境、策略、上下文、记忆和校验组件，固定运行选项。"""
        self.env, self.policy, self.output = env, policy, Path(output)
        self.paths = MethodPaths(Path(output), "agent")
        self.memory_factory = memory_factory
        self.validator = validator
        self.memory_config = memory_config or {}
        self.alert_review = AlertReviewConfig.model_validate(alert_review or {}).model_dump()
        self.model_name = model_name or getattr(policy, "model", type(policy).__name__)
        self.state = None
        self._recorder = None
        self.task = None
        self.builder = context_builder
        self.execution_devices = None
        self._logged_queries = set()
        self._logged_window = None
        self.ablations = ablation_settings(ablations if ablations is not None else self.builder.ablations)
        self.alert_review["enabled"] = self.alert_review["enabled"] and not self.ablations["no_alert_review"]
        self.builder.alert_review_enabled = self.alert_review["enabled"]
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
            "alert_review": self.alert_review,
            "context_budget": self.builder.token_budget,
            "compaction": self.builder.compaction_identity,
            "model_context": self.builder.model_context,
            "memory": self.memory_config,
            "memory_contract": memory.capabilities(),
            "memory_implementation": type(memory).__module__ + "." + type(memory).__qualname__,
            "mini_agent": self.env.tool_route.config if getattr(self.env, "tool_route", None) else None,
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
        review_before = run.alert_review_seconds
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
        if (
            not compacted and not self.ablations["no_history_compaction"] and not self.ablations["no_action_history"]
            and context["serialized_token_count"] >= self.builder.token_budget * self.builder.compaction["trigger_ratio"]
        ):
            if self._summarize_context(run, soft=True):
                before_tokens = context["serialized_token_count"]
                try:
                    context = self.builder.build(observation, memory, env.registry, result_presenter=env.present_result, allow_paging=True)
                except ContextBudgetExceeded as exceeded:
                    self._record_compaction_effect(run, before_tokens, exceeded.serialized_token_count)
                    logger.error("%s", exceeded)
                    recorder.append("context_budget_exceeded", {"detail": str(exceeded)})
                    self._update_window_timing(run)
                    env.stop("context_budget", "token")
                    return
                self._record_compaction_effect(run, before_tokens, context["serialized_token_count"])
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
            env.record_display(context["display_receipt"]["environment"])
            policy_seconds = time.perf_counter() - policy_started
            response = output.decision
            policy_meta = output.usage
            self._record_model_response(recorder, output, parent)
            charged_input = policy_meta.get("input_tokens")
            env.record_input_tokens(context["serialized_token_count"] if charged_input is None else charged_input)
            stage = "validation"
            decision = self.validator.validate(response, context, memory, env)
            review = self._review_alerts(run, decision, parent)
            self._review_disposition(run, decision, parent)
            # 合同、事务预演和必要的告警复核通过后才允许真实记忆提交。
            stage = "memory"
            memory_changes = self._commit_memory(run, decision, context, parent)
            stage = "tool"
            observation = env.step(decision._prepared_action, memory_committed=bool(decision.memory_ops))
            result = env.last_result
            if review:
                result.payload["alert_review"] = review
                observation = env.observe()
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
        finally:
            if decision is not None and decision._prepared_memory is not None:
                decision._prepared_memory.close()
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
            model_message=history_assistant(output.raw_response, output.native_message) if output is not None else None,
        )
        self._complete_step(
            run, decision, response, result, parent, policy_meta, started, context_seconds, policy_seconds,
            run.compaction_seconds - compaction_before, alert_versions, run.alert_review_seconds - review_before, run.case_disposition_seconds - disposition_before,
        )

    def _review_alerts(self, run, decision, parent):
        """复核预演中实际会保存的新增及改判版本，避免同批中间版本绕过复核。"""
        if not self.alert_review["enabled"] or decision._prepared_memory is None:
            return
        proposals = []
        changes = decision._prepared_memory.alert_history[len(run.memory.alert_history):]
        previous = dict(run.memory.alerts)
        for alert in changes:
            aid = alert["alert_id"]
            prior = previous.get(aid, {})
            previous[aid] = alert
            if alert["status"] != "active":
                continue
            existing = {node["node_uuid"]: node for node in prior.get("nodes", [])}
            changed = [node for node in alert["nodes"] if node["node_uuid"] not in existing or any(node[field] != existing[node["node_uuid"]][field] for field in ("reason", "sources"))]
            if changed:
                proposals.append({"case_id": alert["case_id"], "alert_id": aid, "alert_version": alert["version"], "operation": "update" if prior else "publish", "summary": alert["summary"], "review_nodes": changed})
        if not proposals:
            for alert in changes:
                approved = decision._prepared_memory.ledger["approved_alerts"].get(alert["alert_id"])
                if alert["status"] == "active" and approved and approved["version"] == alert["version"] - 1:
                    decision._prepared_memory.ledger.confirm_alerts([alert], approved["review_key"])
            return
        context = self.builder.build_alert_review(run.memory, proposals, run.observation["schema"],
                                                  {name: {"description": spec.description, "parameters": spec.input_schema} for name, spec in self.env.registry.specs.items()
                                                   if name in {"query_entity_events", "read_detail", "read_memory", "search_observed_entities"}})
        def proposal_key(items):
            """忽略本次自动生成的告警版本标识，严格比较提交内容和依据。"""
            return digest([{k: v for k, v in item.items() if k != "alert_version" and (k != "alert_id" or item["operation"] == "update")} for item in items])

        key = proposal_key(proposals)
        cached = run.memory.pending_alert_reviews.get(key)
        output = None
        started = time.perf_counter()
        error = None
        accepted = False
        requested = False
        attempts = []
        review = None
        reuse = bool(cached and cached.get("status") in {"correction_ready", "awaiting_correction"} and (cached.get("review") or {}).get("verdict") == "allow")
        if reuse:
            review = cached["review"]
        else:
            for attempt in range(self.alert_review["retry_limit"] + 1):
                try:
                    if context["serialized_token_count"] > context["token_budget"]:
                        error = "EVIDENCE_REVIEW_UNAVAILABLE: evidence exceeds the shared input budget; Retain the proposal and retrieve bounded exact evidence before retrying."
                        break
                    requested = True
                    output = self.policy.act(context)
                    failure = generation_error(output.decision)
                    attempts.append({"attempt": attempt + 1, "response": output.decision, "raw_response": output.raw_response,
                                     "usage": output.usage, "provider_metadata": output.provider_metadata, "generation_error": failure})
                    if failure:
                        error = "EVIDENCE_REVIEW_UNAVAILABLE: " + str(failure) + " The proposal remains pending review."
                        continue
                    errors = list(jsonschema.Draft202012Validator(context["decision_schema"]).iter_errors(output.decision))
                    if errors:
                        feedback = " ".join(dict.fromkeys(str(public_validation_error(exc, prefix=("review",))) for exc in errors))
                        error = "EVIDENCE_REVIEW_UNAVAILABLE: invalid reviewer result; " + feedback + " Retry the same proposal."
                        context = self.builder.alert_review_retry(context, feedback)
                        continue
                    review = output.decision
                    error = None
                    break
                except Exception as exc:
                    error = "EVIDENCE_REVIEW_UNAVAILABLE: reviewer request failed; Retry the pending proposal after resolving the reported service failure."
                    attempts.append({"attempt": attempt + 1, "error_type": type(exc).__name__, "error": str(exc)})
        if review is not None:
            accepted = review["verdict"] == "allow" and (not review["corrections"] or reuse)
            if not accepted:
                error = "EVIDENCE_REVIEW: proposal requires evidence or explicit correction; " + json.dumps(review, ensure_ascii=False, separators=(",", ":")) + " Resolve participation gaps with cited observations. For allow with wording suggestions, resubmit the unchanged proposal to commit your wording, or submit the exact corrections to adopt them."
        if accepted:
            run.memory.pending_alert_reviews.pop(key, None)
            for sibling in ("original_key", "corrected_key"):
                if cached and cached.get(sibling):
                    run.memory.pending_alert_reviews.pop(cached[sibling], None)
            decision._prepared_memory.pending_alert_reviews = copy.deepcopy(run.memory.pending_alert_reviews)
            decision._prepared_memory.ledger.confirm_alerts([decision._prepared_memory.alerts[proposal["alert_id"]] for proposal in proposals], key)
        else:
            pending = {"status": ("awaiting_correction" if review["verdict"] == "allow" else "needs_evidence") if review is not None else "unavailable",
                       "proposals": proposals, "review": review, "retry": "Resubmit the complete proposal after following the review feedback."}
            pending["read"] = freeze_fragment(run.memory, pending)["read"]
            run.memory.pending_alert_reviews[key] = pending
            if review is not None and review["verdict"] == "allow" and review["corrections"]:
                corrected = copy.deepcopy(proposals)
                replacements = {item["node_uuid"]: item["replacement_reason"] for item in review["corrections"]}
                for proposal in corrected:
                    for node in proposal["review_nodes"]:
                        if node["node_uuid"] in replacements:
                            node["reason"] = replacements[node["node_uuid"]]
                confirmation = {**copy.deepcopy(review), "corrections": []}
                confirmed = {
                    "status": "correction_ready", "original_key": key, "proposals": corrected, "review": confirmation,
                    "retry": "Submit these exact corrected reasons with the same participants, summary and sources to confirm the correction.",
                }
                confirmed["read"] = freeze_fragment(run.memory, confirmed)["read"]
                corrected_key = proposal_key(corrected)
                pending["corrected_key"] = corrected_key
                run.memory.pending_alert_reviews[corrected_key] = confirmed
        elapsed = time.perf_counter() - started
        run.alert_review_seconds += elapsed
        run.recorder.append("alert_review", {"context": context, "proposals": proposals, "accepted": accepted, "model_requested": requested,
                            "response": review if review is not None else output.decision if output is not None else None, "raw_response": output.raw_response if output is not None else getattr(self.policy, "last_raw_response", None) if requested else None,
                            "usage": output.usage if output is not None else {}, "provider_metadata": output.provider_metadata if output is not None else {},
                            "error": error, "policy_seconds": elapsed, "attempts": attempts, "reused_review": reuse}, parent)
        logger.info("告警批量复核%s｜告警提案=%s｜耗时=%.2f秒", "通过" if accepted else "未通过", len(proposals), elapsed)
        if not accepted:
            raise PublicValidationError(error)
        return review

    def _review_disposition(self, run, decision, parent):
        """在真实提交前统一检查正式良性结案与本轮有变化的开放案件交接。"""
        if not self.alert_review["enabled"]:
            return
        memory = decision._prepared_memory or run.memory
        advancing = decision.action.tool_name == "advance_time"
        closing = {op.arguments.case_id for op in decision.memory_ops
                   if op.op == "manage_case" and op.arguments.operation == "close" and op.arguments.data.get("outcome") == "benign"}
        reconsider = memory.ledger.reconsider_cases(memory) if advancing or closing else set()
        if not advancing:
            reconsider &= closing
        case_ids = sorted(set(memory.ledger.candidates(memory, advancing, decision.memory_ops)) | reconsider)
        blockers = memory.ledger.blockers(self.env.visible_until, None if advancing else closing) if advancing or closing else []
        blockers = [row for row in blockers if row["case_id"] not in reconsider]
        if blockers:
            public = [{key: row[key] for key in ("obligation_id", "case_id", "question", "next_action", "raw_read") if key in row} for row in blockers]
            raise PublicValidationError("STATE_CONFLICT: current released data has open action obligations " + json.dumps(public, ensure_ascii=False) + '; Execute the listed bounded actions, or explicitly close the owning case with "outcome":"inconclusive", a conclusion and sources after resolving or cancelling its tasks, then retry.')
        if not case_ids:
            return
        contracts = {name: {"description": spec.description, "parameters": spec.input_schema}
                     for name, spec in self.env.registry.specs.items()
                     if name in {"query_detector", "query_entity_events", "read_detail", "read_memory", "search_observed_entities", "read_audit_events"}}
        context = self.builder.build_case_disposition(memory, case_ids, run.observation["schema"], contracts)
        key = memory.ledger.review_key(context["body"]["proposals"], context["body"]["coverage"])
        cached = run.memory.ledger["reviews"].get(key)
        started = time.perf_counter()
        attempts, output, error = [], None, None
        review, expected = (cached["review"], cached["expected_actions"]) if cached else (None, None)
        if not cached:
            for attempt in range(self.alert_review["retry_limit"] + 1):
                if context["serialized_token_count"] > context["token_budget"]:
                    error = "DISPOSITION_REVIEW_UNAVAILABLE: actual delivered evidence exceeds the shared input budget; Preserve the case as unresolved or explicitly close it as inconclusive with sources rather than declaring it benign."
                    break
                try:
                    output = self.policy.act(context)
                    attempts.append({"attempt": attempt + 1, "response": output.decision, "raw_response": output.raw_response,
                                     "usage": output.usage, "provider_metadata": output.provider_metadata})
                    failure = generation_error(output.decision)
                    if failure:
                        raise PublicValidationError(str(failure))
                    jsonschema.Draft202012Validator(context["decision_schema"]).validate(output.decision)
                    expected = self._disposition_actions(output.decision, case_ids, memory, contracts, run.observation)
                    review = output.decision
                    error = None
                    break
                except Exception as exc:
                    feedback = str(public_validation_error(exc)) if is_contract_error(exc) else type(exc).__name__ + ": " + str(exc)
                    attempts.append({"attempt": attempt + 1, "error": feedback})
                    error = "DISPOSITION_REVIEW_UNAVAILABLE: no valid independent disposition was produced; Retry after resolving the reported generation or service failure, or explicitly retain an inconclusive disposition. " + feedback
                    context = self.builder.case_disposition_retry(context, feedback)
        accepted = review is not None and all(row["verdict"] == "allow" for row in review["cases"])
        if review is not None:
            memory.ledger.apply_review(review, expected, key, self.env.visible_until)
            for cid in reconsider:
                memory.ledger["obligation_alert_reviews"][cid] = memory.ledger.alert_profile(memory, cid)
            entry = {"review": copy.deepcopy(review), "expected_actions": copy.deepcopy(expected)}
            memory.ledger["reviews"][key] = entry
            # 新义务也是状态变化；同一裁决后的重复请求应命中缓存而非再次请求模型。
            updated = copy.deepcopy(context["body"]["proposals"])
            for proposal in updated:
                proposal["obligations"] = [row for row in memory.ledger.visible_obligations() if row["case_id"] == proposal["case"]["case_id"]]
            memory.ledger["reviews"][memory.ledger.review_key(updated, context["body"]["coverage"])] = entry
            if not accepted:
                memory.ledger.touch(case_ids)
            if memory is not run.memory:
                # 拒绝只保留独立裁决，不提交本次普通笔记、任务及告警更新。
                run.memory.ledger["reviews"].update(copy.deepcopy(memory.ledger["reviews"]))
                if not accepted:
                    run.memory.ledger["obligations"].update({oid: copy.deepcopy(row) for oid, row in memory.ledger["obligations"].items() if row["status"] == "open"})
                    for cid in reconsider:
                        if run.memory.ledger.alert_profile(run.memory, cid) == memory.ledger.alert_profile(memory, cid):
                            run.memory.ledger["obligation_alert_reviews"][cid] = memory.ledger.alert_profile(memory, cid)
                    run.memory.ledger.touch(case_ids)
        elapsed = time.perf_counter() - started
        run.case_disposition_seconds += elapsed
        run.recorder.append("case_disposition", {"context": context, "accepted": accepted, "reused_review": bool(cached),
                            "response": review, "attempts": attempts, "policy_seconds": elapsed,
                            "usage": output.usage if output else {}, "error": error}, parent)
        logger.info("案件处置复核%s｜案件=%s｜复用=%s｜耗时=%.2f秒", "通过" if accepted else "未通过", len(case_ids), bool(cached), elapsed)
        if not accepted:
            if review is not None:
                error = "DISPOSITION_REVIEW: material investigation questions remain; " + json.dumps(review, ensure_ascii=False, separators=(",", ":")) + '; Execute the indicated actions or reassess the cited observations; alternatively explicitly close as "inconclusive" with conclusion and sources after resolving or cancelling unfinished tasks, preserving deferred obligations.'
            raise PublicValidationError(error)

    def _disposition_actions(self, review, case_ids, memory, contracts, observation):
        """复用主调查合同解析复核动作，拒绝当前数据与工具无法执行的建议。"""
        rows = review["cases"]
        if sorted(row["case_id"] for row in rows) != case_ids:
            raise PublicValidationError('INVALID_REVIEW: cases are missing or repeated; Return every supplied "case_id" exactly once.')
        expected = {}
        schema = model_schema([{"name": name, "parameters": contract["parameters"]} for name, contract in contracts.items()])
        for row in rows:
            if (row["verdict"] == "allow") != (not row["obligations"]):
                raise PublicValidationError('INVALID_REVIEW: verdict conflicts with obligations; Use "allow" with no obligations or "needs_evidence" with specific supported obligations.')
            released = [item["obligation_id"] for item in row["release_obligations"]]
            owned = {oid for oid, item in memory.ledger["obligations"].items() if item["case_id"] == row["case_id"] and item["status"] == "open"}
            if len(released) != len(set(released)) or not set(released) <= owned or (released and row["case_id"] not in memory.ledger.reconsider_cases(memory)):
                raise PublicValidationError('INVALID_ARGUMENT: obligation release lacks a changed reviewed alert or names another case; Release only current-case open obligations after examining the supplied reviewed alert.')
            remaining = [item for oid, item in memory.ledger["obligations"].items() if oid in owned - set(released) and item["completion_kind"] == "action"]
            if row["verdict"] == "allow" and remaining:
                raise PublicValidationError('INVALID_ARGUMENT: open action obligations remain; Explicitly justify their release, or return "needs_evidence" with the still-required bounded action.')
            actions = []
            for item in row["obligations"]:
                action = item["next_action"]
                if (item["completion_kind"] == "action") != (action is not None):
                    raise PublicValidationError('INVALID_REVIEW: obligation kind conflicts with next_action; Supply an executable "next_action" for action obligations and null for judgment obligations.')
                if action is None:
                    actions.append(None)
                    continue
                resolved = self.validator.resolve({"action": action}, {"decision_schema": schema, "available_tool_names": list(contracts),
                                                  "focus_case_id": row["case_id"], "window": observation["window"]}, self.env, memory)
                prepared = self.env.validate(resolved.action, action)
                actions.append(prepared.action.model_dump())
            expected[row["case_id"]] = actions
        return expected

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
            if end == first_index and not scope.get("next_action_offset"):
                # 硬超限时只重压旧摘要必须取得进展，避免无法恢复调查。
                limit = min(limit, sum(self.builder.count(row["text"]) for row in state["segments"]) - 1)
            return limit >= 0 and self._summary_round(run, context, end, first_index, limit) is not None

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
            length = self._summary_round(run, context, end, first_index, limit, target=target)
            if length is None:
                return number > 1
            logger.info("软阈值摘要第%d/%d轮通过｜初始材料=%d｜本轮正文=%d｜停止目标≤%d token", number, rounds, source_tokens, length, target)
            if length <= target:
                break
            body = {"scope": scope, "previous_summary": state["segments"][0]["text"]}
        return True

    def _summary_round(self, run, context, end, first_index, limit, *, target=None):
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
            accepted = valid_format and length <= limit
            retry_target = target
            if accepted:
                error = None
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
                context = self.builder.compaction_retry(context, error, response, target=retry_target)
        logger.warning("历史压缩连续%d次未产生可用摘要；保留原始历史，由实际输入容量决定能否继续", self.builder.compaction["retry_limit"] + 1)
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

    def _complete_step(self, run, decision, response, result, parent, policy_meta, started, context_seconds, policy_seconds, compaction_seconds, alert_versions=(), alert_review_seconds=0.0, case_disposition_seconds=0.0):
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
            "alert_review_seconds": alert_review_seconds,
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
                operation = "撤回" if row["status"] == "retracted" else "发布" if row["version"] == 1 else "修订"
                logger.info("⚠️ %s告警｜窗口%s｜告警=%s｜案件=%s｜版本=%s｜状态=%s｜恶意节点=%s",
                            operation, env.replay.sequence, row["alert_id"], row["case_id"], row["version"], row["status"], len(row["nodes"]))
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
        changes = decision._prepared_memory.investigation_records[len(memory.investigation_records):]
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
                    self._update_window_timing(run)
                    self._save_window_timings(run)
                    env.stop("window_handoff_error")
                    run.observation = env.observe()
                    logger.error("跨窗交接失败；原始消息和已有摘要已保留，未开放下一窗")
                    return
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
        models["alert_review"]["rejections"] = totals["alert_review_rejections"]
        models["case_disposition"]["rejections"] = totals["case_disposition_rejections"]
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
        models = {role: dict.fromkeys((*fields, "calls", "policy_seconds"), 0) for role in ("decision", "summary", "alert_review", "case_disposition")}
        totals = {"models": models, "summary_failures": 0, "compaction_effects": [],
                  "memory_write_operations": 0, "decision_seconds": [], "context_seconds": [], "alert_review_rejections": 0, "case_disposition_rejections": 0}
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
            elif kind in {"llm", "context_compaction", "alert_review"}:
                role = {"llm": "decision", "context_compaction": "summary", "alert_review": "alert_review"}[kind]
                model = models[role]
                if role == "alert_review":
                    totals["alert_review_rejections"] += not payload["accepted"]
                    if not payload["model_requested"]:
                        continue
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
