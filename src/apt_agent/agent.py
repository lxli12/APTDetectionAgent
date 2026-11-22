"""调查 Agent：按观察、决策、记忆提交、工具执行顺序推进并保存恢复状态。"""

# 模块关系：配置装配后 reset 初始化 → step 构建上下文／校验／提交记忆／执行工具 → 窗口末保存检查点 → finish 汇总。模型动作和自动恢复分别记账。

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
import copy
import json
import logging
import time

from apt_agent.context import (
    ContextBudgetExceeded,
    load_prompt,
    model_view,
    deduplicate_records,
)
from apt_agent.interfaces import Environment, Memory, MemoryFactory, Model, StepResult
from apt_agent.loop import LoopControl
from env.event_store import (
    EventRecorder,
    durable_json,
    sync_directory,
    store_payload,
    hydrate,
)
from env.schemas import TERMINAL_CASE_STATUSES, ToolCall, task_inputs
from env.tools.feedback import (
    is_contract_error,
    public_validation_error,
)
from env.trace import load_checkpoint
from runtime_metrics import ResourceMeter, timed
from storage import canonical, digest

logger = logging.getLogger("apt_agent.agent")


# 类型职责：一次 Agent 运行的依赖与最新观察；正式调查内容在 MemoryController，窗口额度在 loop_control。
@dataclass
class RunState:
    """一次运行的依赖引用与最新观察；领域状态仍由 MemoryController 管理。"""

    # 字段：memory — 调查记忆控制器或其受限视图。
    memory: Memory
    # 字段：recorder — 负责持久事件链和报告写入的记录器。
    recorder: EventRecorder
    # 字段：meter — 运行耗时与资源统计器。
    meter: ResourceMeter
    # 字段：settings — 本次已解析并冻结的运行设置。
    settings: dict
    # 字段：initial_decisions — 续跑起点之前已存在的模型决策数。
    initial_decisions: int
    # 字段：observation — 最新公开环境观察，供下一步构建上下文。
    observation: dict
    # 字段：resumed — 本进程是否属于已有运行的恢复段。
    resumed: bool
    # 字段：window_summary — 当前窗口最后一次模型决策摘要，供人读日志。
    window_summary: str = "No model assessment for this window yet."
    # 字段：printed_window — 已经输出摘要的窗口右端，避免重复显示。
    printed_window: int | None = None
    # 字段：loop_control — 当前窗口成功动作与连续拒绝控制器；必须显式恢复到本字段。
    loop_control: LoopControl = field(default_factory=LoopControl)


# 类型职责：教师生成、策略测试和同策略强化学习共用的调查执行循环。
class APTDetectionAgent:
    """教师生成、策略测试和同策略强化学习共用的调查执行循环。"""

    # 用途：初始化 APTDetectionAgent 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：env：实现 Environment 合同的当前调查环境。
    #       policy：实现 Model 合同的生成策略。
    #       output：本阶段的输出位置。
    #       context_builder：构建上下文或阶段产物的注入组件／回调。
    #       memory_factory：按运行 ID 和分区创建记忆实现的回调。
    #       validator：动作合同校验器，负责机械补全与事务预演。
    #       ablations：控制记忆、历史、压缩和检测器的消融开关；默认 None。
    #       retain_checkpoints：是否额外保留每次提交的检查点版本；默认 False。
    #       memory_config：本次冻结的记忆机制配置；默认 None。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(
        self,
        env: Environment,
        policy: Model,
        output,
        context_builder,
        memory_factory: MemoryFactory,
        validator,
        ablations=None,
        retain_checkpoints=False,
        memory_config=None,
    ):
        self.env, self.policy, self.output = env, policy, output
        self.memory_factory = memory_factory
        self.validator = validator
        self.memory_config = memory_config or {}
        self.state = None
        self._recorder = None
        self.task = None
        self.builder = context_builder
        if type(retain_checkpoints) is not bool:
            raise ValueError("retain_checkpoints must be boolean")
        self.retain_checkpoints = retain_checkpoints
        self.ablations = {
            name: getattr(self.builder, name, False)
            for name in (
                "disable_memory",
                "disable_detector",
                "disable_history",
                "disable_compaction",
            )
        }
        supplied = ablations or {}
        if set(supplied) - self.ablations.keys() or any(
            type(v) is not bool for v in supplied.values()
        ):
            raise ValueError("unknown ablation settings")
        self.ablations.update(supplied)
        for name, enabled in self.ablations.items():
            setattr(self.builder, name, enabled)

    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       resume：是否在同一输出目录从已提交检查点恢复；默认 False。
    #       source_checkpoint：独立续跑所引用的已验证来源检查点；默认 None。
    # 返回：当前公开观察字典；只完成初始化／恢复，不调用模型。
    # 状态：更新实例字段 task, state。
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

    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：StepResult：当前 observation、终止标志 done、停止原因 reason。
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

    # 用途：在运行已终止后汇总并写出结果；未终止时不能把部分运行标为完成。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：完整运行结果字典；要求环境已终止，否则抛 RuntimeError。
    def finish(self):
        if self.state is None or not self.env.done:
            raise RuntimeError("finish requires a terminated episode")
        return self._finish_run(self.task, self.state)

    # 用途：释放当前对象持有的连接、文件或模型资源，供正常结束和异常清理复用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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
    # 用途：核对新建／恢复路径，装配环境、记忆、事件记录器和策略，并恢复提交状态。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       resume：是否在同一输出目录从已提交检查点恢复。
    #       source_checkpoint：独立续跑所引用的已验证来源检查点。
    # 返回：RunState，包含已恢复的 memory、recorder、meter、observation 和 loop_control。
    # 状态：更新实例字段 _recorder。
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
            "model_context": self.builder.model_context,
            "memory": self.memory_config,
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
                arguments, task.tool_limits["read_memory"]["memory_entries_per_page"]
            ),
        )
        self.policy.reset(task)
        if resume:
            self.policy.restore(state["policy_state"], recorder.read())
        # 关键字装配防止新增展示字段把恢复的 LoopControl 错放进 window_summary。
        run = RunState(
            memory=memory,
            recorder=recorder,
            meter=meter,
            settings=settings,
            initial_decisions=initial_decisions,
            observation=observation,
            resumed=resume,
            loop_control=(
                LoopControl(**state["loop_control"]) if resume else LoopControl()
            ),
        )
        if not resume:
            self._save_checkpoint(run)
        if env.pending_advance:
            # 已提交窗口不在恢复时重复输出；新窗口重新收集模型判断。
            run.printed_window = env.visible_until
            self._open_next_window(run)
        return run

    # 输入：state：已捕获的运行状态或待恢复快照。
    #       task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       settings：本次已解析并冻结的运行设置。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：把解析后的决策、原始模型响应、用量和上下文引用写入同一事件链。
    # 输入：recorder：负责持久事件链和报告写入的记录器。
    #       output：本阶段的输出位置。
    #       parent：所属上下文或父事件的引用。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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
    # 用途：执行一轮观察、模型生成、校验、记忆提交、工具调用和审计；窗口失败恢复单独记录。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       run：当前运行的状态集合或实验目录。
    # 返回：无返回值；更新 run.observation、Loop 计数、事件链与环境，必要时提交检查点。
    def _step(self, task, run):
        env, memory, recorder = self.env, run.memory, run.recorder
        observation = run.observation
        self.builder.artifact_root = Path(self.output)
        recovery = run.loop_control.route(env.visible_until, task.budgets)
        if recovery:
            parent = recorder.append("local_recovery", recovery)
            try:
                env.step(ToolCall(tool_name="advance_time", arguments={}))
                recorder.append(
                    "recovery_result",
                    {
                        "result": env.last_result.model_dump(),
                        "memory_updates": "none; window submission failed",
                        "memory_hash": digest(memory.snapshot()),
                    },
                    parent,
                )
                if env.last_result.status == "ok":
                    self._save_checkpoint(run)
                    self._open_next_window(run)
                else:
                    env.stop("recovery_error")
            except Exception as exc:
                self._error_observation("runtime_error", exc)
                raise
            run.observation = env.observe()
            return
        observation = {
            **observation,
            "loop_control": run.loop_control.observation(task.budgets),
        }
        started = time.perf_counter()
        try:
            context = self.builder.build(
                observation, memory, env.registry, result_presenter=env.present_result
            )
        except ContextBudgetExceeded:
            while self._summarize_context(run):
                try:
                    context = self.builder.build(
                        observation,
                        memory,
                        env.registry,
                        result_presenter=env.present_result,
                    )
                    break
                except ContextBudgetExceeded:
                    continue
            else:
                try:
                    context = self.builder.build(
                        observation,
                        memory,
                        env.registry,
                        result_presenter=env.present_result,
                        allow_paging=True,
                    )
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
        memory_changes = []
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
            if decision.action.tool_name == "advance_time":
                run.loop_control.begin_submission()
            # 校验和事务预演均成功后，先提交记忆，再执行同名工具或其他读取动作。
            stage = "memory"
            memory_changes = self._commit_memory(run, decision, context, parent)
            stage = "tool"
            observation = env.step(
                decision.action, memory_committed=bool(decision.memory_ops)
            )
            result = env.last_result
            if result.status == "ok":
                run.loop_control.record_success(decision)
            elif result.status in {"invalid", "not_ready"}:
                run.loop_control.record_rejection()
            if result.status == "tool_error":
                env.stop("tool_error")
            if decision.focus_case_id and result.status == "ok":
                memory.set_focus(decision.focus_case_id, env.visible_until)
                if (
                    decision.action.tool_name == "read_memory"
                    and decision.action.arguments.get("operation") == "task"
                ):
                    memory.select_task(
                        decision.action.arguments["task_id"], env.visible_until
                    )
        except Exception as exc:
            if stage == "validation" and is_contract_error(exc):
                intended = (
                    response.get("action") if isinstance(response, dict) else None
                )
                error = public_validation_error(exc) + (
                    " No proposed memory updates were committed and the tool was not executed. "
                    "Correct the indicated fields using the current context; after bounded correction, submit window progress with advance_time."
                )
                observation = env.reject(intended, error)
                run.loop_control.record_rejection()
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
            result_ref=(
                store_payload(Path(self.output), "tool", result.model_dump())[
                    "$artifact"
                ]
                if result
                else None
            ),
            memory_changes=memory_changes,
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
        )

    # 输入：run：当前运行的状态集合或实验目录。
    # 返回：bool：True 表示成功提交新历史摘要，可重新尝试构建上下文；False 表示无法继续压缩。
    def _summarize_context(self, run):
        """压缩较早连续轨迹；原动作、反馈和正式记忆均不覆盖。"""
        import jsonschema

        if self.builder.disable_compaction or self.builder.disable_history:
            return False
        memory, env = run.memory, self.env
        prior = memory.summaries.get("history", {})
        start = prior.get("count", 0)
        remaining = len(memory.queries) - start - 1
        if remaining < 1:
            return False
        size = max(1, remaining // 2)
        schema = {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
            "additionalProperties": False,
        }
        # 同一资源文件分别维护首次压缩指令和失败修复模板；修复文本不进入首次请求。
        summary_prompt, separator, retry_prompt = load_prompt(
            "history_compaction"
        ).partition("\n--- RETRY ---\n")
        if not separator:
            raise ValueError("history_compaction prompt requires a retry section")
        while size:
            original = memory.queries[start : start + size]
            old = []
            for query in original:
                item = {
                    key: copy.deepcopy(query[key])
                    for key in (
                        "decision_id",
                        "case_id",
                        "status",
                        "error",
                        "feedback",
                        "card_refs",
                        "page",
                        "memory_changes",
                        "visible_until_exclusive",
                    )
                    if query.get(key) is not None
                }
                item["action"] = copy.deepcopy(
                    query.get("resolved_action")
                    or (query.get("requested_decision") or {}).get("action")
                )
                item["decision_summary"] = (query.get("requested_decision") or {}).get(
                    "decision_summary"
                )
                if query.get("result_ref"):
                    saved_result = hydrate(
                        Path(self.output), {"$artifact": query["result_ref"]}
                    )
                    if (
                        query.get("display_limit")
                        and saved_result.get("status") == "ok"
                    ):
                        saved_result = (
                            memory.present_result(saved_result, query["display_limit"])
                            if query["tool"] == "read_memory"
                            else env.present_result(
                                saved_result, item["action"], query["display_limit"]
                            )
                        )
                    item["result"] = saved_result.get("payload", {})
                old.append(item)
            messages = [
                {
                    "role": "system",
                    "content": summary_prompt
                    + "\nResponse schema: "
                    + canonical(schema),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        deduplicate_records(
                            model_view(
                                {
                                    "retained_context": getattr(
                                        self.builder, "retained_context", {}
                                    ),
                                    "previous_summary": prior.get("text"),
                                    "actions": old,
                                }
                            ),
                        ),
                        ensure_ascii=False,
                    ),
                },
            ]
            count = (
                self.builder.message_counter(messages)
                if self.builder.message_counter
                else self.builder.count(json.dumps(messages))
            )
            if count <= self.builder.compaction_token_budget:
                break
            size //= 2
        if not size:
            return False
        for _ in range(env.task.budgets.consecutive_rejection_limit):
            if not env.invocation():
                return False
            output = self.policy.act(
                {
                    "messages": messages,
                    "decision_schema": schema,
                    "max_output_tokens": self.builder.compaction_max_output_tokens,
                }
            )
            if not env.record_input_tokens(output.usage.get("input_tokens", 0)):
                return False
            error = None
            try:
                jsonschema.validate(output.decision, schema)
            except jsonschema.ValidationError as exc:
                error = public_validation_error(exc, prefix=())
                # 适配层失败标记优先于 schema 错误；不能把截断或服务异常说成缺 summary。
                response = output.decision
                if isinstance(response, dict):
                    if "invalid_truncated_response" in response:
                        error = "Output was truncated at the generation limit."
                    elif "invalid_provider_model" in response:
                        error = "The service returned a model different from the configured model."
                    elif "invalid_finish_reason" in response:
                        error = "The service did not finish normally: " + canonical(
                            response["invalid_finish_reason"]
                        )
                    elif "invalid_raw_response" in response:
                        raw = response["invalid_raw_response"]
                        if isinstance(raw, str):
                            try:
                                json.loads(raw)
                                error = "The response must be a JSON object, not a scalar or array."
                            except json.JSONDecodeError as parse_error:
                                error = (
                                    f"JSON parse error at line {parse_error.lineno}, "
                                    f"column {parse_error.colno}: {parse_error.msg}."
                                )
                        else:
                            error = "The service did not return JSON text."
            valid = error is None
            end = start + size
            run.recorder.append(
                "context_compaction",
                {
                    "source_hash": digest(memory.queries[:end]),
                    "first_decision_id": memory.queries[0].get("decision_id"),
                    "last_decision_id": old[-1].get("decision_id"),
                    "messages": messages,
                    "raw_response": output.raw_response,
                    "response": output.decision,
                    "usage": output.usage,
                    "accepted": valid,
                    **({"error": error} if error else {}),
                },
            )
            if valid:
                memory.summaries["history"] = {
                    "count": end,
                    "source_hash": digest(memory.queries[:end]),
                    "first_decision_id": memory.queries[0].get("decision_id"),
                    "last_decision_id": old[-1].get("decision_id"),
                    "text": output.decision["summary"],
                }
                return True
            # 重试必须带上失败反馈；不重放可能已耗尽输出预算的原始推理。
            # 只修正输出要求，原历史、来源哈希及正式记忆保持不变。
            messages = [
                *messages[:2],
                {
                    "role": "user",
                    "content": retry_prompt.replace("{{error}}", error),
                },
            ]
            count = (
                self.builder.message_counter(messages)
                if self.builder.message_counter
                else self.builder.count(json.dumps(messages))
            )
            if count > self.builder.compaction_token_budget:
                return False
        return False

    # 输入：error：待分类或向调用方传播的异常。
    # 返回：含 rpc_method/rpc_code 的字典；异常没有这些稳定字段时返回空字典。
    @staticmethod
    def _rpc_error_fields(error):
        """只记录接口与固定错误码，首错误定位不依赖另存完整报文。"""
        method, code = getattr(error, "method", None), getattr(error, "code", None)
        return (
            {"rpc_method": method, "rpc_code": code}
            if isinstance(method, str) and isinstance(code, str)
            else {}
        )

    # 输入：reason：状态转换、拒绝或停止的原因。
    #       original：待分类或向调用方传播的异常。
    # 返回：正常停止后的观察字典；清理也失败时继续抛出首个执行异常。
    def _error_observation(self, reason, original):
        """尝试正常停止；远端不可用时保留首异常，不伪造完成或检查点。"""
        try:
            if not self.env.done:
                self.env.stop(reason)
            return self.env.observe()
        except Exception as cleanup:
            logger.exception("Episode error cleanup failed")
            raise original from cleanup

    # 输入：run：当前运行的状态集合或实验目录。
    #       decision：已解析的动作信封或当前待校验的模型决策。
    #       response：模型原始提议或服务响应，不应在补全时原地改写。
    #       result：本次工具／模型／阶段的实际返回值。
    #       parent：所属上下文或父事件的引用。
    #       policy_meta：模型或工具实际返回的用量统计。
    #       started：单调时钟起点，用于计算耗时。
    #       context_seconds：实际耗时，单位为秒。
    #       policy_seconds：实际耗时，单位为秒。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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
                alerts = [op for op in decision.memory_ops if op.op == "manage_alert"]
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

    # 用途：提交已经预检的记忆操作，记录前后版本及实际变更，随后才允许工具执行。
    # 输入：run：当前运行的状态集合或实验目录。
    #       decision：已解析的动作信封或当前待校验的模型决策。
    #       context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    #       parent：所属上下文或父事件的引用。
    # 返回：本次 notes/tasks/alerts 变更的 kind、record_id、case_id 及可选 state 列表。
    def _commit_memory(self, run, decision, context, parent):
        memory, recorder, env = run.memory, run.recorder, self.env
        prior = memory.version
        before = {
            name: copy.deepcopy(getattr(memory, name))
            for name in ("notes", "tasks", "alerts")
            if decision.memory_ops
        }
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

        return [
            {
                "kind": name,
                "record_id": key,
                "case_id": value["case_id"],
                **({"state": value["state"]} if "state" in value else {}),
            }
            for name, prior_records in before.items()
            for key, value in getattr(memory, name).items()
            if prior_records.get(key) != value
        ]

    # 用途：保存工具原始反馈和卡片引用，并将环境已产生的观察接入调查记忆。
    # 输入：run：当前运行的状态集合或实验目录。
    #       result：本次工具／模型／阶段的实际返回值。
    #       parent：所属上下文或父事件的引用。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def _ingest_result(self, run, result, parent):
        env, memory, recorder = self.env, run.memory, run.recorder
        if result:
            recorder.append("tool", result.model_dump(), parent)
            memory.ingest(env)
            recorder.append(
                "cards",
                {
                    "evidence": [
                        env.evidence[x].model_dump() for x in result.evidence_card_ids
                    ],
                    "anomalies": [
                        env.anomalies[x].model_dump() for x in result.anomaly_card_ids
                    ],
                },
                parent,
            )

    # 用途：捕获环境、调查记忆、策略和 Loop 状态，同步引用产物后持久保存已提交事件前缀。
    # 输入：run：当前运行的状态集合或实验目录。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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
            "loop_control": run.loop_control.snapshot(),
        }

        for name in ("observations", "responses", "records", "contexts"):
            folder = Path(self.output) / name
            if folder.is_dir():
                sync_directory(folder)
        # 检查点是已提交事实边界；推进下一窗口必须晚于此处成功返回。
        durable_json(Path(self.output) / "state/checkpoint.json", state)
        if self.retain_checkpoints:
            durable_json(
                Path(self.output) / "state/checkpoints" / (digest(state)[7:] + ".json"),
                state,
            )

    # 输入：run：当前运行的状态集合或实验目录。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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
            run.recorder.append(
                "window_opened", {"window": run.observation.get("window"), "wake": wake}
            )

    # 用途：每个公开窗口结束时仅输出一次模型摘要，输出行为不构成模型决策。
    # 输入：run：当前运行的状态集合或实验目录。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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
    # 用途：由事件统计与当前环境／记忆生成调查报告、运行身份和系统指标。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       run：当前运行的状态集合或实验目录。
    #       events：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
    # 返回：(reports, result)：三个可写报告及完整内存结果；真实磁盘写入由 _finish_run 完成。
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
            analytical_tool_calls=categories["detector"] + categories["provenance"],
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

    # 用途：根据真实事件和当前状态生成收尾报告，通过事件记录器写入对应结果文件。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       run：当前运行的状态集合或实验目录。
    # 返回：result。
    def _finish_run(self, task, run):
        self._print_window_summary(run)
        events = run.recorder.read()
        reports, result = self._build_reports(task, run, events)
        for name, report in reports.items():
            run.recorder.write(name, report)
        return result

    # 用途：从事件类型分别累计模型用量、记忆写入数、上下文耗时及工具耗时，避免重复计数。
    # 输入：events：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
    # 返回：usage、memory_write_operations、context_seconds、policy_seconds、tool_timings
    # 的汇总映射。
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
