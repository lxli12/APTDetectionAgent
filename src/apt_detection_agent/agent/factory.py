"""组件装配入口：配置选择实现，Runner 不参与模型和存储初始化。"""

from collections.abc import Mapping
from contextlib import ExitStack
from types import SimpleNamespace
import json
import os
import urllib.request
from pathlib import Path

import yaml

from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoTokenizer

from apt_detection_agent.agent.agent import APTDetectionAgent
from apt_detection_agent.agent.context import ContextBuilder, JSONFormatter
from apt_detection_agent.agent.memory.memory import MemoryController, RetrievalConfig
from apt_detection_agent.agent.memory.retrieval import Scheduler
from apt_detection_agent.agent.memory.triggers import TriggerLimits
from apt_detection_agent.agent.policy import APIClient
from apt_detection_agent.models.providers import provider_generation
from apt_detection_agent.models.templates import render_chat, template_options
from apt_detection_agent.agent.validation import ActionValidator
from apt_detection_agent.agent.tool_route import FilterAgent
from apt_detection_agent.agent.vllm import VLLMPolicy, load_vllm_resources, local_execution_policy
from apt_detection_agent.environment.apt_env import build_environment
from apt_detection_agent.utils.configuration import MethodPaths, agent_defaults, context_settings, context_budgets, ablation_settings
from apt_detection_agent.utils.storage import atomic_json


class MemorySettings(BaseModel):
    """约束记忆检索和触发器的装配参数。"""

    model_config = ConfigDict(extra="forbid")
    trigger_limits: TriggerLimits = Field(default_factory=TriggerLimits)
    retrieval: RetrievalConfig = Field(default_factory=lambda: RetrievalConfig.model_validate(agent_defaults()["memory"]["retrieval"]))


def get_model(config, *, output=None, log_path=None):
    """API使用远程客户端，本地模型使用自管或独立共享的vLLM服务。"""
    kind = config["policy"].get("kind", "api")
    components = _context_components(config)
    if kind == "local":
        if config["policy"]["backend"] != "vllm":
            raise ValueError("UNAVAILABLE: local inference requires 'vllm', prepare a new vLLM experiment.")
        if output is None:
            raise ValueError("INVALID_ARGUMENT: local inference requires an output directory for its vLLM service.")
        return _vllm_model(config, components, output, log_path=log_path)
    if kind == "api":
        return _api_model(config, components)
    raise ValueError("unknown model kind: " + kind)


def get_environment(config, task, *, detector_gpu=None):
    """加载冻结 detector 并构建窗口环境。"""
    return build_environment(config, task, detector_gpu=detector_gpu)[0]


def get_context_builder(config, tokenizer, model_config):
    """为外部推理后端复用相同的容量计算、模板计数及上下文装配。"""
    builder, _ = resolve_context(config, config["policy"], tokenizer, SimpleNamespace(config=model_config), **_context_components(config))
    return builder


def get_agent(config, *, env, policy, output, builder, memory_factory=None, filter_agent_gpu=None):
    """保留 MemoryFactory 接口便于消融替换，不暴露没有备选实现的 kind。"""
    builder.ablations = ablation_settings(config.get("ablations"))
    with ExitStack() as cleanup:
        cleanup.callback(env.close)
        cleanup.callback(policy.close)
        route = get_tool_route(config, policy, builder, output, filter_agent_gpu=filter_agent_gpu)
        if route:
            cleanup.callback(route.close)
        env.tool_route = route
        options = MemorySettings.model_validate(config.get("memory", {})).model_dump()
        if memory_factory is None:

            def memory_factory(run_id, partition):
                """为每次调查建立独立记忆。"""
                return MemoryController(run_id, partition, **options)

        agent = APTDetectionAgent(
            env=env,
            policy=policy,
            output=output,
            context_builder=builder,
            memory_factory=memory_factory,
            validator=ActionValidator(),
            ablations=config.get("ablations"),
            memory_config=options,
            reviewer_agent=config.get("reviewer_agent"),
            model_name=config.get("model_name"),
        )
        cleanup.pop_all()
        return agent


def get_tool_route(config, policy, builder, output, *, filter_agent_gpu=None):
    """装配明确启用的filter-agent，兼容服务复用且独立派生请求预算。"""
    filter_config = config.get("filter_agent")
    if not filter_config or ablation_settings(config.get("ablations"))["no_filter_agent"]:
        return None
    if filter_config["policy"].get("wire_model", "").lower().startswith("glm-5.3"):
        raise ValueError("Filter agent selection requires a model that supports disabling thinking.")
    local = filter_config["policy"]["kind"] == "local"
    options = local_execution_policy(filter_config["policy"], filter_agent_gpu) if local else filter_config["policy"]
    base = {k: v for k, v in getattr(policy, "options", config["policy"]).items() if k != "max_tokens"}
    target = {k: v for k, v in options.items() if k != "max_tokens"}
    shared = target == base and filter_config["context"]["context_window_tokens"] <= builder.model_context["context_window"]
    paths = MethodPaths(Path(output), "filter-agent")
    service = json.loads(os.environ["APT_FILTER_AGENT_SERVICE"]) if local and os.environ.get("APT_FILTER_AGENT_SERVICE") else None
    if service:
        tokenizer, model_config = load_vllm_resources(options)
        child_builder = get_context_builder(filter_config, tokenizer, model_config)
        if service["model_name"] != filter_config["model_name"] or service["policy"] != filter_config["policy"] or service["context_window"] < child_builder.model_context["context_window"]:
            raise ValueError("STATE_CONFLICT: filter-agent service differs from the frozen rollout configuration.")
        child = APIClient(
            base_url=service["base_url"],
            model=service["served_model"],
            snapshot=service["served_model"],
            reported_model=service["served_model"],
            api_key_env="",
            max_tokens=child_builder.model_context["max_output_tokens"],
            temperature=options.get("temperature", agent_defaults()["generation"]["temperature"]),
            non_thinking_generation_options=options.get("non_thinking_generation_options"),
            request_timeout_seconds=options["vllm"]["request_timeout_seconds"],
            supports_seed=True,
            summary_response_mode="json_schema",
            generation_options={**options.get("generation_options", {}), "chat_template_kwargs": child_builder.model_context["chat_template_kwargs"], "stop_token_ids": service["stop_token_ids"], "ignore_eos": False},
        )
        shared = False
    elif shared:
        if local:
            tokenizer, model_config = load_vllm_resources(options)
            child_builder = get_context_builder(filter_config, tokenizer, model_config)
        else:
            child_builder, _ = resolve_context(filter_config, options, **_context_components(filter_config))
        child = policy
    else:
        child, child_builder = get_model({**filter_config, "policy": options}, output=paths.runtime)
    try:
        paths.results.mkdir(parents=True, exist_ok=True)
        (paths.results / "config.yaml").write_text(yaml.safe_dump(filter_config, allow_unicode=True, sort_keys=False))
        atomic_json(paths.runtime / "execution.json", {"llm": filter_agent_gpu if local else None, "service_shared": shared, "external_service": bool(service) or bool(options.get("vllm", {}).get("service_url"))})
        return FilterAgent(child, child_builder, output, filter_config, shared=shared)
    except Exception:
        if not shared:
            child.close()
        raise


def resolve_context(config, policy_config, tokenizer=None, model=None, **components):
    """解析模型元数据与实验覆盖值，返回 builder 和实际输出上限。

    API /models 不保证提供容量字段；缺失时要求配置 model_info，绝不猜容量。
    本地按实际 chat template 计数；API 可使用独立 tokenizer 并记录计数方式。
    """
    if config.keys() & {"context_budget", "context_limits"}:
        raise ValueError("use context.max_input_tokens, not top-level context aliases")
    options = context_settings(config.get("context"))
    defaults = agent_defaults()["context"]
    allowed = {
        "context_window_tokens",
        "output_ratio",
        "input_fill_ratio",
        "estimate_bytes_per_token",
        "max_input_tokens",
        "max_output_tokens",
        "model_info",
        "tokenizer",
        "safety_margin_tokens",
        "compaction",
        "model_info_timeout_seconds",
        "estimated_message_overhead_tokens",
        "estimated_reply_overhead_tokens",
    }
    if set(options) - allowed:
        raise ValueError("unknown context configuration fields")
    model_info_timeout = options.get("model_info_timeout_seconds", defaults["model_info_timeout_seconds"])
    if type(model_info_timeout) not in (int, float) or not 0 < model_info_timeout < float("inf"):
        raise ValueError("model_info_timeout_seconds must be finite and positive")
    message_overhead = options.get("estimated_message_overhead_tokens", defaults["estimated_message_overhead_tokens"])
    reply_overhead = options.get("estimated_reply_overhead_tokens", defaults["estimated_reply_overhead_tokens"])
    if any(type(v) is not int or v < 0 for v in (message_overhead, reply_overhead)):
        raise ValueError("estimated token overheads must be nonnegative integers")
    info = dict(options.get("model_info") or {})
    source = "config.model_info"
    if not info:
        if model is not None:
            model_config = model.config
            text_config = getattr(model_config, "text_config", model_config)
            info = {"context_window": getattr(text_config, "max_position_embeddings", None)}
            source = "model.config"
        else:
            url = policy_config["base_url"].rstrip("/") + "/models"
            request = urllib.request.Request(url, headers={"Authorization": "Bearer " + os.environ[policy_config["api_key_env"]]})
            with urllib.request.urlopen(request, timeout=model_info_timeout) as response:
                records = json.load(response)["data"]
            name = policy_config.get("wire_model") or policy_config.get("snapshot") or policy_config["model"]
            info = next((row for row in records if row["id"] == name), {})
            source = url
    capacity = info.get("context_window")
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("model context window unavailable; configure context.model_info.context_window")
    options = context_budgets(options, capacity)
    output = options.get("max_output_tokens")
    if output is None:
        output = policy_config.get("max_tokens")
    if output is None:
        output = info.get("max_output_tokens")
    margin = options.get("safety_margin_tokens", defaults["safety_margin_tokens"])
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("model context window unavailable; configure context.model_info.context_window")
    if type(output) is not int or output <= 0:
        raise ValueError("model output limit unavailable; configure context.max_output_tokens")
    if type(margin) is not int or margin < 0:
        raise ValueError("safety_margin_tokens must be nonnegative")
    if info.get("max_output_tokens") and output > info["max_output_tokens"]:
        raise ValueError("output override exceeds model limit")
    configured_capacity = options.get("context_window_tokens", defaults["context_window_tokens"])
    if type(configured_capacity) is not int or configured_capacity <= 0:
        raise ValueError("context_window_tokens must be a positive integer")
    capacity = min(capacity, configured_capacity)
    available = capacity - output - margin
    input_limit = options.get("max_input_tokens")
    if input_limit is None:
        input_limit = available
    if type(input_limit) is not int or not 0 < input_limit <= available:
        raise ValueError("input + output + safety margin exceeds model context window")
    token_options = dict(options.get("tokenizer") or {})
    backend = token_options.get("backend", "huggingface")
    if set(token_options) - {"backend", "name", "revision", "chat_template_kwargs"}:
        raise ValueError("unknown tokenizer configuration fields")
    if model is not None and (
        backend != "huggingface" or (token_options.get("name") and token_options["name"] != getattr(tokenizer, "name_or_path", None))
    ):
        raise ValueError("local context must use the actual policy/training tokenizer")
    if backend == "huggingface":
        if tokenizer is None or (model is None and token_options.get("name")):
            name = token_options.get("name") or policy_config.get("model_path")
            if not name:
                raise ValueError("API context requires an explicit tokenizer.name")
            tokenizer = AutoTokenizer.from_pretrained(name, revision=token_options.get("revision"), trust_remote_code=False)
        name = getattr(tokenizer, "name_or_path", token_options.get("name", "local"))
        kwargs = token_options.get("chat_template_kwargs", defaults["tokenizer"]["chat_template_kwargs"])
        if model is not None:
            allowed = {"enable_thinking"}
            levels = policy_config.get("reasoning_effort_levels") or ()
            if "reasoning_effort" in kwargs:
                allowed.add("reasoning_effort")
                if kwargs["reasoning_effort"] not in levels:
                    raise ValueError("local context reasoning_effort must be declared by the model")
            if "preserve_thinking" in kwargs:
                if not levels:
                    raise ValueError("local context preserve_thinking requires declared reasoning effort")
                allowed.add("preserve_thinking")
                if type(kwargs["preserve_thinking"]) is not bool:
                    raise ValueError("local context preserve_thinking must be boolean")
            if set(kwargs) - allowed or type(kwargs.get("enable_thinking")) is not bool:
                raise ValueError("local context template requires boolean enable_thinking and declared reasoning effort")
        if getattr(tokenizer, "chat_template", None):

            def counter(messages, thinking=None, tools=None):
                """用实际聊天模板计数，本地摘要同步使用关闭思考的模板。"""
                encoded = render_chat(tokenizer, messages, template_options(kwargs, thinking) if model is not None else kwargs, tokenize=True, tools=tools, local=model is not None)
                # 新版分词器可能返回 BatchEncoding；计数输入 token，不能计数字段数。
                return len(encoded["input_ids"] if isinstance(encoded, Mapping) else encoded)

            method = "huggingface_chat_template"
        else:
            if model is not None:
                raise ValueError("local tokenizer has no chat template")

            def counter(messages, thinking=None, tools=None):
                """无聊天模板时按内容分词，并计入配置的消息包装估算。"""
                return (
                    sum(len(tokenizer.encode(m["content"], add_special_tokens=False)) + message_overhead for m in messages)
                    + (len(tokenizer.encode(json.dumps(tools), add_special_tokens=False)) if tools else 0)
                    + reply_overhead
                )

            method = "huggingface_content_estimate"
    elif backend == "tiktoken":
        import tiktoken

        name = token_options.get("name")
        if not name:
            raise ValueError("tiktoken requires an explicit encoding name")
        encoder = tiktoken.get_encoding(name)

        def counter(messages, thinking=None, tools=None):
            """按指定tiktoken编码计数，并计入配置的消息包装估算。"""
            return (
                sum(len(encoder.encode(m["content"], disallowed_special=())) + message_overhead for m in messages)
                + (len(encoder.encode(json.dumps(tools), disallowed_special=())) if tools else 0)
                + reply_overhead
            )

        method = "tiktoken_content_estimate"
    else:
        raise ValueError("tokenizer backend must be huggingface or tiktoken")

    def count_text(text):
        """对组件与摘要正文使用同一模型的真实分词计数。"""
        return (
            len(tokenizer.encode(text, add_special_tokens=False))
            if backend == "huggingface"
            else len(encoder.encode(text, disallowed_special=()))
        )

    resolved = {
        "context_window": capacity,
        "input_fill_ratio": options["input_fill_ratio"],
        "estimate_bytes_per_token": options["estimate_bytes_per_token"],
        "max_input_tokens": input_limit,
        "max_output_tokens": output,
        "safety_margin_tokens": margin,
        "metadata_source": source,
        "model_info_timeout_seconds": model_info_timeout,
        "estimated_message_overhead_tokens": message_overhead,
        "estimated_reply_overhead_tokens": reply_overhead,
        "tokenizer": name,
        "tokenizer_revision": token_options.get("revision"),
        "count_method": method,
        "chat_template_kwargs": token_options.get("chat_template_kwargs", defaults["tokenizer"]["chat_template_kwargs"]),
    }
    return (
        ContextBuilder(
            input_limit,
            message_counter=counter,
            token_counter=count_text,
            model_context=resolved,
            compaction=options["compaction"],
            compaction_identity=(config.get("context") or {}).get("compaction"),
            **components,
        ),
        output,
    )


def _context_components(config):
    """装配上下文调度、格式化及消融开关。"""
    ablations = ablation_settings(config.get("ablations"))
    return {
        "scheduler": Scheduler(),
        "formatter": JSONFormatter(deduplicate=not ablations["no_context_deduplication"]),
        "ablations": ablations,
    }


def _vllm_model(config, context_components, output, *, log_path=None):
    """仅加载元数据与分词器，按相同预算启动项目管理的vLLM服务。"""
    options = config["policy"]
    tokenizer, model_config = load_vllm_resources(options)
    builder, output_limit = resolve_context(config, options, tokenizer, SimpleNamespace(config=model_config), **context_components)
    return VLLMPolicy(options, builder, output_limit, output, tokenizer, model_config, log_path=log_path), builder


def _api_model(config, context_components):
    """装配 API 策略并统一输入输出额度。"""
    options = dict(config["policy"])
    options.pop("kind", None)
    builder, output_limit = resolve_context(config, options, **context_components)
    options["max_tokens"] = output_limit
    thinking = builder.model_context["chat_template_kwargs"]["enable_thinking"]
    parameter = options.pop("thinking_parameter")
    options["generation_options"] = provider_generation(options.get("generation_options", {}), parameter, thinking)
    return APIClient(**options), builder
