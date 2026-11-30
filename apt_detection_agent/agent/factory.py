"""组件装配入口：配置选择实现，Runner 不参与模型和存储初始化。"""

from collections.abc import Mapping
from contextlib import ExitStack
from types import SimpleNamespace
import json
import os
import urllib.request

from pydantic import BaseModel, ConfigDict, Field
import tiktoken
from transformers import AutoTokenizer

from apt_detection_agent.agent.agent import APTDetectionAgent
from apt_detection_agent.agent.context import ContextBuilder, JSONFormatter
from apt_detection_agent.agent.memory.memory import MemoryController, RetrievalConfig
from apt_detection_agent.agent.memory.retrieval import Scheduler
from apt_detection_agent.agent.memory.triggers import TriggerLimits
from apt_detection_agent.agent.policy import APIClient, LocalPolicy, load_local_policy
from apt_detection_agent.agent.validation import ActionValidator
from apt_detection_agent.environment.apt_env import build_environment
from apt_detection_agent.utils.configuration import agent_defaults, context_settings


class MemorySettings(BaseModel):
    """约束记忆检索和触发器的装配参数。"""

    model_config = ConfigDict(extra="forbid")
    trigger_limits: TriggerLimits = Field(default_factory=TriggerLimits)
    retrieval: RetrievalConfig = Field(
        default_factory=lambda: RetrievalConfig.model_validate(
            agent_defaults()["memory"]["retrieval"]
        )
    )


def get_model(config, *, resources=None):
    """策略通过同一 Model 接口提供生成，Context 配置独立控制消融。"""
    kind = config["policy"].get("kind", "api")
    constructors = {"api": _api_model, "local": _local_model}
    if kind not in constructors:
        raise ValueError("unknown model kind: " + kind)
    return constructors[kind](config, _context_components(config), resources=resources)


def get_environment(config, task):
    """加载冻结 detector 并构建窗口环境。"""
    return build_environment(config, task)[0]


def get_context_builder(config, tokenizer, model_config):
    """为外部推理后端复用相同的容量计算、模板计数及上下文装配。"""
    builder, _ = resolve_context(
        config,
        config["policy"],
        tokenizer,
        SimpleNamespace(config=model_config),
        **_context_components(config),
    )
    return builder


def get_agent(config, *, env, policy, output, builder, memory_factory=None):
    """保留 MemoryFactory 接口便于消融替换，不暴露没有备选实现的 kind。"""
    for name, value in config.get("ablations", {}).items():
        if (
            name
            not in {
                "disable_memory",
                "disable_detector",
                "disable_history",
                "disable_compaction",
            }
            or type(value) is not bool
        ):
            raise ValueError("unknown ablation settings")
        setattr(builder, name, value)
    with ExitStack() as cleanup:
        cleanup.callback(env.close)
        cleanup.callback(policy.close)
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
            model_name=config.get("model_name"),
        )
        cleanup.pop_all()
        return agent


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
    model_info_timeout = options.get(
        "model_info_timeout_seconds", defaults["model_info_timeout_seconds"]
    )
    if type(model_info_timeout) not in (
        int,
        float,
    ) or not 0 < model_info_timeout < float("inf"):
        raise ValueError("model_info_timeout_seconds must be finite and positive")
    message_overhead = options.get(
        "estimated_message_overhead_tokens",
        defaults["estimated_message_overhead_tokens"],
    )
    reply_overhead = options.get(
        "estimated_reply_overhead_tokens", defaults["estimated_reply_overhead_tokens"]
    )
    if any(type(v) is not int or v < 0 for v in (message_overhead, reply_overhead)):
        raise ValueError("estimated token overheads must be nonnegative integers")
    info = dict(options.get("model_info") or {})
    source = "config.model_info"
    if not info:
        if model is not None:
            model_config = model.config
            text_config = getattr(model_config, "text_config", model_config)
            info = {
                "context_window": getattr(text_config, "max_position_embeddings", None)
            }
            source = "model.config"
        else:
            url = policy_config["base_url"].rstrip("/") + "/models"
            request = urllib.request.Request(
                url,
                headers={
                    "Authorization": "Bearer "
                    + os.environ[policy_config["api_key_env"]]
                },
            )
            with urllib.request.urlopen(
                request, timeout=model_info_timeout
            ) as response:
                records = json.load(response)["data"]
            name = (
                policy_config.get("wire_model")
                or policy_config.get("snapshot")
                or policy_config["model"]
            )
            info = next((row for row in records if row["id"] == name), {})
            source = url
    capacity = info.get("context_window")
    output = options.get("max_output_tokens")
    if output is None:
        output = policy_config.get("max_tokens", policy_config.get("max_new_tokens"))
    if output is None:
        output = info.get("max_output_tokens")
    margin = options.get("safety_margin_tokens", defaults["safety_margin_tokens"])
    if type(capacity) is not int or capacity <= 0:
        raise ValueError(
            "model context window unavailable; configure context.model_info.context_window"
        )
    if type(output) is not int or output <= 0:
        raise ValueError(
            "model output limit unavailable; configure context.max_output_tokens"
        )
    if type(margin) is not int or margin < 0:
        raise ValueError("safety_margin_tokens must be nonnegative")
    if info.get("max_output_tokens") and output > info["max_output_tokens"]:
        raise ValueError("output override exceeds model limit")
    configured_capacity = options.get(
        "context_window_tokens", defaults["context_window_tokens"]
    )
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
        backend != "huggingface"
        or (
            token_options.get("name")
            and token_options["name"] != getattr(tokenizer, "name_or_path", None)
        )
    ):
        raise ValueError("local context must use the actual policy/training tokenizer")
    if backend == "huggingface":
        if tokenizer is None or (model is None and token_options.get("name")):
            name = token_options.get("name") or policy_config.get("model_path")
            if not name:
                raise ValueError("API context requires an explicit tokenizer.name")
            tokenizer = AutoTokenizer.from_pretrained(
                name,
                revision=token_options.get("revision"),
                trust_remote_code=False,
            )
        name = getattr(tokenizer, "name_or_path", token_options.get("name", "local"))
        kwargs = token_options.get(
            "chat_template_kwargs", defaults["tokenizer"]["chat_template_kwargs"]
        )
        if model is not None and (
            set(kwargs) != {"enable_thinking"}
            or type(kwargs["enable_thinking"]) is not bool
        ):
            raise ValueError("local context template requires boolean enable_thinking")
        if getattr(tokenizer, "chat_template", None):

            def counter(messages):
                """按实际分词方式统计完整消息输入长度。"""
                encoded = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    **kwargs,
                )
                # 新版分词器可能返回 BatchEncoding；计数输入 token，不能计数字段数。
                return len(
                    encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
                )

            method = "huggingface_chat_template"
        else:
            if model is not None:
                raise ValueError("local tokenizer has no chat template")

            def counter(messages):
                """按实际分词方式统计完整消息输入长度。"""
                return (
                    sum(
                        len(tokenizer.encode(m["content"], add_special_tokens=False))
                        + message_overhead
                        for m in messages
                    )
                    + reply_overhead
                )

            method = "huggingface_content_estimate"
    elif backend == "tiktoken":
        name = token_options.get("name")
        if not name:
            raise ValueError("tiktoken requires an explicit encoding name")
        encoder = tiktoken.get_encoding(name)

        def counter(messages):
            """按实际分词方式统计完整消息输入长度。"""
            return (
                sum(
                    len(encoder.encode(m["content"], disallowed_special=()))
                    + message_overhead
                    for m in messages
                )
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
        "chat_template_kwargs": token_options.get(
            "chat_template_kwargs",
            defaults["tokenizer"]["chat_template_kwargs"],
        ),
    }
    return (
        ContextBuilder(
            input_limit,
            message_counter=counter,
            token_counter=count_text,
            model_context=resolved,
            compaction=options["compaction"],
            **components,
        ),
        output,
    )


def _context_components(config):
    """装配上下文调度、格式化及消融开关。"""
    return {
        "scheduler": Scheduler(),
        "formatter": JSONFormatter(),
        **{
            name: config.get("ablations", {}).get(name, False)
            for name in (
                "disable_memory",
                "disable_detector",
                "disable_history",
                "disable_compaction",
            )
        },
    }


def _local_model(config, context_components, resources=None):
    """装配本地策略及与实际分词器一致的上下文预算。"""
    options = dict(config["policy"])
    options.pop("kind", None)
    if resources is not None:
        model, tokenizer, policy_ref = resources
        builder, output_limit = resolve_context(
            config, options, tokenizer, model, **context_components
        )
        return (
            LocalPolicy(
                model,
                tokenizer,
                policy_ref,
                temperature=options.get(
                    "temperature", agent_defaults()["generation"]["temperature"]
                ),
                max_new_tokens=output_limit,
                enable_thinking=builder.model_context["chat_template_kwargs"][
                    "enable_thinking"
                ],
            ),
            builder,
        )
    policy, tokenizer = load_local_policy(options)
    builder, output_limit = resolve_context(
        config,
        {"max_new_tokens": policy.max_new_tokens, **options},
        tokenizer,
        policy.model,
        **context_components,
    )
    return (
        LocalPolicy(
            policy.model,
            tokenizer,
            policy.policy_ref,
            temperature=policy.temperature,
            max_new_tokens=output_limit,
            enable_thinking=builder.model_context["chat_template_kwargs"][
                "enable_thinking"
            ],
        ),
        builder,
    )


def _api_model(config, context_components, resources=None):
    """装配 API 策略并统一输入输出额度。"""
    options = dict(config["policy"])
    options.pop("kind", None)
    builder, output_limit = resolve_context(config, options, **context_components)
    options["max_tokens"] = output_limit
    thinking = builder.model_context["chat_template_kwargs"]["enable_thinking"]
    generation = dict(options.get("generation_options", {}))
    if "enable_thinking" in generation:
        generation["enable_thinking"] = thinking
    if "thinking" in generation:
        generation["thinking"] = {"type": "enabled" if thinking else "disabled"}
    options["generation_options"] = generation
    return APIClient(**options), builder
