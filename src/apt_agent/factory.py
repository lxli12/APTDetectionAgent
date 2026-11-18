"""组件装配入口：配置选择实现，Runner 不参与模型和存储初始化。"""

# 模块关系：组件装配入口：配置选择实现，Runner 不参与模型和存储初始化。

from contextlib import ExitStack
from collections.abc import Mapping
import json
import os
import urllib.request

from pydantic import BaseModel, ConfigDict, Field

from apt_agent.agent import APTDetectionAgent
from apt_agent.context import ContextBuilder, JSONFormatter
from apt_agent.memory import MemoryController
from apt_agent.memory.controller import RetrievalConfig
from apt_agent.memory.triggers import TriggerLimits
from apt_agent.memory.retrieval import Scheduler
from apt_agent.policy import APIClient, LocalPolicy, load_local_policy
from apt_agent.validation import ActionValidator
from env.environment import create_environment
from storage import agent_defaults


# 类型职责：统一装配调查记忆的检索与触发参数。
class MemorySettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # 字段：trigger_limits — 触发订阅和匹配的配置限制。
    trigger_limits: TriggerLimits = Field(default_factory=TriggerLimits)
    # 字段：retrieval — 记忆检索的 BM25 及片段展示配置。
    retrieval: RetrievalConfig = Field(
        default_factory=lambda: RetrievalConfig.model_validate(
            agent_defaults()["memory"]["retrieval"]
        )
    )


# 用途：装配本地策略和上下文预算；可复用调用方已加载的模型与分词器。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       context_components：上下文调度器、消息格式器和消融开关。
#       resources：调用方已加载的资源；允许复用模型和分词器；默认 None。
# 返回：(LocalPolicy, ContextBuilder)，两者使用同一实际输出预算与 thinking 选项。
def _local_model(config, context_components, resources=None):
    options = dict(config["policy"])
    options.pop("kind", None)
    if resources is not None:
        model, tokenizer, policy_hash = resources
        builder, output_limit = resolve_context(
            config, options, tokenizer, model, **context_components
        )
        return (
            LocalPolicy(
                model,
                tokenizer,
                policy_hash,
                seed=options.get("seed", 0),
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
            policy.policy_hash,
            seed=policy.seed,
            temperature=policy.temperature,
            max_new_tokens=output_limit,
            enable_thinking=builder.model_context["chat_template_kwargs"][
                "enable_thinking"
            ],
        ),
        builder,
    )


# 用途：装配 API 策略和上下文预算，将统一输出上限转成服务端的生成参数。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       context_components：上下文调度器、消息格式器和消融开关。
#       resources：调用方已加载的资源；允许复用模型和分词器；默认 None；本实现不读取此参数，保留统一回调／协议签名。
# 返回：(APIClient, ContextBuilder)，普通调用 max_tokens 来自统一 context 配置。
def _api_model(config, context_components, resources=None):
    options = dict(config["policy"])
    options.pop("kind", None)
    builder, output_limit = resolve_context(config, options, **context_components)
    options["max_tokens"] = output_limit
    return APIClient(**options), builder


# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       resources：调用方已加载的资源；允许复用模型和分词器；默认 None。
# 返回：(实现 Model 的策略, ContextBuilder)；未知 policy.kind 报错。
def get_model(config, *, resources=None):
    """策略通过同一 Model 接口提供生成，Context 配置独立控制消融。"""
    kind = config["policy"].get("kind", "api")
    constructors = {"api": _api_model, "local": _local_model}
    if kind not in constructors:
        raise ValueError("unknown model kind: " + kind)
    return constructors[kind](config, _context_components(config), resources=resources)


# 用途：构造调度器、消息格式器和四个消融开关，交给统一上下文装配入口。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：scheduler、formatter 和四个 disable_* 开关的注入参数。
def _context_components(config):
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


# 用途：按运行配置创建满足 Environment 合同的调查环境。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       task：一次调查任务，包含数据边界、身份、工具限制与总预算。
# 返回：已构造的环境实现，由调用方在任务开始时 reset。
def get_environment(config, task):
    return create_environment(config, task)


# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       env：实现 Environment 合同的当前调查环境。
#       policy：实现 Model 合同的生成策略。
#       output：本阶段的输出位置。
#       builder：构建上下文或阶段产物的注入组件／回调。
#       memory_factory：按运行 ID 和分区创建记忆实现的回调；默认 None。
# 返回：依赖已接通的 APTDetectionAgent；装配失败时释放 policy/env。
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

            # 用途：用本次已校验的记忆配置创建指定运行与分区的 MemoryController。
            # 输入：run_id：一次运行的唯一标识。
            #       partition：数据分区标识；不能与其他分区的资源混用。
            # 返回：MemoryController(run_id, partition, **options)。
            def memory_factory(run_id, partition):
                return MemoryController(run_id, partition, **options)

        agent = APTDetectionAgent(
            env=env,
            policy=policy,
            output=output,
            context_builder=builder,
            memory_factory=memory_factory,
            validator=ActionValidator(),
            ablations=config.get("ablations"),
            retain_checkpoints=config.get("artifacts", {}).get(
                "retain_checkpoints", False
            ),
            memory_config=options,
        )
        cleanup.pop_all()
        return agent


# 输入：provider：模型供应商配置，包含接口与版本身份。
# 返回：供应商配置对应的 policy_hash；不请求模型服务。
def api_policy_identity(provider):
    """教师计划只核对供应商配置身份，不加载分词器或请求网络。"""
    return APIClient(**provider).policy_hash


# 用途：读取实际模型容量与分词器能力，结合配置计算普通调用和摘要调用的预算并装配 ContextBuilder。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       policy_config：模型供应商或本地生成配置。
#       tokenizer：实际聊天模型的分词器，供模板与 token 计数使用；默认 None。
#       model：神经网络模型或服务端模型标识；具体类型由当前适配器决定；默认 None。
#       components：注入的上下文组件与消融参数。
# 返回：(builder, output_limit)：上下文构建器及普通动作输出上限；容量无法确定时拒绝猜测。
def resolve_context(config, policy_config, tokenizer=None, model=None, **components):
    """解析模型元数据与实验覆盖值，返回 builder 和实际输出上限。

    API /models 不保证提供容量字段；缺失时要求配置 model_info，绝不猜容量。
    本地按实际 chat template 计数；API 可使用独立 tokenizer 并记录计数方式。
    """
    if config.keys() & {"context_budget", "context_limits"}:
        raise ValueError("use context.max_input_tokens, not top-level context aliases")
    options = dict(config.get("context", {}))
    defaults = agent_defaults()["context"]
    allowed = {
        "context_window_tokens",
        "compaction_max_output_tokens",
        "max_input_tokens",
        "max_output_tokens",
        "model_info",
        "tokenizer",
        "safety_margin_tokens",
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
    compaction_output = options.get(
        "compaction_max_output_tokens", defaults["compaction_max_output_tokens"]
    )
    if (
        type(compaction_output) is not int
        or not 0 < compaction_output < capacity - margin
    ):
        raise ValueError(
            "compaction_max_output_tokens must fit the model context with its safety margin"
        )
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
            from transformers import AutoTokenizer

            name = token_options.get("name") or policy_config.get("model_path")
            if not name:
                raise ValueError("API context requires an explicit tokenizer.name")
            tokenizer = AutoTokenizer.from_pretrained(
                name,
                revision=token_options.get("revision"),
                trust_remote_code=False,
            )
        name = getattr(tokenizer, "name_or_path", token_options.get("name", "local"))
        kwargs = token_options.get("chat_template_kwargs", {"enable_thinking": False})
        if model is not None and (
            set(kwargs) != {"enable_thinking"}
            or type(kwargs["enable_thinking"]) is not bool
        ):
            raise ValueError("local context template requires boolean enable_thinking")
        if getattr(tokenizer, "chat_template", None):

            # 用途：使用当前分词器或已声明估算规则计算完整聊天消息的 token 数。
            # 输入：messages：完整聊天消息序列，含系统指令与用户数据。
            # 返回：len(encoded['input_ids'] if isinstance(encoded, Mapping) else
            # encoded)。
            def counter(messages):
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

            # 用途：使用当前分词器或已声明估算规则计算完整聊天消息的 token 数。
            # 输入：messages：完整聊天消息序列，含系统指令与用户数据。
            # 返回：sum((len(tokenizer.encode(m['content'], add_special_tokens=False)) +
            # message_overhead for m in messages)) + reply_overhead。
            def counter(messages):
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
        import tiktoken

        name = token_options.get("name")
        if not name:
            raise ValueError("tiktoken requires an explicit encoding name")
        encoder = tiktoken.get_encoding(name)

        # 用途：使用当前分词器或已声明估算规则计算完整聊天消息的 token 数。
        # 输入：messages：完整聊天消息序列，含系统指令与用户数据。
        # 返回：sum((len(encoder.encode(m['content'], disallowed_special=())) +
        # message_overhead for m in messages)) + reply_overhead。
        def counter(messages):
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
    resolved = {
        "context_window": capacity,
        "compaction_max_output_tokens": compaction_output,
        "compaction_input_tokens": min(
            input_limit, capacity - compaction_output - margin
        ),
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
            {"enable_thinking": False},
        ),
    }
    return (
        ContextBuilder(
            input_limit,
            message_counter=counter,
            model_context=resolved,
            **components,
        ),
        output,
    )
