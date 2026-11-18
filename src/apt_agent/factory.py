"""组件装配入口：配置选择实现，Runner 不参与模型和存储初始化。"""

# 模块关系：组件装配入口：配置选择实现，Runner 不参与模型和存储初始化。

from contextlib import ExitStack

from pydantic import BaseModel, ConfigDict, Field

from apt_agent.agent import APTDetectionAgent
from apt_agent.context import JSONFormatter, resolve_context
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
