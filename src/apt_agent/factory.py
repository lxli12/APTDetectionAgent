"""组件装配入口：配置选择实现，Runner 不参与模型和存储初始化。"""

from contextlib import ExitStack
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field

from apt_agent.agent import APTDetectionAgent
from apt_agent.context import JSONFormatter, resolve_context
from apt_agent.memory import MemoryController
from apt_agent.memory.retrieval import CaseRetriever, Scheduler
from apt_agent.policy import APIClient, LocalPolicy, load_local_policy
from apt_agent.validation import ActionValidator
from env.environment import create_environment
from storage import agent_defaults


class ComponentChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    options: dict = Field(default_factory=dict)


class Components(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent: ComponentChoice = Field(default_factory=lambda: ComponentChoice(kind="apt"))
    memory: ComponentChoice = Field(
        default_factory=lambda: ComponentChoice(kind="case")
    )
    retriever: ComponentChoice = Field(
        default_factory=lambda: ComponentChoice(kind="case")
    )
    scheduler: ComponentChoice = Field(
        default_factory=lambda: ComponentChoice(kind="priority")
    )
    formatter: ComponentChoice = Field(
        default_factory=lambda: ComponentChoice(kind="json")
    )


class ComponentRegistry:
    """每个装配入口可持有独立注册表，消融不会修改全局默认实现。"""

    def __init__(self):
        self._constructors: dict[str, dict[str, Callable]] = {}

    def register(self, category, name, constructor):
        entries = self._constructors.setdefault(category, {})
        if name in entries:
            raise ValueError(f"duplicate component: {category}/{name}")
        entries[name] = constructor

    def create(self, category, choice, **dependencies):
        constructor = self._constructors.get(category, {}).get(choice.kind)
        if constructor is None:
            raise ValueError(f"unknown component: {category}/{choice.kind}")
        if choice.options.keys() & dependencies.keys():
            raise ValueError("component options cannot override injected dependencies")
        return constructor(**choice.options, **dependencies)


def default_components():
    registry = ComponentRegistry()
    for category, name, constructor in (
        ("agent", "apt", APTDetectionAgent),
        ("model", "api", _api_model),
        ("model", "local", _local_model),
        ("environment", "runtime", create_environment),
        ("memory", "case", MemoryController),
        ("retriever", "case", CaseRetriever),
        ("scheduler", "priority", Scheduler),
        ("formatter", "json", JSONFormatter),
    ):
        registry.register(category, name, constructor)
    return registry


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


def _api_model(config, context_components, resources=None):
    options = dict(config["policy"])
    options.pop("kind", None)
    builder, output_limit = resolve_context(config, options, **context_components)
    options["max_tokens"] = output_limit
    return APIClient(**options), builder


def get_model(config, registry=None, *, resources=None):
    """模型工厂返回策略及匹配其 tokenizer/容量的 ContextBuilder。"""
    registry = registry or default_components()
    return registry.create(
        "model",
        ComponentChoice(kind=config["policy"].get("kind", "api")),
        config=config,
        context_components=_context_components(config, registry),
        resources=resources,
    )


def _context_components(config, registry):
    choices = Components.model_validate(config.get("components", {}))
    return {
        "retriever": registry.create("retriever", choices.retriever),
        "scheduler": registry.create("scheduler", choices.scheduler),
        "formatter": registry.create("formatter", choices.formatter),
        "disable_memory": config.get("ablations", {}).get("disable_memory", False),
    }


def get_environment(config, task, registry=None):
    registry = registry or default_components()
    options = dict(config)
    kind = options.pop("kind", "runtime")
    return registry.create(
        "environment", ComponentChoice(kind=kind), config=options, task=task
    )


def get_agent(config, *, env, policy, output, builder, registry=None):
    # 工厂接管已创建依赖；构造失败时释放，成功后由 Agent.close 持有。
    with ExitStack() as cleanup:
        cleanup.callback(env.close)
        cleanup.callback(policy.close)
        choices = Components.model_validate(config.get("components", {}))
        registry = registry or default_components()

        def memory_factory(run_id, partition):
            return registry.create(
                "memory", choices.memory, run_id=run_id, partition=partition
            )

        agent = registry.create(
            "agent",
            choices.agent,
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
            component_config=choices.model_dump(),
        )

        cleanup.pop_all()
        return agent


def api_policy_identity(provider):
    """教师计划只核对供应商配置身份，不加载分词器或请求网络。"""
    return APIClient(**provider).policy_hash
