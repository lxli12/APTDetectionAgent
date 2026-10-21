"""组件装配入口：配置选择实现，Runner 不参与模型和存储初始化。"""

from typing import Callable
from pydantic import BaseModel, ConfigDict, Field

from apt_agent.agent import APTDetectionAgent
from apt_agent.context import resolve_context
from apt_agent.formatting import JSONFormatter
from apt_agent.memory import MemoryController
from apt_agent.policy import APIClient, load_local_policy
from apt_agent.retrieval import CaseRetriever
from apt_agent.scheduling import Scheduler
from env.environment import create_environment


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


def _local_model(config):
    options = dict(config["policy"])
    options.pop("kind", None)
    policy, tokenizer = load_local_policy(options)
    builder, output_limit = resolve_context(
        config,
        {"max_new_tokens": policy.max_new_tokens, **options},
        tokenizer,
        policy.model,
    )
    policy.max_new_tokens = output_limit
    return policy, builder


def _api_model(config):
    options = dict(config["policy"])
    options.pop("kind", None)
    builder, output_limit = resolve_context(config, options)
    options["max_tokens"] = output_limit
    return APIClient(**options), builder


def get_model(config, registry=None):
    """模型工厂返回策略及匹配其 tokenizer/容量的 ContextBuilder。"""
    registry = registry or default_components()
    return registry.create(
        "model",
        ComponentChoice(kind=config["policy"].get("kind", "api")),
        config=config,
    )


def get_environment(config, task, registry=None):
    registry = registry or default_components()
    options = dict(config)
    kind = options.pop("kind", "runtime")
    return registry.create(
        "environment", ComponentChoice(kind=kind), config=options, task=task
    )


def get_agent(config, *, env, policy, output, builder, registry=None):
    choices = Components.model_validate(config.get("components", {}))
    registry = registry or default_components()
    builder.retriever = registry.create("retriever", choices.retriever)
    builder.scheduler = registry.create("scheduler", choices.scheduler)
    builder.formatter = registry.create("formatter", choices.formatter)

    def memory_factory(run_id, partition):
        return registry.create(
            "memory", choices.memory, run_id=run_id, partition=partition
        )

    return registry.create(
        "agent",
        choices.agent,
        env=env,
        policy=policy,
        output=output,
        context_builder=builder,
        memory_factory=memory_factory,
        ablations=config.get("ablations"),
        memory_lifecycle=config.get("memory_lifecycle"),
        retain_checkpoints=config.get("artifacts", {}).get("retain_checkpoints", False),
        component_config=choices.model_dump(),
    )
