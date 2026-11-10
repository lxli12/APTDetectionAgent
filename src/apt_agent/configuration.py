"""运行配置的分层合并、严格边界校验与最终快照。"""

from pathlib import Path
import json
import logging

from pydantic import BaseModel, ConfigDict, Field
import yaml

from apt_agent.context import resolve_limits
from apt_agent.factory import Components
from config import merge
from env.schemas import EpisodeTask, task_inputs
from storage import agent_defaults, atomic_json


class Artifacts(BaseModel):
    model_config = ConfigDict(extra="forbid")
    retain_checkpoints: bool = False


class MemoryLifecycle(BaseModel):
    model_config = ConfigDict(extra="forbid")
    archive_after_ns: int | None = Field(default=None, gt=0)


class RuntimeConfig(BaseModel):
    """组件私有选项由各工厂验证；运行层拒绝未声明顶层字段。"""

    model_config = ConfigDict(extra="forbid")
    task: EpisodeTask
    environment: dict
    policy: dict
    context: dict = Field(default_factory=dict)
    components: Components = Field(default_factory=Components)
    artifacts: Artifacts = Field(default_factory=Artifacts)
    memory_lifecycle: MemoryLifecycle = Field(default_factory=MemoryLifecycle)
    ablations: dict[str, bool] = Field(default_factory=dict)
    source_checkpoint: str | None = None


def load_runtime(paths, overrides=()):
    """文件按给定顺序递归覆盖，--set 最后覆盖；叶值使用 YAML 类型。"""
    combined = {}
    for path in paths:
        layer = yaml.safe_load(Path(path).read_text())
        if not isinstance(layer, dict):
            raise ValueError("configuration file must contain a mapping")
        combined = merge(combined, layer)
    for item in overrides:
        key, separator, value = item.partition("=")
        if not separator or any(not part for part in key.split(".")):
            raise ValueError("override must be dotted.path=value")
        layer = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            layer = {part: layer}
        combined = merge(combined, layer)
    resolved = RuntimeConfig.model_validate(combined)
    resolved.context = merge(agent_defaults()["context"], resolved.context)
    resolved.context["limits"] = resolve_limits(resolved.context.get("limits"))
    return resolved


def freeze_runtime(config, output, resume=False):
    path = Path(output) / "effective_config.json"
    value = config.model_dump(mode="json")
    if path.exists():

        saved = json.loads(path.read_text())
        previous = {**saved, "task": task_inputs(saved["task"])}
        current = {**value, "task": task_inputs(value["task"])}
        if not resume or previous != current:
            raise ValueError(
                "effective configuration changed; start a separate episode"
            )
        if saved["task"]["budgets"] != value["task"]["budgets"]:
            logging.getLogger("apt_agent.configuration").info(
                "Resuming with execution limits: previous=%s current=%s",
                saved["task"]["budgets"],
                value["task"]["budgets"],
            )
    atomic_json(path, value)
    return config.model_dump(mode="python")
