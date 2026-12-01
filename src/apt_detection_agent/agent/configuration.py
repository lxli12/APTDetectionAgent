"""运行配置的分层合并、严格边界校验与最终快照。"""

import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from apt_detection_agent.agent.factory import MemorySettings
from apt_detection_agent.environment.windows import EpisodeTask
from apt_detection_agent.agent.trace import same_run_configuration
from apt_detection_agent.utils.configuration import context_settings, MethodPaths, load_configuration


class MiniAgentConfig(BaseModel):
    """冻结显式选定的筛选模型及独立容量，不接受半定义启用状态。"""

    model_config = ConfigDict(extra="forbid")
    model_name: str
    policy: dict
    context: dict


class RuntimeConfig(BaseModel):
    """组件私有选项由各工厂验证；运行层拒绝未声明顶层字段。"""

    model_config = ConfigDict(extra="forbid")
    model_name: str
    data_root: Path
    exp_name: str
    prepare_path: str
    evaluation: dict = Field(default_factory=dict)
    task: EpisodeTask
    environment: dict
    policy: dict
    context: dict = Field(default_factory=dict)
    mini_agent: MiniAgentConfig | None = None
    memory: MemorySettings = Field(default_factory=MemorySettings)
    ablations: dict[str, bool] = Field(default_factory=dict)
    source_checkpoint: str | None = None
    task_family_id: str | None = None

    @model_validator(mode="after")
    def mini_budget_policy(self):
        """在配置入口拒绝两角色比例分叉，绝对容量保持独立。"""
        if self.mini_agent:
            parent = context_settings(self.context)
            child = context_settings(self.mini_agent.context)
            shared = ("output_ratio", "safety_margin_tokens")
            compaction = set(parent["compaction"]) - {"max_input_tokens", "max_output_tokens", "max_summary_tokens"}
            if any(parent[key] != child[key] for key in shared) or any(parent["compaction"][key] != child["compaction"][key] for key in compaction):
                raise ValueError("INVALID_ARGUMENT: mini-agent budget ratios must match 'context', configure the shared parent policy and prepare a new experiment.")
        return self


def load_runtime(paths, overrides=()):
    """文件按给定顺序递归覆盖，--set 最后覆盖；叶值使用 YAML 类型。"""
    resolved = RuntimeConfig.model_validate(load_configuration(paths, overrides))
    return resolved


def freeze_runtime(config, output, resume=False):
    """保存最终运行配置，恢复仅允许执行额度变化。"""
    paths = MethodPaths(Path(output), "agent")
    path = paths.results / "config.yaml"
    value = config.model_dump(mode="json")
    if resume:
        saved = yaml.safe_load(path.read_text())
        if not same_run_configuration(saved, value):
            raise ValueError("effective configuration changed; start a separate episode")
        if saved["task"]["budgets"] != value["task"]["budgets"]:
            logging.getLogger("apt_detection_agent.configuration").info(
                "Resuming with execution limits: previous=%s current=%s", saved["task"]["budgets"], value["task"]["budgets"]
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False))
    return config.model_dump(mode="python")
