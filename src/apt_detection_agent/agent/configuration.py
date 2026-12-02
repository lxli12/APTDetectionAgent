"""运行配置的分层合并、严格边界校验与最终快照。"""

import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator
import yaml

from apt_detection_agent.agent.factory import MemorySettings
from apt_detection_agent.environment.windows import EpisodeTask
from apt_detection_agent.agent.trace import same_run_configuration
from apt_detection_agent.utils.configuration import agent_defaults, context_settings, MethodPaths, load_configuration


class MiniAgentConfig(BaseModel):
    """冻结显式选定的筛选模型及独立容量，不接受半定义启用状态。"""

    model_config = ConfigDict(extra="forbid")
    model_name: str
    policy: dict
    context: dict
    format_retry_limit: int = Field(default_factory=lambda: agent_defaults()["mini_agent_defaults"]["format_retry_limit"], ge=0)

    @field_validator("context")
    @classmethod
    def selection_context(cls, value):
        defaults = agent_defaults()["mini_agent_defaults"]
        context = context_settings({"context_window_tokens": defaults["context_window_tokens"], "output_ratio": defaults["output_ratio"], **value})
        context["tokenizer"]["chat_template_kwargs"]["enable_thinking"] = False
        return context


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


def load_runtime(paths, overrides=()):
    """文件按给定顺序递归覆盖，--set 最后覆盖；叶值使用 YAML 类型。"""
    resolved = RuntimeConfig.model_validate(load_configuration(paths, overrides))
    return resolved


def freeze_runtime(config, output, resume=False):
    """保存最终运行配置，恢复仅允许调查纠错提醒设置变化。"""
    paths = MethodPaths(Path(output), "agent")
    path = paths.results / "config.yaml"
    value = config.model_dump(mode="json")
    if resume:
        saved = yaml.safe_load(path.read_text())
        if not same_run_configuration(saved, value):
            raise ValueError("effective configuration changed; start a separate episode")
        if saved["task"]["budgets"] != value["task"]["budgets"]:
            logging.getLogger("apt_detection_agent.configuration").info(
                "Resuming with correction reminder settings: previous=%s current=%s", saved["task"]["budgets"], value["task"]["budgets"]
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False))
    return config.model_dump(mode="python")
