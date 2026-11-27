"""运行配置的分层合并、严格边界校验与最终快照。"""

# 模块关系：运行配置的分层合并、严格边界校验与最终快照。

from pathlib import Path
import json
import logging

from pydantic import BaseModel, ConfigDict, Field
import yaml

from apt_agent.factory import MemorySettings
from config import merge
from env.schemas import EpisodeTask, task_inputs
from storage import agent_defaults, atomic_json, load_yaml, resolve_root_paths


# 类型职责：检查点保留策略；不控制原始证据是否保存。
class Artifacts(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # 字段：retain_checkpoints — 是否额外保留每次提交的检查点版本。
    retain_checkpoints: bool = False


# 类型职责：本次完整运行配置，顶层禁止未声明字段。
class RuntimeConfig(BaseModel):
    """组件私有选项由各工厂验证；运行层拒绝未声明顶层字段。"""

    model_config = ConfigDict(extra="forbid")
    # 字段：data_root — 项目根目录；data/ 与 result/ 均位于其下。
    data_root: Path
    # 字段：result_root — 结果基准目录（默认项目根目录）。
    result_root: Path
    # 字段：task — 一次调查任务，包含数据边界、身份、工具限制与总预算。
    task: EpisodeTask
    # 字段：environment — 环境配置或环境状态。
    environment: dict
    # 字段：policy — 实现 Model 合同的生成策略。
    policy: dict
    # 字段：context — 本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    context: dict = Field(default_factory=dict)
    # 字段：memory — 调查记忆控制器或其受限视图。
    memory: MemorySettings = Field(default_factory=MemorySettings)
    # 字段：artifacts — 已经发布的评分或模型资源集合。
    artifacts: Artifacts = Field(default_factory=Artifacts)
    # 字段：ablations — 控制记忆、历史、压缩和检测器的消融开关。
    ablations: dict[str, bool] = Field(default_factory=dict)
    # 字段：source_checkpoint — 独立续跑所引用的已验证来源检查点。
    source_checkpoint: str | None = None


# 输入：paths：按调用方指定顺序处理的路径集合。
#       overrides：命令行 dotted.path=value 覆盖项，按顺序覆盖配置；默认 ()。
# 返回：经 RuntimeConfig 校验、合并默认 context 配置后的配置对象。
def load_runtime(paths, overrides=()):
    """文件按给定顺序递归覆盖，--set 最后覆盖；叶值使用 YAML 类型。"""
    combined = {}
    for path in paths:
        layer = load_yaml(Path(path))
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
    resolved = RuntimeConfig.model_validate(resolve_root_paths(combined))
    resolved.context = merge(agent_defaults()["context"], resolved.context)
    return resolved


# 用途：保存有效配置；续跑时比较不可变任务输入，允许明确调整执行额度。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       output：本阶段的输出位置。
#       resume：是否在同一输出目录从已提交检查点恢复；默认 False。
# 返回：Python 形式的有效配置字典；同时写 effective_config.json。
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
