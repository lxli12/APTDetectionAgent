"""读取实验协议、路径和组件配置，提供统一的配置数据类型。"""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict
import yaml

ROOT = Path(__file__).resolve().parents[2]
MODELS_CONFIG = ROOT / "configs/models.yaml"
EXPERIMENT = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
SEED = EXPERIMENT["seed"]
TRAIN_PARTITIONS = tuple(EXPERIMENT["train_partitions"])
TEST_PARTITIONS = tuple(EXPERIMENT["test_partitions"])
WINDOW_NS = EXPERIMENT["window_minutes"] * 60 * 1_000_000_000


class Contract(BaseModel):
    """定义禁止额外字段并校验赋值的公共数据合同。"""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Strict(BaseModel):
    """定义拒绝额外配置字段的基础类型。"""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class MethodPaths:
    """从实验根目录派生一种方法的唯一分类目录。"""

    root: Path
    method: str

    @classmethod
    def from_method_directory(cls, directory):
        """从已分类的方法目录定位同一实验的其他类别。"""
        directory = Path(directory)
        return cls(directory.parent.parent, directory.name)

    def __post_init__(self):
        """限制方法名为单个目录，确保分类路径不被覆盖。"""
        if not self.method or self.method in {".", ".."} or Path(self.method).name != self.method:
            raise ValueError("method must be a nonempty directory name")

    def directory(self, category):
        """按产物类别定位方法目录，不创建副本或兼容路径。"""
        return Path(self.root) / category / self.method

    @property
    def artifacts(self):
        """定位冻结资源。"""
        return self.directory("artifacts")

    @property
    def model_weights(self):
        """定位检测器最终选定权重，不通过 epoch 目录猜测。"""
        return self.artifacts / "model/weights.pt"

    @property
    def model_state(self):
        """定位检测器必需的冻结初始化状态，按方法实际需要生成。"""
        return self.artifacts / "model/state"

    @property
    def knn_reference(self):
        """统一定位 MAGIC 正常训练参照及标准化统计的唯一文件。"""
        return self.model_state / "knn-reference.npz"

    @property
    def calibration(self):
        """定位检测器正常阈值及参考分布的唯一正文。"""
        return self.artifacts / "calibration.json"

    def detector_resources(self):
        """生成部署所需的可读资源引用，不扫描文件或复制正文。"""
        resources = {"weights": {"path": str(self.model_weights)}, "calibration": {"path": str(self.calibration)}}
        if self.method != "ocr_apt":
            resources["features"] = {"path": str(self.artifacts / "features")}
        if self.method in {"orthrus", "nodlink"}:
            resources["state"] = {"path": str(self.model_state)}
        elif self.method == "magic":
            resources["state"] = {"path": str(self.knn_reference)}
        return resources

    @property
    def results(self):
        """定位实际配置和独立评估结果。"""
        return self.directory("results")

    @property
    def runtime(self):
        """定位任务状态与恢复检查点。"""
        return self.directory("runtime")

    @property
    def logs(self):
        """定位训练及执行日志。"""
        return self.directory("logs")

    @property
    def predictions(self):
        """定位无标签推理结果。"""
        return self.directory("predictions")

    @property
    def traces(self):
        """定位交互事件及其引用正文。"""
        return self.directory("traces")


def context_settings(options=None):
    """模型仅提供容量和分词信息，数值预算统一读取 agent.yaml 默认配置。"""
    defaults = agent_defaults()["context"]
    merged = {**defaults, **(options or {})}
    tokenizer = {**defaults["tokenizer"], **merged.get("tokenizer", {})}
    tokenizer["chat_template_kwargs"] = {**defaults["tokenizer"]["chat_template_kwargs"], **tokenizer.get("chat_template_kwargs", {})}
    merged["tokenizer"] = tokenizer
    merged["compaction"] = {**defaults["compaction"], **merged.get("compaction", {})}
    for name in ("context_window_tokens", "max_input_tokens", "max_output_tokens", "safety_margin_tokens"):
        merged[name] = defaults[name]
    return merged


def resource_root():
    """源码与可编辑安装均直接使用当前仓库的运行资源。"""
    return ROOT


def project_paths(data_root=None):
    """解析数据输入、模型、输出及解释器的唯一基础路径。"""
    settings = _path_settings()
    project = _resolve_path_tree(settings["root"], ROOT)
    data_base = _resolve_path_tree(data_root or ".", project)
    return {
        "project_root": project,
        "data_root": data_base,
        "model_root": _resolve_path_tree(settings["model_root"], project),
        "models": _resolve_path_tree(settings.get("models", {}), _resolve_path_tree(settings["model_root"], project)),
        "data": _resolve_path_tree(settings["data"], data_base),
        "outputs": _resolve_path_tree(settings["outputs"], project),
        "runtime": _resolve_path_tree(settings["runtime"], project),
    }


def experiment_root(dataset, exp_name):
    """用必填数据集与实验名定位输出，拒绝路径逃逸。"""
    for value in (dataset, exp_name):
        if not value or value in {".", ".."} or Path(value).name != value or "\\" in value:
            raise ValueError("dataset and exp_name must be nonempty directory names")
    return project_paths()["outputs"] / dataset / exp_name


def agent_root(dataset, exp_name):
    """将调查输出独立放入数据集的 agent 目录，准备产物继续使用原目录。"""
    root = experiment_root(dataset, exp_name)
    return root.parent / "agent" / root.name


def resolve_root_paths(value):
    """展开配置中的逻辑路径；不改写字典键或字符串中间的路径片段。"""
    paths = project_paths()
    aliases = {
        "models": paths["models"],
        "data": paths["data"],
        "outputs": paths["outputs"],
        "runtime": paths["runtime"],
        "model_root": paths["model_root"],
    }

    def alias(value):
        """展开显式路径引用，普通文本保持原值。"""
        if value.startswith("@outputs/"):
            return str(paths["outputs"] / value[len("@outputs/") :])
        if value.startswith("@model_root/"):
            return str(paths["model_root"] / value[len("@model_root/") :])
        for namespace, tree in aliases.items():
            prefix = "@" + namespace + "."
            if value.startswith(prefix):
                parts = value[len(prefix) :].split("/")
                keys = parts[0].split(".")
                item = tree
                for key in keys:
                    item = item[key]
                return str(Path(item).joinpath(*parts[1:]))
        return value

    def expand(item):
        """递归解析配置容器中的路径引用，保留容器类型。"""
        if isinstance(item, Path):
            return Path(expand(str(item)))
        if isinstance(item, str):
            item = alias(item)
            return item
        if isinstance(item, dict):
            return {key: expand(val) for key, val in item.items()}
        if isinstance(item, list):
            return [expand(val) for val in item]
        if isinstance(item, tuple):
            return tuple(expand(val) for val in item)
        return item

    return expand(value)


def load_yaml(path):
    """加载 YAML 并解析明确的路径引用。"""
    path = resolve_root_paths(Path(path))
    return resolve_root_paths(yaml.safe_load(path.read_text()))


def agent_defaults():
    """返回独立副本；运行配置仍须冻结并记录实际覆盖值。"""
    return {"data_root": str(project_paths()["data_root"]), **resolve_root_paths(copy.deepcopy(_agent_defaults()))}


@lru_cache(maxsize=None)
def model_registry(path=MODELS_CONFIG):
    """进程内按注册表路径一次读取模型配置，装配时深拷贝具体模型。"""
    return load_yaml(path)["models"]


@lru_cache(maxsize=1)
def execution_settings():
    """进程内一次读取执行资源，调用方只读复用公共配置。"""
    return load_yaml(resource_root() / "configs/execution.yaml")


def _path_settings():
    """读取唯一的项目路径配置。"""
    return yaml.safe_load((resource_root() / "configs/paths.yaml").read_text())


def _resolve_path_tree(values, base):
    """递归将相对路径解析为指定根目录下的绝对路径。"""
    if isinstance(values, dict):
        return {key: _resolve_path_tree(value, base) for key, value in values.items()}
    path = Path(values).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


@lru_cache(maxsize=1)
def _agent_defaults():
    """缓存磁盘上的 Agent 默认配置。"""
    return yaml.safe_load((resource_root() / "configs/agent.yaml").read_text())["defaults"]


def merge(base, overlay):
    """递归合并配置层，并复制覆盖值，避免修改调用方的原始配置。"""
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result
