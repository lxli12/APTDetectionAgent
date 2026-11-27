"""读取实验协议、路径和组件配置，提供统一的配置数据类型。"""

from __future__ import annotations
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from functools import lru_cache
import copy
import yaml



ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
SEED = EXPERIMENT["seed"]
WINDOW_NS = EXPERIMENT["window_minutes"] * 60 * 1_000_000_000


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")




def resource_root():
    """源码与可编辑安装均直接使用当前仓库的运行资源。"""
    return ROOT


def _path_settings():
    return yaml.safe_load((resource_root() / "configs/paths.yaml").read_text())


def _resolve_path_tree(values, base):
    if isinstance(values, dict):
        return {key: _resolve_path_tree(value, base) for key, value in values.items()}
    path = Path(values).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def project_paths(data_root=None, result_root=None):
    settings = _path_settings()
    project = _resolve_path_tree(settings["root"], ROOT)
    data_base = _resolve_path_tree(data_root or ".", project)
    result_base = _resolve_path_tree(result_root or ".", project)
    return {
        "project_root": project,
        "data_root": data_base,
        "result_root": result_base,
        "model_root": _resolve_path_tree(settings["model_root"], project),
        "data": _resolve_path_tree(settings["data"], data_base),
        "result": _resolve_path_tree(settings["result"], result_base),
        "runtime": _resolve_path_tree(settings["runtime"], project),
    }


def resolve_root_paths(value):
    """展开配置中的逻辑路径；不改写字典键或字符串中间的路径片段。"""
    paths = project_paths()
    aliases = {
        "data": paths["data"],
        "result": paths["result"],
        "runtime": paths["runtime"],
        "model_root": paths["model_root"],
    }

    def alias(value):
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


@lru_cache(maxsize=1)
def _agent_defaults():
    return yaml.safe_load((resource_root() / "configs/agent.yaml").read_text())[
        "defaults"
    ]


def agent_defaults():
    """返回独立副本；运行配置仍须冻结并记录实际覆盖值。"""
    return {
        "data_root": str(project_paths()["data_root"]),
        "result_root": str(project_paths()["result_root"]),
        **resolve_root_paths(copy.deepcopy(_agent_defaults())),
    }
