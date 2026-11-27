"""通用序列化、身份校验、配置资源清单与历史 Tensor 读取。"""


from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import copy
import hashlib
import json
import os
import pickle
import types
import uuid

import yaml


ROOT = Path(__file__).resolve().parent
SEED = 42


def resource_root():
    """源码与可编辑安装均直接使用当前仓库的运行资源。"""
    return ROOT


def _path_settings():
    return yaml.safe_load((resource_root() / "configs/paths.yaml").read_text())


def configured_root():
    """将部署逻辑路径 /root 映射到当前项目部署目录的父目录。"""
    logical = Path(_path_settings()["root"])
    if logical != Path("/root"):
        return logical.expanduser().resolve()
    return resource_root().parent.resolve()


def _resolve_path_tree(values, project_root):
    """配置树中的相对值相对项目目录；绝对 /root 路径按部署映射展开。"""
    def resolve(value):
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        path = Path(value).expanduser()
        if path.is_absolute() and (value == "/root" or value.startswith("/root/")):
            anchor = configured_root()
            return (anchor / value[len("/root"):].lstrip("/")).resolve()
        if path.is_absolute():
            return path
        return (project_root / path).resolve()
    return resolve(values)


def project_paths(data_root=None, result_root=None):
    """读取路径配置；data_root 与 result_root 独立配置。"""
    settings = _path_settings()
    configured = Path(settings["project_root"])
    if str(configured) == "/root" or str(configured).startswith("/root/"):
        project = (configured_root() / str(configured)[len("/root"):].lstrip("/")).resolve()
    else:
        project = (configured if configured.is_absolute() else resource_root() / configured).resolve()
    data_base = _resolve_path_tree({"base": str(data_root or settings["data_root"])}, project)["base"]
    result_base = _resolve_path_tree({"base": str(result_root or settings["result_root"])}, project)["base"]
    data = _resolve_path_tree(settings["data"], data_base)
    result = _resolve_path_tree(settings["result"], result_base)
    runtime = _resolve_path_tree(settings["runtime"], project)
    model_root = Path(settings["model_root"]).expanduser()
    if model_root.is_absolute() and (str(model_root) == "/root" or str(model_root).startswith("/root/")):
        model_root = (configured_root() / str(model_root)[len("/root"):].lstrip("/")).resolve()
    elif not model_root.is_absolute():
        model_root = (project / model_root).resolve()
    return {
        "project_root": Path(project),
        "data_root": data_base,
        "result_root": result_base,
        "model_root": Path(model_root),
        "data": data,
        "result": result,
        "runtime": runtime,
    }

def resolve_root_paths(value):
    """展开配置中的逻辑路径；不改写字典键或字符串中间的路径片段。"""
    paths = project_paths()
    prefixes = (
        ("/root/APTDetectionAgent", paths["project_root"]),
        ("/root/llm-models", paths["model_root"] / "llm-models"),
        ("/root", configured_root()),
    )
    aliases = {
        "data": paths["data"],
        "result": paths["result"],
        "runtime": paths["runtime"],
        "model_root": paths["model_root"],
    }

    def alias(value):
        if value.startswith("@model_root/"):
            return str(paths["model_root"] / value[len("@model_root/"):])
        for namespace, tree in aliases.items():
            prefix = "@" + namespace + "."
            if value.startswith(prefix):
                parts = value[len(prefix):].split("/")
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
            for prefix, directory in prefixes:
                if item == prefix or item.startswith(prefix + "/"):
                    return str(directory / item[len(prefix):].lstrip("/"))
            return item
        if isinstance(item, dict):
            return {key: expand(val) for key, val in item.items()}
        if isinstance(item, list):
            return [expand(val) for val in item]
        if isinstance(item, tuple):
            return tuple(expand(val) for val in item)
        return item

    return expand(value)


def read_json(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def digest(value):
    return "sha256:" + hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def atomic_json(path, value, *, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 展示格式与内容哈希分离；规范化哈希仍由 canonical 负责。
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    # 同一进程的并行线程也必须使用不同临时文件，避免互相替换或删除。
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with open(tmp, "x") as f:
            f.write(
                canonical(value)
                if indent is None
                else json.dumps(
                    value, ensure_ascii=False, allow_nan=False, indent=indent
                )
                + "\n"
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def path_component(value):
    """实验名称只能是单级目录，避免配置无意越出结果根目录。"""
    value = str(value)
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError("expected a single directory name")
    return value


def load_tensor_artifact(*args, **kwargs):
    import torch

    if kwargs.get("weights_only", True) or "pickle_module" in kwargs:
        return torch.load(*args, **kwargs)

    # 受控解析历史模型对象的类路径。
    class ArtifactUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (
                module
                in {
                    "apt_agent.detectors.components.utils.data_utils",
                    "detectors.components.utils.data_utils",
                    "apt_agent.preprocessing.graphs",
                    "preprocessing.graphs",
                }
                and name == "CollatableTemporalData"
            ):
                from apt_detection_agent.preprocessing.graph_data import CollatableTemporalData

                return CollatableTemporalData
            if (
                module
                in {
                    "apt_agent.detectors.components.config",
                    "detectors.components.config",
                    "apt_agent.config",
                }
                and name == "Config"
            ):
                from config import Config

                return Config
            return super().find_class(module, name)

    reader = types.SimpleNamespace(
        __name__="pickle",
        Unpickler=ArtifactUnpickler,
        load=pickle.load,
        loads=pickle.loads,
        dump=pickle.dump,
        dumps=pickle.dumps,
        Pickler=pickle.Pickler,
        HIGHEST_PROTOCOL=pickle.HIGHEST_PROTOCOL,
    )
    return torch.load(*args, pickle_module=reader, **kwargs)


def resource_inventory(path):
    path = Path(path)
    if not path.is_absolute() or path.is_symlink():
        raise ValueError("resource must have an absolute non-symlink path")
    path = path.resolve(strict=True)
    if path.is_dir():
        entries = sorted(path.rglob("*"))
        if any(entry.is_symlink() for entry in entries):
            raise ValueError("resource trees cannot contain symlinks")
        files = {
            str(entry.relative_to(path)): file_hash(entry).removeprefix("sha256:")
            for entry in entries
            if entry.is_file()
        }
    elif path.is_file():
        files = {path.name: file_hash(path).removeprefix("sha256:")}
    else:
        raise ValueError("resource is not a file or directory")
    if not files:
        raise ValueError("empty resource inventory")
    return {"path": str(path), "files": files}


def verify_resources(resources):
    for name, expected in resources.items():
        actual = resource_inventory(expected["path"])
        if actual != expected:
            raise ValueError(f"frozen resource changed: {name}")
    return digest(resources)


def verify_input_manifest(inventory):
    """核验本次测试声明的输入；不要求阶段账本或其他实验已完成。"""
    if inventory.get("split_role") != "agent_test":
        raise ValueError("test input manifest must declare agent_test")
    resources = inventory.get("resources")
    if not isinstance(resources, dict) or not resources:
        raise ValueError("test input resources must not be empty")
    verify_resources(resources)
    # freeze_hash 沿用现有产物字段，含义仅为配置/文件快照身份。
    body = {key: value for key, value in inventory.items() if key != "freeze_hash"}
    if inventory.get("freeze_hash") != digest(body):
        raise ValueError("input manifest identity mismatch")
    return inventory["freeze_hash"]


def require_test_inputs(path, expected_hash=None):
    """准备/评价测试数据之前验证输入文件及可选的预期身份。"""
    actual = verify_input_manifest(json.loads(Path(path).read_text()))
    if expected_hash is not None and actual != expected_hash:
        raise ValueError("requested test input identity differs from manifest")
    return actual


def load_yaml(path):
    """加载当前配置并展开 /root 路径；历史快照和原始数据仍由原读取函数处理。"""
    path = resolve_root_paths(Path(path))
    return resolve_root_paths(yaml.safe_load(path.read_text()))


# 'configs/agent.yaml').read_text())['defaults']。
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
