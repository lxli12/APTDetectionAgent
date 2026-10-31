"""通用序列化、身份校验、配置资源清单与历史 Tensor 读取。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import copy
import hashlib
import json
import os
import pickle
import sys
import types
import uuid

import yaml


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


METHOD_NAMES = {
    "velox_edge_semantic": "velox",
    "orthrus_node_reconstruction": "orthrus",
    "orthrus_ano_temporal_node": "orthrus",
    "ocrapt_local_subgraph": "ocr_apt",
    "nodlink_process_reconstruction": "nodlink",
}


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
        # 将允许的历史类名映射到当前实现。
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
                from preprocessing.graph_data import CollatableTemporalData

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


ROOT = Path(__file__).resolve().parent


def resource_root():
    """源码运行和安装包运行共用同一配置/来源清单，不依赖当前工作目录。"""
    candidates = (
        ROOT.parent,
        ROOT / "share/apt_agent",
        ROOT.parent / "share/apt_agent",
        Path(sys.prefix) / "share/apt_agent",
    )
    for root in candidates:
        if (root / "configs/detectors/profiles/default.yml").is_file() and (
            root / "docs/detector-source-manifest.json"
        ).is_file():
            return root
    raise FileNotFoundError(
        "installed detector profiles and source manifest are missing"
    )


@lru_cache(maxsize=1)
def _agent_defaults():
    return yaml.safe_load((resource_root() / "configs/agent.yaml").read_text())[
        "defaults"
    ]


def agent_defaults():
    """返回独立副本；运行配置仍须冻结并记录实际覆盖值。"""
    return copy.deepcopy(_agent_defaults())
