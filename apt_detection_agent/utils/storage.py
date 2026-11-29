"""提供普通暂存目录、JSON 原子写入、内容摘要与冻结输入工具。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid

import torch

from apt_detection_agent.utils.configuration import resource_root

ROOT = resource_root()
JSON_LINE_WIDTH = 240
_JSON_STRING = r'"(?:[^"\\]|\\.)*"'
_JSON_SCALAR = (
    rf"(?:{_JSON_STRING}|true|false|null|"
    r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)
_JSON_LEAF = re.compile(
    rf"(?P<opening>[\[{{])\n"
    rf"(?P<rows>(?:[ \t]+(?:{_JSON_STRING}: )?{_JSON_SCALAR},?\n)+)"
    r"(?P<indent>[ \t]*)(?P<closing>[\]}])"
)


def make_temporary_directory(parent, *, prefix):
    """按普通目录权限创建唯一暂存目录，继承父目录 ACL 和当前 umask。"""
    path = Path(parent) / (prefix + uuid.uuid4().hex)
    path.mkdir()
    return path


@contextmanager
def temporary_directory(parent, *, prefix):
    """为实验准备提供普通权限暂存目录，结束后直接清理。"""
    path = make_temporary_directory(parent, prefix=prefix)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def read_json(path):
    """读取 UTF-8 JSON 文件。"""
    return json.loads(Path(path).read_text())


def atomic_json(path, value, *, indent=2):
    """写入独立临时文件并同步落盘，再原子替换目标文件。"""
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
                else readable_json(value, indent=indent) + "\n"
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def readable_json(value, *, indent=2):
    """折叠宽度内的标量容器；长标识数组和嵌套记录保留逐项缩进。"""
    rendered = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=indent)

    def compact(match):
        """仅调整标准 JSON 的叶容器空白，不改变字段、顺序或字符串正文。"""
        rows = [row.strip() for row in match["rows"].splitlines()]
        prefix = rendered[rendered.rfind("\n", 0, match.start()) + 1 : match.start()]
        if match["opening"] == "[" and (
            prefix.rstrip().endswith(('_ids":', '_uuids":', '_refs":'))
            or any(row.startswith('"') and len(row.rstrip(",")) > 34 for row in rows)
        ):
            return match[0]
        line = match["opening"] + " ".join(rows) + match["closing"]
        trailing_comma = rendered[match.end() : match.end() + 1] == ","
        if len(prefix) + len(line) + trailing_comma > JSON_LINE_WIDTH:
            return match[0]
        return line

    return _JSON_LEAF.sub(compact, rendered)


def utc_time(value):
    """将整数纳秒精确格式化为 UTC，避免浮点秒损失精度。"""
    seconds, nanos = divmod(value, 10**9)
    return (
        datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        + (f".{nanos:09d}" if nanos else "")
        + "Z"
    )


def canonical(value):
    """按稳定键序列化数据，拒绝非有限数值。"""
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
    """计算规范化数据的 SHA-256 摘要。"""
    return "sha256:" + hashlib.sha256(canonical(value).encode()).hexdigest()


def local_policy_reference(base, adapter=None):
    """用选定模型与适配器路径标识本地策略，不扫描权重正文。"""
    return {
        "base_model": str(Path(base).resolve()),
        "adapter": str(Path(adapter).resolve()) if adapter else None,
    }


def file_hash(path):
    """分块计算文件摘要，避免将大文件一次读入内存。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def path_component(value):
    """实验名称只能是单级目录，避免配置无意越出结果根目录。"""
    value = str(value)
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError("expected a single directory name")
    return value


def load_tensor_artifact(*args, **kwargs):
    """读取本项目生成的张量与模型对象。"""

    return torch.load(*args, **kwargs)


def resource_inventory(path):
    """列出冻结资源的常规文件与摘要，拒绝符号链接和空目录。"""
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
    """核对冻结资源内容与声明清单一致，并返回清单摘要。"""
    for name, expected in resources.items():
        actual = resource_inventory(expected["path"])
        if actual != expected:
            raise ValueError(f"frozen resource changed: {name}")
    return digest(resources)


def require_test_inputs(path, expected_hash=None):
    """准备/评价测试数据之前验证输入文件及可选的预期身份。"""
    actual = verify_input_manifest(json.loads(Path(path).read_text()))
    if expected_hash is not None and actual != expected_hash:
        raise ValueError("requested test input identity differs from manifest")
    return actual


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


def sync_directory(path):
    """同步目录元数据，保证原子发布后的目录项持久化。"""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_json(path, value):
    """原子保存带缩进的 JSON 并同步父目录，便于查看和恢复。"""
    atomic_json(path, value, indent=2)
    sync_directory(Path(path).parent)
