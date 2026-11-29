"""实验产物的原子目录发布、复用索引和任务状态。"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile

from apt_detection_agent.utils.configuration import MethodPaths
from apt_detection_agent.utils.storage import (
    atomic_json,
    digest,
    sync_directory,
)


class ResultStore:
    """以可读路径保存实体，复用键只用于定位相同配置的产物。

    共享预处理、冻结权重均保存在当前实验的 artifacts 分类。
    index.json 记录复用关系；deployment.json 提供冻结装载路径。
    """

    def __init__(self, root, run):
        """绑定当前实验的共享预处理与方法冻结目录。"""
        self.root, self.run = Path(root).resolve(), Path(run).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def materialize(self, kind, config, upstream, builder):
        """持锁复用或构建产物，并登记当前实验的引用。"""
        identity = {"kind": kind, "config": config, "upstream": upstream}
        key = digest(identity)
        locks = MethodPaths.from_method_directory(self.root).runtime / "locks"
        locks.mkdir(parents=True, exist_ok=True)
        with (locks / key[7:]).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                path, _ = self.read(key)
            except FileNotFoundError:
                for dep in upstream.values():
                    self.read(dep)
                path = self._destination(kind, key)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise ValueError(
                        "output exists without matching index; choose a new experiment name"
                    )
                temporary = Path(tempfile.mkdtemp(prefix=".building-", dir=path.parent))
                try:
                    builder(temporary)
                    temporary.rename(path)
                    sync_directory(path.parent)
                    with (locks / "index").open("a") as catalog_lock:
                        fcntl.flock(catalog_lock, fcntl.LOCK_EX)
                        catalog = self._index()
                        catalog[key] = {
                            "path": str(path.resolve()),
                            "identity": identity,
                        }
                        atomic_json(self.root / "index.json", catalog, indent=2)
                finally:
                    shutil.rmtree(temporary, ignore_errors=True)
            return key, path

    def path(self, key):
        """按内容键查找已登记产物路径。"""
        item = self._index().get(key)
        if not item:
            raise FileNotFoundError(key)
        return Path(item["path"])

    def read(self, key):
        """按复用键读取已发布目录，不扫描产物正文。"""
        item = self._index().get(key)
        if not item:
            raise FileNotFoundError(key)
        return Path(item["path"]), item

    def _index(self):
        """读取共享产物路径索引。"""
        path = self.root / "index.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _destination(self, kind, key):
        """按产物职责选择实验内路径或共享预处理路径。"""
        destinations = {
            "weights": "model/weights",
            "calibration": "model/calibration",
            "scores": "scores",
        }
        if kind in destinations:
            return self.run / destinations[kind]
        # 特征包含 snapshot、参数与 seed 身份；只有键完全相同时才共享。
        return (
            self.root / ("events" if kind == "feature_source_views" else kind) / key[7:]
        )


class ArtifactStore:
    """管理不可变内容寻址产物及其并发构建与原子发布。"""

    def __init__(self, root):
        """创建内容寻址产物根目录。"""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, kind, config, upstream):
        """根据类型、配置和依赖生成产物内容键。"""
        return digest({"kind": kind, "config": config, "upstream": upstream})

    def path(self, key):
        """将合法内容键映射为根目录中的产物路径。"""
        if (
            not key.startswith("sha256:")
            or len(key) != 71
            or any(c not in "0123456789abcdef" for c in key[7:])
        ):
            raise ValueError("invalid content key")
        return self.root / key[7:]

    def read(self, key):
        """读取已原子发布的产物清单。"""
        path = self.path(key)
        if not (path / "READY").is_file():
            raise FileNotFoundError("artifact not ready")
        return path, json.loads((path / "manifest.json").read_text())

    def materialize(self, kind, config, upstream, builder):
        """复用已发布产物，否则持锁构建后读取。"""
        key = self.key(kind, config, upstream)
        try:
            path, _ = self.read(key)
        except FileNotFoundError:
            try:
                with self.build(kind, config, upstream) as (_, temporary):
                    builder(temporary)
            except FileExistsError:
                pass
            path, _ = self.read(key)
        return key, path

    def state(self, key):
        """检查产物是否完整、正在构建、失败或尚未生成。"""
        try:
            self.read(key)
            return "COMPLETE"
        except (ValueError, KeyError, TypeError):
            return "FAILED"
        except FileNotFoundError:
            return pending_publication_state(self.path(key))

    @contextmanager
    def build(self, kind, config, upstream):
        """持独占锁构建临时目录，写入清单后原子发布产物。"""
        identity = {"kind": kind, "config": config, "upstream": upstream}
        key = digest(identity)
        path = self.path(key)
        # 持有独占锁完成构建与发布，防止并发生成同一产物。
        with open(path.with_suffix(".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                self.read(key)
            except FileNotFoundError:
                if (path / "READY").exists():
                    raise ValueError("published artifact metadata is incomplete")
            else:
                raise FileExistsError(key)
            for dep in upstream.values():
                self.read(dep)
            marker = path.with_suffix(".building")
            marker.touch()

            prefix = ".building-" + key[7:] + "-"
            for abandoned in self.root.glob(prefix + "*"):
                if abandoned.is_dir() and not abandoned.is_symlink():
                    shutil.rmtree(abandoned)
            if path.exists():
                shutil.rmtree(path)
            tmp = Path(tempfile.mkdtemp(prefix=prefix, dir=self.root))
            try:
                yield key, tmp
                if (tmp / "READY").exists() or (tmp / "manifest.json").exists():
                    raise ValueError("artifact publication metadata is reserved")
                atomic_json(
                    tmp / "manifest.json",
                    {
                        "status": "COMPLETE",
                        "key": key,
                        "identity": identity,
                    },
                )
                with open(tmp / "READY", "w") as f:
                    f.write(key)
                    f.flush()
                    os.fsync(f.fileno())
                for directory in sorted(
                    (p for p in tmp.rglob("*") if p.is_dir()),
                    key=lambda p: len(p.parts),
                    reverse=True,
                ):
                    sync_directory(directory)
                sync_directory(tmp)
                os.rename(tmp, path)
                sync_directory(self.root)
                path.with_suffix(".failed.json").unlink(missing_ok=True)
            except BaseException as exc:
                atomic_json(
                    path.with_suffix(".failed.json"), {"error_type": type(exc).__name__}
                )
                shutil.rmtree(tmp, ignore_errors=True)
                raise
            finally:
                marker.unlink(missing_ok=True)


def update_run(root, **fields):
    """集中保存状态、产物引用和评价状态，保留其他阶段已写入的字段。"""
    path = Path(root) / "run.json"
    body = json.loads(path.read_text()) if path.exists() else {}
    body.update(fields)
    atomic_json(path, body, indent=2)
    return body


def pending_publication_state(path):
    """结合构建标记和操作系统锁判断未完成发布是否仍在运行。"""
    if path.with_suffix(".building").exists():
        with open(path.with_suffix(".lock"), "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return "BUILDING"
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        return "FAILED"
    if path.with_suffix(".failed.json").exists() or path.exists():
        return "FAILED"
    return "MISSING"
