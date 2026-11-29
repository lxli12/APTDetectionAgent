"""实验产物的原子目录发布、复用索引和任务状态。"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil

from apt_detection_agent.utils.configuration import MethodPaths
from apt_detection_agent.utils.storage import (
    atomic_json,
    canonical,
    sync_directory,
    make_temporary_directory,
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
        key = (
            "shared/events"
            if kind == "feature_source_views"
            else f"{self.run.name}/{kind}"
        )
        locks = MethodPaths.from_method_directory(self.root).runtime / "locks"
        locks.mkdir(parents=True, exist_ok=True)
        with (locks / (key.replace("/", "-") + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                path, published = self.read(key)
                if canonical(published["identity"]) != canonical(identity):
                    raise ValueError(
                        "artifact configuration changed; choose a new experiment name"
                    )
            except FileNotFoundError:
                for dep in upstream.values():
                    self.read(dep)
                path = self._destination(kind)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise ValueError(
                        "output exists without matching index; choose a new experiment name"
                    )
                temporary = make_temporary_directory(path.parent, prefix=".building-")
                try:
                    builder(temporary)
                    if kind == "calibration":
                        (temporary / "calibration.json").rename(path)
                    else:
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
        """按方法与阶段名称查找已登记产物路径。"""
        item = self._index().get(key)
        if not item:
            raise FileNotFoundError(key)
        return Path(item["path"])

    def read(self, key):
        """按可读名称读取已发布目录，不扫描产物正文。"""
        item = self._index().get(key)
        if not item:
            raise FileNotFoundError(key)
        return Path(item["path"]), item

    def _index(self):
        """读取共享产物路径索引。"""
        path = self.root / "index.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _destination(self, kind):
        """按产物职责选择实验内路径或共享预处理路径。"""
        paths = MethodPaths.from_method_directory(self.run)
        if kind == "weights":
            return paths.model_weights.parent
        if kind == "calibration":
            return paths.calibration
        if kind == "scores":
            return self.run / "scores"
        return self.root / ("events" if kind == "feature_source_views" else kind)


class ArtifactStore:
    """按数据集与阶段名称管理不可变产物及其原子发布。"""

    def __init__(self, root):
        """创建按数据集和阶段组织的产物根目录。"""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, kind, config, upstream):
        """用数据集与阶段名称生成浏览入口，配置单独保存在清单。"""
        return "/".join(str(part) for part in (config.get("partition"), kind) if part)

    def path(self, key):
        """将数据集与阶段名称映射为实际产物路径。"""
        return self.root / key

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
            path, published = self.read(key)
            identity = {"kind": kind, "config": config, "upstream": upstream}
            if canonical(published["identity"]) != canonical(identity):
                raise ValueError(
                    "artifact configuration changed; choose a new experiment name"
                )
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
        key = self.key(kind, config, upstream)
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 持有独占锁完成构建与发布，防止并发生成同一产物。
        with open(path.with_suffix(".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                _, published = self.read(key)
                if canonical(published["identity"]) != canonical(identity):
                    raise ValueError(
                        "artifact configuration changed; choose a new experiment name"
                    )
            except FileNotFoundError:
                if (path / "READY").exists():
                    raise ValueError("published artifact metadata is incomplete")
            else:
                raise FileExistsError(key)
            for dep in upstream.values():
                self.read(dep)
            marker = path.with_suffix(".building")
            marker.touch()

            prefix = ".building-" + path.name + "-"
            for abandoned in path.parent.glob(prefix + "*"):
                if abandoned.is_dir() and not abandoned.is_symlink():
                    shutil.rmtree(abandoned)
            if path.exists():
                shutil.rmtree(path)
            tmp = make_temporary_directory(path.parent, prefix=prefix)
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
    if fields.get("status") in {"running", "prepared"}:
        body.pop("error_type", None)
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
