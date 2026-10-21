"""实验产物的校验、目录发布和索引维护。"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import fcntl
import json
import os
import shutil
import tempfile

from storage import digest, file_hash, atomic_json, path_component


def update_run(root, **fields):
    """集中保存状态、产物引用和评价状态，保留其他阶段已写入的字段。"""
    path = Path(root) / "run.json"
    body = json.loads(path.read_text()) if path.exists() else {}
    body.update(fields)
    atomic_json(path, body, indent=2)
    return body


def refresh_result_index(data_root, *, result_root=None):
    root = Path(result_root) if result_root is not None else Path(data_root) / "result"
    results = []
    for path in sorted(root.glob("detectors/*/*/seed-*/*/run.json")):
        run = json.loads(path.read_text())
        if run.get("status") != "prepared":
            continue
        results.append(
            {
                "path": str(path.parent.relative_to(root)),
                "effectiveness": run.get("evaluation", {}).get(
                    "effectiveness", "not_measured"
                ),
                "inference_and_realtime": run.get("performance", {}).get(
                    "status", "not_measured"
                ),
            }
        )
    atomic_json(
        root / "index.json",
        {
            "prepared_count": len(results),
            "effectiveness_complete_count": sum(
                r["effectiveness"] == "complete" for r in results
            ),
            "queue_status": str(Path(data_root) / "jobs/detectors/status.json"),
            "results": results,
        },
        indent=2,
    )


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _payload_files(path):
    """Reject links and special files; only regular, contained payload is reusable."""
    result = {}
    for item in sorted(path.rglob("*")):
        if item.is_symlink():
            raise ValueError("artifact cannot contain symbolic links")
        if item.is_file():
            name = item.relative_to(path).as_posix()
            if name not in {"READY", "manifest.json"}:
                result[name] = item
        elif not item.is_dir():
            raise ValueError("artifact cannot contain special files")
    return result


def _sync_payload_checksums(path):
    """同步构建完成的文件并计算清单；布局和完成标记由发布者决定。"""
    checksums = {}
    for name, payload in _payload_files(path).items():
        with payload.open("rb") as handle:
            os.fsync(handle.fileno())
        checksums[name] = file_hash(payload)
    return checksums


def pending_publication_state(path):
    """An unfinished publisher is alive only while its OS lock is held."""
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


class ResultStore:
    """以可读路径保存实体；内容键只用于索引和验证，不再建立缓存副本。

    共享预处理保存在 data/processed，权重和评分保存在所属实验。
    index.json 记录完整性与复用关系；每个实验的 run.json 提供直接路径。
    """

    def __init__(self, root, run, dataset):
        self.root, self.run = Path(root).resolve(), Path(run).resolve()
        self.dataset = path_component(dataset)
        self.root.mkdir(parents=True, exist_ok=True)

    # 由阶段参数与依赖生成产物身份。
    def key(self, kind, config, upstream):
        return digest({"kind": kind, "config": config, "upstream": upstream})

    # 读取职责目录中的产物索引。
    def _index(self):
        path = self.root / "index.json"
        return json.loads(path.read_text()) if path.exists() else {}

    # 定位指定阶段产物目录。
    def path(self, key):
        item = self._index().get(key)
        if not item:
            raise FileNotFoundError(key)
        return Path(item["path"])

    # 读取已经发布的有效产物。
    def read(self, key):
        item = self._index().get(key)
        if not item:
            raise FileNotFoundError(key)
        if digest(item["identity"]) != key:
            raise ValueError("artifact identity mismatch")
        path = Path(item["path"])
        if path.is_symlink() or not path.is_dir():
            raise ValueError("artifact path is missing or is a link")
        actual = {n: file_hash(p) for n, p in _payload_files(path).items()}
        if actual != item["checksums"]:
            raise ValueError("artifact payload inventory or checksum mismatch")
        return path, item

    # 确定阶段产物的可读保存路径。
    def _destination(self, kind, key):
        destinations = {
            "fit": "model/weights",
            "calibrate": "model/calibration",
            "score": "scores",
            "detector_weights": "model/weights",
            "candidate_weights": "model/weights",
            "normal_statistics": "model/weights",
            "candidate_text_reference": "model/text",
            "frozen_inference_resources": "model/inference",
            "calibration": "model/calibration",
            "candidate_calibration": "model/calibration",
            "statistics_calibration": "model/calibration",
            "score_stream": "scores",
            "candidate_score_stream": "scores",
            "statistics_scores": "scores",
        }
        if kind in destinations:
            return self.run / destinations[kind]
        # 特征包含 snapshot、参数与 seed 身份；只有键完全相同时才共享。
        return self.root / self.dataset / kind / key[7:]

    def materialize(self, kind, config, upstream, builder):
        identity = {"kind": kind, "config": config, "upstream": upstream}
        key = digest(identity)
        locks = self.root / ".locks"
        locks.mkdir(exist_ok=True)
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
                    checksums = _sync_payload_checksums(temporary)
                    temporary.rename(path)
                    _sync_directory(path.parent)
                    with (locks / "index").open("a") as catalog_lock:
                        fcntl.flock(catalog_lock, fcntl.LOCK_EX)
                        catalog = self._index()
                        catalog[key] = {
                            "path": str(path.resolve()),
                            "identity": identity,
                            "checksums": checksums,
                        }
                        atomic_json(self.root / "index.json", catalog, indent=2)
                finally:
                    shutil.rmtree(temporary, ignore_errors=True)
            refs = (
                json.loads((self.run / "run.json").read_text()).get("artifacts", {})
                if (self.run / "run.json").exists()
                else {}
            )
            refs[key] = {"kind": kind, "path": str(path.resolve())}
            update_run(self.run, artifacts=refs)
            return key, path


class ArtifactStore:
    """Immutable content-addressed DAG nodes, process locks, and atomic publication."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # 根据阶段及依赖内容计算产物键。
    def key(self, kind, config, upstream):
        return digest({"kind": kind, "config": config, "upstream": upstream})

    # 解析产物键对应的存储目录。
    def path(self, key):
        if (
            not key.startswith("sha256:")
            or len(key) != 71
            or any(c not in "0123456789abcdef" for c in key[7:])
        ):
            raise ValueError("invalid content key")
        return self.root / key[7:]

    # 读取并校验已发布产物的清单和文件。
    def read(self, key):
        path = self.path(key)
        if path.is_symlink():
            raise ValueError("artifact directory cannot be a symbolic link")
        if not (path / "READY").is_file():
            raise FileNotFoundError("artifact not ready")
        if (path / "READY").is_symlink() or (path / "manifest.json").is_symlink():
            raise ValueError("artifact metadata cannot be a symbolic link")
        manifest = json.loads((path / "manifest.json").read_text())
        if (
            manifest.get("status") != "COMPLETE"
            or (path / "READY").read_text() != key
            or manifest["key"] != key
            or digest(manifest["identity"]) != key
        ):
            raise ValueError("artifact identity mismatch")
        files = _payload_files(path)
        if set(files) != set(manifest["checksums"]):
            raise ValueError("artifact payload inventory mismatch")
        for name, checksum in manifest["checksums"].items():
            target = (path / name).resolve()
            if path.resolve() not in target.parents or file_hash(target) != checksum:
                raise ValueError("artifact checksum mismatch")
        return path, manifest

    # 复用已验证产物，或在独占锁下构建缺失产物。
    def materialize(self, kind, config, upstream, builder):
        """Read a verified DAG node, or build it once under the existing lock."""
        key = self.key(kind, config, upstream)
        try:
            path, _ = self.read(key)
        except FileNotFoundError:
            try:
                with self.build(kind, config, upstream) as (_, temporary):
                    builder(temporary)
            except FileExistsError:
                pass  # Another publisher completed this same node under the lock.
            path, _ = self.read(key)
        return key, path

    # 报告产物的存在、完整性与构建状态。
    def state(self, key):
        try:
            self.read(key)
            return "COMPLETE"
        except (ValueError, KeyError, TypeError):
            return "FAILED"
        except FileNotFoundError:
            return pending_publication_state(self.path(key))

    # 在临时目录构建产物并原子发布完成结果。
    @contextmanager
    def build(self, kind, config, upstream):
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
            # The key-specific prefix permits safe cleanup after a dead writer,
            # while holding this artifact lock, without touching other jobs.
            prefix = ".building-" + key[7:] + "-"
            for abandoned in self.root.glob(prefix + "*"):
                if abandoned.is_dir() and not abandoned.is_symlink():
                    shutil.rmtree(abandoned)
            if path.exists():
                # A final directory without READY is an incomplete publication.
                # COMPLETE but corrupted artifacts are rejected by read above.
                shutil.rmtree(path)
            tmp = Path(tempfile.mkdtemp(prefix=prefix, dir=self.root))
            try:
                yield key, tmp
                if (tmp / "READY").exists() or (tmp / "manifest.json").exists():
                    raise ValueError("artifact publication metadata is reserved")
                checksums = _sync_payload_checksums(tmp)
                atomic_json(
                    tmp / "manifest.json",
                    {
                        "status": "COMPLETE",
                        "key": key,
                        "identity": identity,
                        "checksums": checksums,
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
                    _sync_directory(directory)
                _sync_directory(tmp)
                os.rename(tmp, path)
                _sync_directory(self.root)
                path.with_suffix(".failed.json").unlink(missing_ok=True)
            except BaseException as exc:
                atomic_json(
                    path.with_suffix(".failed.json"), {"error_type": type(exc).__name__}
                )
                shutil.rmtree(tmp, ignore_errors=True)
                raise
            finally:
                marker.unlink(missing_ok=True)
