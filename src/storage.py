"""不可变产物、内容寻址缓存、部署清单与兼容读取。"""

from __future__ import annotations

from contextlib import contextmanager
from math import isfinite
from pathlib import Path
import fcntl
import hashlib
import json
import os
import pickle
import shutil
import tempfile
import types
import uuid

import yaml

# 提供确定性序列化、内容哈希和原子 JSON 写入工具。


# 读取配置或公开产物；文件访问权限由调用角色决定。
def read_json(path):
    return json.loads(Path(path).read_text())


# ── 基础序列化与原子写入 ──
# 将数据编码为字段顺序稳定的 JSON 字符串。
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


# 计算规范化数据的 SHA-256 内容标识。
def digest(value):
    return "sha256:" + hashlib.sha256(canonical(value).encode()).hexdigest()


# 分块读取文件并计算其 SHA-256 指纹。
def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


# 先写临时文件再替换目标，发布完整的 JSON 内容。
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


# ── 可读结果路径与索引 ──
def detector_result_root(
    data_root, dataset, method, seed, experiment="default", *, result_root=None
):
    """数据盘根目录下的真实实验目录，不创建别名或软链接。"""
    return (
        (
            Path(result_root)
            if result_root is not None
            else Path(data_root) / "result/detectors"
        )
        / path_component(dataset)
        / path_component(METHOD_NAMES.get(method, method))
        / f"seed-{seed}"
        / path_component(experiment)
    )


def update_run(root, **fields):
    """集中保存状态、产物引用和评价状态，保留其他阶段已写入的字段。"""
    path = Path(root) / "run.json"
    body = json.loads(path.read_text()) if path.exists() else {}
    body.update(fields)
    atomic_json(path, body, indent=2)
    return body


# 根据实际结果目录刷新总索引。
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


# 以内容寻址、进程锁和原子发布管理检测器产物依赖图。


# 同步目录元数据以持久化产物发布操作。
def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# 枚举产物内的普通文件并拒绝链接和越界路径。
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


# 通过操作系统锁判断未完成的产物发布是否仍在运行。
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


# ── 正式结果发布 ──
class ResultStore:
    """以可读路径保存实体；内容键只用于索引和验证，不再建立缓存副本。

    共享预处理保存在 data/processed，权重和评分保存在所属实验。
    index.json 记录完整性与复用关系；每个实验的 run.json 提供直接路径。
    """

    # 初始化实例的参数、依赖和状态。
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
                    # 训练记录从构建区直接移到训练目录；权重只保留一个实体。
                    if kind in {"detector_weights", "candidate_weights"}:
                        training = self.run / "training"
                        training.mkdir(parents=True, exist_ok=True)
                        for name in (
                            "metrics",
                            "figures",
                            "metadata",
                            "fit.json",
                            "early-stopping.json",
                        ):
                            source = temporary / name
                            if source.exists():
                                target = training / name
                                if target.exists():
                                    # 这里只覆盖当前未完成模型的训练记录，不触碰已发布权重。
                                    if target.is_dir():
                                        shutil.rmtree(target)
                                    else:
                                        target.unlink()
                                source.rename(target)
                    if (
                        kind in {"detector_weights", "candidate_weights"}
                        and (temporary / "weights.pt").exists()
                    ):
                        # builder 已恢复最佳状态并保存最终权重；训练内部暂存文件不再发布。
                        (temporary / "best_validation.pt").unlink(missing_ok=True)
                    checksums = {
                        n: file_hash(p) for n, p in _payload_files(temporary).items()
                    }
                    for payload in _payload_files(temporary).values():
                        with payload.open("rb") as handle:
                            os.fsync(handle.fileno())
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


# ── 共享缓存发布与恢复 ──
# 管理可校验、不可变的内容寻址产物。
class ArtifactStore:
    """Immutable content-addressed DAG nodes, process locks, and atomic publication."""

    # 初始化实例的参数、依赖和状态。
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
                checksums = {}
                for name, file in _payload_files(tmp).items():
                    with open(file, "rb") as f:
                        os.fsync(f.fileno())
                    checksums[name] = file_hash(file)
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


# 保存可校验的窗口评分分片及共享的源事件引用。


# ── 评分分片与因果可见性 ──
# 计算评分全部输入就绪后的首个完整 Agent 窗口终点。
def score_release_end(row):
    """First closed Agent window in which all scorer inputs are available."""
    from env.schemas import AGENT_WINDOW_NS

    event = row.get("score_event_time", row["event_ns"])
    event_max = row.get("event_time_max", event)
    return max(
        (event_max // AGENT_WINDOW_NS + 1) * AGENT_WINDOW_NS,
        ((row["available_ns"] + AGENT_WINDOW_NS - 1) // AGENT_WINDOW_NS)
        * AGENT_WINDOW_NS,
    )


# 将重复的原生输入列表转换为共享内容引用。
def compact_score_rows(rows, inputs=None):
    """Use the same content-addressed input references as on-disk score shards.

    Runtime rows may share a large immutable native graph input list. Hash each
    shared list once per traversal, without serializing it once per score row.
    Optional inputs makes a diagnostic self-contained without duplicating lists.
    """
    references = {}
    for original in rows:
        row = dict(original)
        if "required_edge_ids" in row:
            required = row.pop("required_edge_ids")
            identity = id(required)
            if identity not in references:
                references[identity] = (required, digest(required))
            ref = references[identity][1]
            row["required_input_ref"] = ref
            if inputs is not None:
                inputs.setdefault(ref, required)
        yield row


# 按评分释放窗口写入分片并记录指纹。
def write_score_shards(root, rows, max_rows=10000, shard_by="rows"):
    if shard_by not in {"rows", "event_day"}:
        raise ValueError("invalid shard policy")
    if max_rows < 1:
        raise ValueError("positive shard size required")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    shards = []
    buffer = []
    previous = None
    inputs = {}
    last_input = None
    shard_inputs = {}

    # 写出当前累积评分分片并更新索引。
    def flush():
        if not buffer:
            return
        path = root / f"scores-{len(shards):06}.jsonl"
        with path.open("w") as f:
            for row in buffer:
                f.write(canonical(row) + "\n")
        shards.append(
            {
                "path": path.name,
                "checksum": file_hash(path),
                "count": len(buffer),
                "min_available_ns": min(r["available_ns"] for r in buffer),
                "max_available_ns": max(r["available_ns"] for r in buffer),
                "input_refs": dict(shard_inputs),
            }
        )
        buffer.clear()
        shard_inputs.clear()

    # 逐行归一化共享输入并按窗口累积评分分片。
    for original in rows:
        if previous is not None and original["available_ns"] < previous:
            raise ValueError("scores must be stream ordered")
        if (
            shard_by == "event_day"
            and previous is not None
            and original["available_ns"] // 86400000000000 != previous // 86400000000000
        ):
            flush()
        row = dict(original)
        required = row.pop("required_edge_ids")
        cached = last_input
        if cached is not None and cached[0] is required:
            ref = cached[1]
        else:
            ref = digest(required)
            last_input = (required, ref)
        if ref not in inputs:
            path = root / "inputs" / (ref[7:] + ".json")
            atomic_json(path, required)
            inputs[ref] = {
                "path": str(path.relative_to(root)),
                "checksum": file_hash(path),
                "count": len(required),
            }
        row["required_input_ref"] = ref
        shard_inputs[ref] = inputs[ref]
        previous = row["available_ns"]
        buffer.append(row)
        if len(buffer) >= max_rows:
            flush()
    flush()
    atomic_json(
        root / "score_index.json", {"shards": shards, "index_hash": digest(shards)}
    )
    return {"score_root": str(root), "shards": shards, "score_hash": digest(shards)}


# 仅迭代当前可见时间前缀内的已校验评分。
def iter_visible_rows(artifact, visible_until_exclusive):
    if "rows" in artifact:
        yield from artifact["rows"]
        return
    root = Path(artifact["score_root"]).resolve()
    inputs = {}
    if artifact["score_hash"] != digest(artifact["shards"]):
        raise ValueError("score shard index changed")
    # 按可见时间选择分片并校验内容后流式读取。
    for shard in artifact["shards"]:
        if shard["min_available_ns"] > visible_until_exclusive:
            continue
        path = (root / shard["path"]).resolve()
        if root not in path.parents or file_hash(path) != shard["checksum"]:
            raise ValueError("score shard corrupt")
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if row["available_ns"] > visible_until_exclusive:
                    continue
                if "required_input_ref" in row:
                    ref = row.pop("required_input_ref")
                    descriptor = shard["input_refs"][ref]
                    if ref not in inputs:
                        source = (root / descriptor["path"]).resolve()
                        if (
                            root not in source.parents
                            or file_hash(source) != descriptor["checksum"]
                        ):
                            raise ValueError("scorer input corrupt")
                        values = json.loads(source.read_text())
                        if (
                            not isinstance(values, list)
                            or len(values) != descriptor["count"]
                            or digest(values) != ref
                        ):
                            raise ValueError("scorer input identity mismatch")
                        inputs.clear()  # retain only the current native window
                        inputs[ref] = values
                    row["required_edge_ids"] = inputs[ref]
                yield row


# 只读校验已部署检测器的产物、依赖身份与评分清单。


# 检查评分产物的内容指纹和结构完整性。
def verify_score_artifact(artifact):
    if artifact["score_hash"] != digest(artifact.get("rows", artifact.get("shards"))):
        raise ValueError("score index checksum mismatch")
    if (
        artifact.get("fit_split") != "train"
        or artifact.get("calibration_split") != "validation"
    ):
        raise ValueError("detector fit/calibration split mismatch")
    if not isfinite(artifact["threshold"]):
        raise ValueError("non-finite threshold")
    previous, count = None, 0
    required_object, required_set = None, None
    # 逐行核验全部评分及其共享输入关联。
    for row in iter_visible_rows(artifact, 2**63 - 1):
        # The shard reader owns each checksummed input list and never mutates it.
        # Keep only the current window, while checking lineage for every score.
        required = row["required_edge_ids"]
        if required is not required_object:
            required_object, required_set = required, set(required)
        if (
            not isinstance(row["event_ns"], int)
            or not isinstance(row["available_ns"], int)
            or row["available_ns"] < row["event_ns"]
            or previous is not None
            and row["available_ns"] < previous
            or not isfinite(row["score"])
            or not 0 <= row["percentile"] <= 1
            or not row["node_uuids"]
            or not all(n.startswith("node:") for n in row["node_uuids"])
            or not row["required_edge_ids"]
            or not set(row["edge_ids"]) <= required_set
        ):
            raise ValueError("score UUID/input/time/card lineage invalid")
        previous = row["available_ns"]
        count += 1
    return {
        "row_count": count,
        "score_hash": artifact["score_hash"],
        "time_gate_verified": True,
    }


# ── 部署与模型权重读取 ──
# 加载部署清单并验证其冻结依赖与评分产物。
def load_deployment(path, expected_hash=None):
    path = Path(path)
    if path.name == "run.json":
        run = json.loads(path.read_text())
        manifest = run.get("deployment")
        if not manifest:
            raise FileNotFoundError("detector preparation is incomplete")
        body = {k: v for k, v in manifest.items() if k != "deployment_hash"}
        if (
            digest(body) != manifest.get("deployment_hash")
            or digest(manifest["identity"]) != manifest["job_key"]
        ):
            raise ValueError("deployment identity changed")
        if expected_hash and expected_hash != manifest["deployment_hash"]:
            raise ValueError("deployment differs from pinned resource")
        artifact = manifest["artifact"]
        if verify_score_artifact(artifact) != manifest["verification"]:
            raise ValueError("deployment score stream changed")
        # 权重与特征复用前也校验；不能只验证小型 run.json。
        store = ResultStore(
            manifest["artifact_store"], path.parent, artifact["partition"]
        )
        for key in manifest.get("parents", {}).values():
            store.read(key)
        return artifact, manifest
    if any(
        (path.parent / name).is_symlink()
        for name in (
            "manifest.json",
            "READY",
            "cards-index.json",
            "score_artifact.json",
        )
    ):
        raise ValueError("deployment files must be regular immutable files")
    if not (path.parent / "READY").is_file():
        raise FileNotFoundError("deployment not ready")
    manifest = json.loads(path.read_text())
    body = {k: v for k, v in manifest.items() if k != "deployment_hash"}
    if manifest.get("status") != "COMPLETE" or digest(body) != manifest.get(
        "deployment_hash"
    ):
        raise ValueError("deployment identity changed")
    if digest(manifest["identity"]) != manifest["job_key"]:
        raise ValueError("deployment job key differs from source/code identity")
    if expected_hash and expected_hash != manifest["deployment_hash"]:
        raise ValueError("deployment differs from pinned resource")
    if (path.parent / "READY").read_text().strip() != manifest["deployment_hash"]:
        raise ValueError("deployment READY identity differs")
    if file_hash(path.parent / "cards-index.json") != manifest["cards_index_hash"]:
        raise ValueError("cards index changed")
    artifact_path = path.parent / "score_artifact.json"
    if file_hash(artifact_path) != manifest["artifact_file_hash"]:
        raise ValueError("deployment artifact changed")
    artifact = json.loads(artifact_path.read_text())
    verification = verify_score_artifact(artifact)
    if verification != manifest["verification"] or verification != json.loads(
        (path.parent / "cards-index.json").read_text()
    ):
        raise ValueError("deployment verification summary differs from score stream")
    if manifest["parents"] != artifact.get("dependency_hashes", {}):
        raise ValueError("deployment dependency identity differs")
    if (
        artifact.get("shards") is not None
        and sum(s["count"] for s in artifact["shards"]) != verification["row_count"]
    ):
        raise ValueError("deployment score row count differs from shard index")
    return artifact, manifest


# 仅用于已校验的历史Torch缓存；不注册旧模块，也不原地改写共享文件。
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
                }
                and name == "CollatableTemporalData"
            ):
                from preprocessing.graphs import CollatableTemporalData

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


# ── 输入身份与配置快照 ──
# 枚举输入资源文件身份。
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


# 核验输入清单引用的资源仍一致。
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


def save_settings(settings, output):
    """结果目录保存解析后的参数；不覆盖另一组实验的配置。"""
    path = output / "config.yaml"
    if path.exists():
        if yaml.safe_load(path.read_text()) != settings:
            raise ValueError(
                "output already contains a different experiment configuration"
            )
        return
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False))
