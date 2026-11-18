"""检测器评分数据合同、部署加载与结果路径。"""

# 模块关系：标准评分行 → 分片及输入依赖存储 → 读取可见评分 → 完整性验证／部署描述加载；评分产生时间与被评分事件时间分别保留。

from __future__ import annotations

from math import isfinite
from pathlib import Path
import json

from artifacts import ResultStore
from env.schemas import AGENT_WINDOW_NS
from storage import (
    METHOD_NAMES,
    atomic_json,
    canonical,
    digest,
    file_hash,
    path_component,
)


# 输入：data_root：数据、结果或工作文件根目录。
#       dataset：数据分区标识；不能与其他分区的资源混用。
#       method：当前检测器或算法实现标识。
#       seed：实验随机种子。
#       experiment：实验名称，用作受限的单级结果目录名；默认 'default'。
#       result_root：数据、结果或工作文件根目录；默认 None。
# 返回：(Path(result_root) if result_root is not None else Path(data_root) /
# 'result/detectors') / path_component(dataset) / path_component(METHOD_NAMES.ge…。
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


# 用途：结合被评分事件上界和实际可用时间，计算该结果首次允许释放的 Agent 窗口右端。
# 输入：row：当前处理的一条记录或序列元素。
# 返回：max((event_max // AGENT_WINDOW_NS + 1) * AGENT_WINDOW_NS, (row['available_ns'] +
# AGENT_WINDOW_NS - 1) // AGENT_WINDOW_NS * AGENT_WINDOW_NS)。
def score_release_end(row):
    """First closed Agent window in which all scorer inputs are available."""

    event = row.get("score_event_time", row["event_ns"])
    event_max = row.get("event_time_max", event)
    return max(
        (event_max // AGENT_WINDOW_NS + 1) * AGENT_WINDOW_NS,
        ((row["available_ns"] + AGENT_WINDOW_NS - 1) // AGENT_WINDOW_NS)
        * AGENT_WINDOW_NS,
    )


# 用途：将重复输入依赖转为内容寻址引用，保持离线和在线评分行结构一致。
# 输入：rows：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
#       inputs：当前阶段的输入清单或依赖记录；默认 None。
# 返回：迭代产出：row。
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


# 用途：按分片策略写出评分行与输入依赖索引，返回可验证的评分产物清单。
# 输入：root：所属组件的根目录或产物存储对象。
#       rows：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
#       max_rows：评分分片的容量上限和分片规则；默认 10000。
#       shard_by：评分分片的容量上限和分片规则；默认 'rows'。
# 返回：字典（score_root, shards, score_hash）。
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

    # 用途：写出当前累积评分分片并更新索引。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None。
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


# 输入：path：待读取、写入或核验的路径。
# 返回：artifact。
def read_score_stream(path):
    """评分目录相对索引文件定位，支持阶段产物的原子目录发布。"""
    path = Path(path)
    artifact = json.loads(path.read_text())
    artifact["score_root"] = str((path.parent / artifact["score_root"]).resolve())
    return artifact


# 用途：只迭代当前公开上界允许读取的评分行，不提前暴露未来依赖。
# 输入：artifact：已发布产物或其内容引用。
#       visible_until_exclusive：当前允许公开数据的 UTC 纳秒上界，右端不含。
# 返回：迭代产出：artifact['rows']；或 None；或 row。
def iter_visible_rows(artifact, visible_until_exclusive):
    if artifact.get("artifact_kind") == "runtime_resources":
        raise ValueError("runtime resources require window inference, not score replay")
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


# 用途：核验评分分片、行数、哈希与时间门控信息，返回校验摘要。
# 输入：artifact：已发布产物或其内容引用。
# 返回：字典（row_count, score_hash, time_gate_verified）。
def verify_score_artifact(artifact):
    if artifact.get("artifact_kind") == "runtime_resources":
        raise ValueError(
            "offline scores unavailable; prepare a separate experiment with offline_scoring=true"
        )
    if artifact["score_hash"] != digest(artifact.get("rows", artifact.get("shards"))):
        raise ValueError("score index checksum mismatch")
    if (
        artifact.get("fit_split") != "train"
        or artifact.get("calibration_split") != "validation"
    ):
        raise ValueError("detector fit/calibration split mismatch")
    thresholds = artifact["threshold"]
    if not all(
        isfinite(value)
        for value in (
            thresholds.values() if isinstance(thresholds, dict) else [thresholds]
        )
    ):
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
            or row["percentile"] is not None
            and not 0 <= row["percentile"] <= 1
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


# 用途：按产物类型校验准备结果；运行资源不伪装成零行评分。
# 输入：artifact：准备阶段发布的资源清单或显式离线评分清单。
# 返回：用于部署冻结的验证摘要；资源缺失、文件篡改或边界错误时抛 ValueError。
def verify_prepared_artifact(artifact):
    if artifact.get("artifact_kind") != "runtime_resources":
        return verify_score_artifact(artifact)
    if (
        artifact.get("fit_split") != "train"
        or artifact.get("calibration_split") != "validation"
    ):
        raise ValueError("detector fit/calibration split mismatch")
    if any(key in artifact for key in ("rows", "shards", "score_hash", "score_root")):
        raise ValueError("runtime resources must not contain offline scores")
    if not artifact.get("runtime_backend") or not artifact.get("resource_files"):
        raise ValueError("runtime resources require a backend and frozen files")
    threshold = artifact["threshold"]
    if not all(
        isfinite(v)
        for v in (threshold.values() if isinstance(threshold, dict) else [threshold])
    ):
        raise ValueError("non-finite threshold")
    for reference in artifact["resource_files"]:
        if file_hash(reference["path"]) != reference["hash"]:
            raise ValueError("prepared runtime resource changed: " + reference["path"])
    return {
        "artifact_kind": "runtime_resources",
        "resource_hash": digest(artifact["resource_files"]),
    }


# 用途：读取冻结的推理部署描述及清单，按给定身份校验资源。
# 输入：path：待读取、写入或核验的路径。
#       expected_hash：调用方声明的预期内容身份；默认 None。
# 返回：(artifact, manifest)。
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
        if verify_prepared_artifact(artifact) != manifest["verification"]:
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
