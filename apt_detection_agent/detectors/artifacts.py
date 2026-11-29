"""检测器评分数据合同、部署加载与结果路径。"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import yaml

from apt_detection_agent.utils.configuration import MethodPaths, WINDOW_NS
from apt_detection_agent.utils.storage import (
    atomic_json,
    canonical,
    digest,
)


def score_release_end(row):
    """计算全部输入可用后的首个完整 Agent 窗口结束时刻。"""

    event = row.get("score_event_time", row["event_ns"])
    event_max = row.get("event_time_max", event)
    return max(
        (event_max // WINDOW_NS + 1) * WINDOW_NS,
        ((row["available_ns"] + WINDOW_NS - 1) // WINDOW_NS) * WINDOW_NS,
    )


def compact_score_rows(rows, inputs=None):
    """将共享输入列表转为内容引用，同一列表每次遍历只计算一次摘要。"""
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


def write_score_shards(root, rows, max_rows=10000, shard_by="rows"):
    """按行数或日期写入评分分片，将重复输入列表单独保存。"""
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

    def flush():
        """发布当前评分缓冲及其输入引用，随后清空分片状态。"""
        if not buffer:
            return
        path = root / f"scores-{len(shards):06}.jsonl"
        with path.open("w") as f:
            for row in buffer:
                f.write(canonical(row) + "\n")
        shards.append(
            {
                "path": path.name,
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
            ref = f"input-{len(inputs):06}"
            last_input = (required, ref)
        if ref not in inputs:
            path = root / "inputs" / (ref + ".json")
            atomic_json(path, required)
            inputs[ref] = {
                "path": str(path.relative_to(root)),
                "count": len(required),
            }
        row["required_input_ref"] = ref
        shard_inputs[ref] = inputs[ref]
        previous = row["available_ns"]
        buffer.append(row)
        if len(buffer) >= max_rows:
            flush()
    flush()
    atomic_json(root / "score_index.json", {"shards": shards})
    return {"score_root": str(root), "shards": shards}


def read_score_stream(path):
    """评分目录相对索引文件定位，支持阶段产物的原子目录发布。"""
    path = Path(path)
    artifact = json.loads(path.read_text())
    artifact["score_root"] = str((path.parent / artifact["score_root"]).resolve())
    return artifact


def iter_visible_rows(artifact, visible_until_exclusive):
    """按可见时间流式读取评分及共享输入，不计算文件摘要。"""
    if artifact.get("artifact_kind") == "runtime_resources":
        raise ValueError("runtime resources require window inference, not score replay")
    if "rows" in artifact:
        yield from artifact["rows"]
        return
    root = Path(artifact["score_root"]).resolve()
    inputs = {}
    for shard in artifact["shards"]:
        if shard["min_available_ns"] > visible_until_exclusive:
            continue
        with (root / shard["path"]).open() as handle:
            for line in handle:
                row = json.loads(line)
                if row["available_ns"] > visible_until_exclusive:
                    continue
                if "required_input_ref" in row:
                    ref = row.pop("required_input_ref")
                    if ref not in inputs:
                        descriptor = shard["input_refs"][ref]
                        inputs.clear()
                        inputs[ref] = json.loads(
                            (root / descriptor["path"]).read_text()
                        )
                    row["required_edge_ids"] = inputs[ref]
                yield row


def publish_deployment(path, manifest, config_path):
    """配置只保存一份，部署清单通过可读路径引用冻结推理参数。"""
    manifest = deepcopy(manifest)
    artifact = manifest["artifact"]
    backend = artifact["runtime_backend"]
    configuration = yaml.safe_load(Path(config_path).read_text())
    options = dict(backend)
    options["resources"] = MethodPaths.from_method_directory(
        Path(path).parent
    ).detector_resources()
    options.pop("algorithm", None)
    options.pop("threshold", None)
    if "profile" in options:
        fit = configuration.get("detector", {}).get("fit", {})
        options["profile"] = {
            name: value
            for name, value in options["profile"].items()
            if name not in fit or value != fit[name]
        }
    configuration["inference"] = options
    Path(config_path).write_text(
        yaml.safe_dump(configuration, allow_unicode=True, sort_keys=False)
    )
    artifact["runtime_backend"] = {"config_path": str(config_path)}
    artifact.pop("threshold", None)
    atomic_json(path, manifest)


def load_deployment(path):
    """启动时读取部署引用和冻结配置，不在逐窗口推理中重复读取。"""
    manifest = json.loads(Path(path).read_text())
    artifact = manifest["artifact"]
    configuration = yaml.safe_load(
        Path(artifact["runtime_backend"]["config_path"]).read_text()
    )
    backend = dict(configuration["inference"])
    if "profile" in backend:
        backend["profile"] = {
            **configuration.get("detector", {}).get("fit", {}),
            **backend["profile"],
        }
    if "algorithm" in configuration:
        backend["algorithm"] = configuration["algorithm"]
    artifact["runtime_backend"] = backend
    calibration = Path(backend["resources"]["calibration"]["path"])
    artifact["threshold"] = json.loads(calibration.read_text())["threshold"]
    if backend["method"] != "ocr_apt":
        backend["threshold"] = artifact["threshold"]
    return artifact, manifest
