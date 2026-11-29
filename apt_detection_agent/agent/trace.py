"""当前轨迹读取、检查点关联和已提交决策记录组装。"""

from __future__ import annotations

import json
from pathlib import Path

from apt_detection_agent.environment.event_store import read_events
from apt_detection_agent.utils.storage import atomic_json
from apt_detection_agent.utils.configuration import MethodPaths

CHECKPOINT_SCHEMA_VERSION = "2.0"


def investigation_completed(metadata):
    """判断调查是否完成整个数据流或指定窗口片段。"""
    return (
        metadata.get("done") is True
        and metadata.get("termination_reason")
        in {"stream_exhausted", "window_range_complete"}
        and metadata.get("status") != "failed"
    )


def trace_path(root):
    """定位按窗口保存的自包含调用目录。"""
    return MethodPaths(Path(root), "agent").traces / "calls"


def run_metadata_path(root):
    """定位运行元数据文件。"""
    return MethodPaths(Path(root), "agent").runtime / "run.json"


def read_trace_document(path):
    """读取按窗口保存的决策目录或新格式可读导出。"""
    path = Path(path)
    return (
        {"events": read_events(path)} if path.is_dir() else json.loads(path.read_text())
    )


def iter_artifact_records(path, record=None):
    """逐条读取产物或选取指定序号，避免整体载入 JSONL。"""
    path = Path(path)
    if record is not None and record < 1:
        raise ValueError("record must be a positive one-based index")
    if path.is_dir():
        files = sorted(path.glob("win-*/call-*.json"))
        for index, file in enumerate(files, 1):
            if record is None or record == index:
                yield json.loads(file.read_text())
        return
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        if record is None:
            yield value
            return
        rows = value.get("events") if isinstance(value, dict) else value
        if not isinstance(rows, list) or record > len(rows):
            raise ValueError("record requires an existing array item or trace event")
        yield rows[record - 1]
        return
    if path.suffix != ".jsonl":
        raise ValueError("expected a JSON or JSONL artifact")
    count = 0
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            count += 1
            if record is None or count == record:
                yield json.loads(line)
                if record is not None:
                    return
    if record is not None:
        raise ValueError("record exceeds artifact length")


def read_investigation(root):
    """读取最终调查报告。"""
    return json.loads(
        (
            MethodPaths(Path(root), "agent").predictions / "investigation.json"
        ).read_text()
    )


def checkpoint_path(run_root, window_index):
    """定位第 x 窗开始调查前的检查点，窗口号从 1 开始。"""
    return (
        MethodPaths(Path(run_root), "agent").runtime
        / "checkpoints"
        / f"win-{window_index:06d}.json"
    )


def export_checkpoint(run_root, window_index, output):
    """按窗口号导出可读源路径引用，复用已有检查点而不复制环境状态。"""
    atomic_json(
        output,
        {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "checkpoint_path": str(checkpoint_path(run_root, window_index).resolve()),
        },
    )
    return str(Path(output).resolve())


def load_checkpoint(path):
    """直接读取指定窗口检查点；来源状态只读，续跑写入新实验。"""
    return checkpoint_document(path)[1]


def checkpoint_document(path):
    """解析检查点路径引用，返回实际源路径与状态正文。"""
    path = Path(path)
    value = json.loads(path.read_text())
    if "checkpoint_path" in value:
        return checkpoint_document(path.parent / value["checkpoint_path"])
    return path.resolve(), value


def assistant_text(raw_response):
    """从真实 API 或本地响应恢复思考及回答，保留正文而不重写决策。"""
    if "choices" in raw_response:
        message = raw_response["choices"][0]["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content")
        if reasoning is not None:
            return "<think>\n" + reasoning + "\n</think>\n\n" + content
    else:
        content = raw_response["text"]
    if "</think>" in content and not content.lstrip().startswith("<think>"):
        return "<think>\n" + content
    return content


def trace_steps(records):
    """按已提交事件组装决策记录，不重新执行工具或逐卡复核。"""
    calls = []
    current = None
    for row in records:
        kind, payload = row["kind"], row["payload"]
        if kind == "decision_start":
            current = {
                "start": payload,
                "operations": [],
                "cards": {"evidence": [], "anomalies": []},
                "wake": {},
                "valid": False,
            }
        elif current is not None:
            if kind == "llm":
                current["llm"] = payload
            elif kind == "memory_transaction":
                current["transaction"] = payload
                current["resolved_decision"] = payload["resolved_decision"]
                current["operations"] = payload["operations"]
                current["valid"] = True
            elif kind in {"validation_error", "execution_error", "cards", "wake"}:
                current[kind] = payload
            elif kind == "tool":
                current["result"] = payload
            elif kind == "decision_end":
                current["end"] = payload
                calls.append(current)
                current = None
    return calls
