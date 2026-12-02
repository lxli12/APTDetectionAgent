"""管理调查产物复用、覆盖及检查点关联，读取已提交决策记录。"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from apt_detection_agent.environment.event_store import read_events
from apt_detection_agent.utils.storage import atomic_json
from apt_detection_agent.utils.configuration import MethodPaths, ResumeStateMismatch, load_yaml
from apt_detection_agent.environment.windows import task_inputs

CHECKPOINT_SCHEMA_VERSION = "6.0"
EXECUTION_RECORD = "execution.json"


def investigation_completed(metadata):
    """判断调查是否完成整个数据流或指定窗口片段。"""
    return (
        metadata.get("done") is True
        and metadata.get("termination_reason") in {"stream_exhausted", "window_range_complete"}
        and metadata.get("status") != "failed"
    )


def same_run_configuration(previous, current):
    """直接比较冻结配置原值，执行额度不改变调查输入。"""
    return {**previous, "task": task_inputs(previous["task"])} == {**current, "task": task_inputs(current["task"])}


def prepare_agent_run(config, output, resume=False, *, execution_devices):
    """完成则复用，明确请求且有检查点则恢复，其余情况仅重置本次调查产物。"""
    paths = MethodPaths(Path(output), "agent")
    saved = paths.results / "config.yaml"
    same = saved.is_file() and same_run_configuration(load_yaml(saved), config)
    if same and completed_agent_output(paths, execution_devices):
        return True, False
    if resume and (paths.runtime / "checkpoint.json").is_file():
        if not same:
            raise ResumeStateMismatch("effective configuration changed; preserve the checkpoint and start a separate experiment")
        return False, True
    reset_agent_output(config, output)
    return False, False


def reset_agent_output(config, output):
    """覆盖本次调查产物，保留配置和作为输入的外部检测器缓存。"""
    paths = MethodPaths(Path(output), "agent")
    directories = [paths.runtime, paths.traces, paths.predictions, paths.logs]
    mini = MethodPaths(Path(output), "mini-agent")
    directories.extend((mini.runtime, mini.traces, mini.predictions, mini.logs))
    if not config["environment"]["execution"].get("cache_root"):
        directories.append(Path(output) / "runtime/environment/windows")
    for directory in directories:
        if directory.is_dir():
            shutil.rmtree(directory)
    if paths.results.is_dir():
        for path in paths.results.iterdir():
            if path.name == "config.yaml":
                continue
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    if mini.results.is_dir():
        shutil.rmtree(mini.results)


def completed_agent_output(paths, execution_devices):
    """启动时一次确认终止状态、最终报告和实际设备记录完整。"""
    required = [
        paths.runtime / "run.json",
        paths.runtime / EXECUTION_RECORD,
        paths.results / "resources.json",
        paths.predictions / "investigation.json",
        paths.predictions / "report.md",
    ]
    if not all(path.is_file() for path in required):
        return False
    try:
        metadata = json.loads((paths.runtime / "run.json").read_text())
        devices = json.loads((paths.runtime / EXECUTION_RECORD).read_text())
        resources = json.loads((paths.results / "resources.json").read_text())
        investigation = json.loads((paths.predictions / "investigation.json").read_text())
        return (
            investigation_completed(metadata)
            and devices == execution_devices
            and "runtime" in resources
            and "tools" in resources
            and "cases" in investigation
            and "alerts" in investigation
        )
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError, AttributeError):
        return False


def record_execution_devices(output, execution_devices):
    """在本次运行返回后记录实际选卡，供后续完成判定复用。"""
    atomic_json(MethodPaths(Path(output), "agent").runtime / EXECUTION_RECORD, execution_devices)


def trace_path(root):
    """定位按窗口保存的自包含调用目录。"""
    return MethodPaths(Path(root), "agent").traces / "calls"


def run_metadata_path(root):
    """定位运行元数据文件。"""
    return MethodPaths(Path(root), "agent").runtime / "run.json"


def read_trace_document(path):
    """读取按窗口保存的决策目录或新格式可读导出。"""
    path = Path(path)
    return {"events": read_events(path)} if path.is_dir() else json.loads(path.read_text())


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
    return json.loads((MethodPaths(Path(root), "agent").predictions / "investigation.json").read_text())


def checkpoint_path(run_root, window_index):
    """定位第 x 窗开始调查前的检查点，窗口号从 1 开始。"""
    return MethodPaths(Path(run_root), "agent").runtime / "checkpoints" / f"win-{window_index:06d}.json"


def export_checkpoint(run_root, window_index, output):
    """按窗口号导出可读源路径引用，复用已有检查点而不复制环境状态。"""
    atomic_json(
        output, {"schema_version": CHECKPOINT_SCHEMA_VERSION, "checkpoint_path": str(checkpoint_path(run_root, window_index).resolve())}
    )
    return str(Path(output).resolve())


def load_checkpoint(path):
    """直接读取指定窗口检查点；来源状态只读，续跑写入新实验。"""
    state = checkpoint_document(path)[1]
    if state.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ResumeStateMismatch(f"checkpoint schema {state.get('schema_version')!r} differs from {CHECKPOINT_SCHEMA_VERSION!r}; use its exact historical source or start a new experiment")
    return state


def checkpoint_document(path):
    """解析检查点路径引用，返回实际源路径与状态正文。"""
    path = Path(path)
    value = json.loads(path.read_text())
    if "checkpoint_path" in value:
        return checkpoint_document(path.parent / value["checkpoint_path"])
    return path.resolve(), value


def trace_steps(records):
    """按已提交事件组装决策记录，不重新执行工具或逐卡复核。"""
    calls = []
    current = None
    for row in records:
        kind, payload = row["kind"], row["payload"]
        if kind == "decision_start":
            current = {"start": payload, "operations": [], "cards": {"evidence": [], "anomalies": []}, "wake": {}, "valid": False}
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
            elif kind in {"tool", "decision_rejection"}:
                current["result"] = payload
            elif kind == "decision_end":
                current["end"] = payload
                decision = payload.get("decision") or {}
                if decision.get("decision_id"):
                    current["resolved_decision"] = decision
                    current["valid"] = True
                calls.append(current)
                current = None
    return calls
