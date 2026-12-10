"""管理调查产物复用和覆盖，读取已保存决策记录。"""

from __future__ import annotations

from collections import defaultdict
from math import ceil
from statistics import median
import json
from pathlib import Path
import shutil

from apt_detection_agent.environment.event_store import read_call_document, read_events
from apt_detection_agent.utils.storage import atomic_json, durable_json
from apt_detection_agent.utils.configuration import MethodPaths, load_yaml
from apt_detection_agent.environment.windows import task_inputs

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


def prepare_agent_run(config, output, *, execution_devices):
    """完成则复用，其余情况重置本次调查产物并从头运行。"""
    paths = MethodPaths(Path(output), "agent")
    saved = paths.results / "config.yaml"
    same = saved.is_file() and same_run_configuration(load_yaml(saved), config)
    if same and completed_agent_output(paths, execution_devices):
        return True
    reset_agent_output(config, output)
    return False


def reset_agent_output(config, output):
    """覆盖本次调查产物，保留配置和作为输入的外部检测器缓存。"""
    paths = MethodPaths(Path(output), "agent")
    directories = [paths.runtime, paths.traces, paths.predictions, paths.logs]
    filter_paths = MethodPaths(Path(output), "filter-agent")
    directories.extend((filter_paths.runtime, filter_paths.traces, filter_paths.predictions, filter_paths.logs))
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
    if filter_paths.results.is_dir():
        shutil.rmtree(filter_paths.results)


def completed_agent_output(paths, execution_devices):
    """启动时一次确认终止状态、分离调查产物和实际设备记录完整。"""
    required = [
        paths.runtime / "run.json",
        paths.runtime / EXECUTION_RECORD,
        paths.results / "resources.json",
        paths.investigation / "cases.json",
    ]
    if not all(path.is_file() for path in required) or not paths.alert_history.is_dir():
        return False
    try:
        metadata = json.loads((paths.runtime / "run.json").read_text())
        devices = json.loads((paths.runtime / EXECUTION_RECORD).read_text())
        resources = json.loads((paths.results / "resources.json").read_text())
        cases = json.loads((paths.investigation / "cases.json").read_text())
        return (
            investigation_completed(metadata)
            and devices == execution_devices
            and "runtime" in resources
            and ("tools" in resources or all((paths.results / f).is_file() for f in ("tool_use.json", "window_timings.json")))
            and isinstance(cases, dict)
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
    return {"events": read_events(path)} if path.is_dir() else read_call_document(path)


def iter_artifact_records(path, record=None):
    """逐条读取产物或选取指定序号，避免整体载入 JSONL。"""
    path = Path(path)
    if record is not None and record < 1:
        raise ValueError("record must be a positive one-based index")
    if path.is_dir():
        files = sorted(path.glob("win-*/call-*.json"))
        for index, file in enumerate(files, 1):
            if record is None or record == index:
                yield read_call_document(file)
        return
    if path.suffix == ".json":
        value = read_call_document(path) if path.name.startswith("call-") else json.loads(path.read_text())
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
    """一次读取告警历史并派生最新有效版本，不加载案件工作状态。"""
    paths = MethodPaths(Path(root), "agent")
    history = read_alert_history(paths.alert_history)
    latest = {alert["alert_id"]: alert for alert in history}
    return {"alerts": [alert for alert in latest.values() if alert["status"] == "active"], "alert_history": history}


def read_alert_history(directory):
    """按原始提交序号读取分文件版本，避免按告警分组打乱跨告警顺序。"""
    records = [json.loads(path.read_text()) for path in Path(directory).glob("*/version-*.json")]
    return sorted(records, key=lambda record: record["history_index"])


def write_alert_versions(paths, versions, history_offset):
    """只写本次新提交的完整告警版本，不重写旧版本或复制整段调查。"""
    for index, alert in enumerate(versions, history_offset + 1):
        durable_json(paths.alert_version(alert["alert_id"], alert["version"]), {**alert, "history_index": index})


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


def tool_use_report(events, registry, detectors=()):
    """按已提交决策的原始调用统计成功数、尝试数和显式可选参数。"""
    tools = {name: {"success": 0, "total": 0, "branches": {}} for name in registry.specs}

    def leaves(schema):
        """展开工具合同的可选调用形态。"""
        if "oneOf" in schema:
            for child in schema["oneOf"]:
                yield from leaves(child)
        else:
            yield schema

    def count(row, success):
        """同一调用在对应维度只累计一次。"""
        row["total"] = row.get("total", 0) + 1
        row["success"] = row.get("success", 0) + int(success)

    def select(schema, args):
        """根据显式字段与判别值选择合同分支，包括能识别分支的失败调用。"""
        candidates = []
        for leaf in leaves(schema):
            props = leaf.get("properties", {})
            if not props:
                continue
            if any(
                ("const" in prop and args[key] != prop["const"]) or ("enum" in prop and args[key] not in prop["enum"])
                for key, prop in props.items() if key in args
            ):
                continue
            forbidden = leaf.get("not", {}).get("required", [])
            if forbidden and set(forbidden) <= args.keys():
                continue
            required = set(leaf.get("required", []))
            for rule in leaf.get("allOf", []):
                condition = rule.get("if", {}).get("properties", {})
                if condition and all(args.get(k) == v.get("const") for k, v in condition.items()):
                    required.update(rule.get("then", {}).get("required", []))
            score = (len(required - args.keys()) + len(args.keys() - props.keys()), -len(required & args.keys()))
            candidates.append((score, props, required))
        if candidates:
            _, props, required = min(candidates, key=lambda entry: entry[0])
            return props, required
        return {}, set()

    def optional_paths(props, required, args, prefix=""):
        """同一调用内嵌套数组字段按参数路径去重，忽略参数的具体值。"""
        paths = set()
        for key in args.keys() & props.keys():
            path = prefix + key
            if key not in required:
                paths.add(path)
            schema, value = props[key], args[key]
            rows = value if isinstance(value, list) else [value]
            child = schema.get("items", schema)
            for row in rows:
                if isinstance(row, dict):
                    fields, needed = select(child, row)
                    paths.update(optional_paths(fields, needed, row, path + ("[]." if isinstance(value, list) else ".")))
        return paths

    by_detector = {name: {"success": 0, "total": 0} for name in detectors}
    rejected = unassigned = empty_pages = measured_pages = unidentified = 0
    seen = set()
    for event in events:
        if event["kind"] != "decision_end":
            continue
        payload = event["payload"]
        identity = payload.get("context_ref") or event.get("span_id")
        if identity is not None and identity in seen:
            continue
        seen.add(identity)
        proposal = payload.get("requested_decision")
        action = proposal.get("action") if isinstance(proposal, dict) else None
        if not isinstance(action, dict) or not isinstance(action.get("tool_name"), str) or action["tool_name"] not in tools:
            unidentified += 1
            continue
        name = action["tool_name"]
        args = action.get("arguments")
        args = args if isinstance(args, dict) else {}
        success = (payload.get("result") or {}).get("status") == "ok"
        result = payload.get("result") or {}
        if (result.get("feedback") or {}).get("tool_executed") is False:
            rejected += 1
        if success and registry.specs[name].category in {"detector", "provenance"}:
            page = result.get("page") or {}
            if "returned_members" in page:
                measured_pages += 1
                empty_pages += page["returned_members"] == 0
            elif "start" in page and "end" in page:
                measured_pages += 1
                empty_pages += page["start"] == page["end"] == 0
        if name == "query_detector":
            resolved = (payload.get("decision") or {}).get("action") or {}
            detector = args.get("detector_id") or (resolved.get("arguments") or {}).get("detector_id")
            if isinstance(detector, str) and detector in by_detector:
                count(by_detector[detector], success)
            else:
                unassigned += 1
        tool = tools[name]
        count(tool, success)
        props, required = select(registry.specs[name].input_schema, args)
        if set(args) == {"page_token"}:
            branch = "page_token"
        elif isinstance(args.get("operation"), str) and "operation" in props:
            branch = args["operation"]
        elif not props or "operation" in required:
            branch = "unresolved"
        else:
            branch = next((key for key in ("fragment_ref", "record_ids", "result_ref", "node_uuids", "event_ids", "node_uuid", "detector_id")
                           if key in args), "default")
        row = tool["branches"].setdefault(branch, {})
        count(row, success)
        for path in optional_paths(props, required, args):
            count(row.setdefault("optional_parameters", {}).setdefault(path, {}), success)
    attempted = sum(row["total"] for row in tools.values())
    successful = sum(row["success"] for row in tools.values())
    return {"tools": tools, "by_detector": by_detector, "unassigned_detector_attempts": unassigned,
            "totals": {"tool_calls_attempted": attempted, "tool_calls_successful": successful,
                       "tool_calls_failed_or_invalid": attempted - successful,
                       "rejected_before_execution": rejected, "decisions_without_registered_tool": unidentified,
                       "measured_query_pages": measured_pages,
                       "empty_returned_query_pages": empty_pages}}


def durations(samples):
    """汇总实测耗时，省略没有样本的分布。"""
    if not samples:
        return {}
    ordered = sorted(samples)
    return {"count": len(samples), "total_seconds": sum(samples), "median_seconds": median(ordered),
            "p90_seconds": ordered[ceil(0.9 * len(ordered)) - 1]}


def public_window(row):
    """投影单窗公共输入、调查时段及每种检测器的实际产出。"""
    raw = row["detector"]
    result = {k: v for k, v in row.items() if k not in {"detector", "decision_start"}}
    for key in ("source_read_ms", "all_detectors_ms", "publication_wait_ms", "preparation_wait_ms", "cache_read_ms",
                "preparation_wait_started_at_utc", "preparation_wait_completed_at_utc"):
        if key in raw:
            result[key] = raw[key]
    if "preparation" in raw:
        result["preparation"] = raw["preparation"]
    measurements = {d["detector_id"]: d for d in raw["detectors"]}
    detectors = {}
    for name in dict.fromkeys([*measurements, *raw.get("processing", {})]):
        measurement = measurements.get(name, {})
        processing = raw.get("processing", {}).get(name, {})
        detail = {k: measurement[k] for k in ("total_ms", "feature_update_ms", "state_update_ms",
                  "inference_ms", "materialization_ms") if measurement.get(k) is not None}
        coverage = dict(processing.get("input_coverage", measurement.get("input_coverage", {})))
        inputs = coverage.pop("input_events", measurement.get("edge_count"))
        if inputs is not None:
            result.setdefault("input_events", inputs)
            if inputs != result["input_events"]:
                coverage["input_events"] = inputs
        if coverage:
            detail["input_coverage"] = coverage
        for key, normal in (("execution", "completed"), ("input_state", "complete"), ("pending_events", 0)):
            if key in processing and processing[key] != normal:
                detail[key] = processing[key]
        if "new_score_rows" in processing:
            detail["new_score_rows"] = processing["new_score_rows"]
        detectors[name] = detail
    result["detectors"] = detectors
    return result


def window_report(windows):
    """从内存中的实际窗口统计生成展示内容。"""
    return {key: public_window(row) for key, row in windows.items()}


def detector_resources(windows):
    """汇总实际计算窗口的处理耗时、产出和工作进程资源峰值。"""
    result = defaultdict(dict)
    for window in windows.values():
        raw = window["detector"]
        if raw.get("warm_cached"):
            continue
        for item in raw["detectors"]:
            name = item["detector_id"]
            row = result[name]
            processing = raw.get("processing", {}).get(name, {})
            if processing.get("execution") == "completed":
                row["completed_windows"] = row.get("completed_windows", 0) + 1
            if "new_score_rows" in processing:
                count = processing["new_score_rows"]
                row["new_score_rows"] = row.get("new_score_rows", 0) + count
                row["windows_with_scores"] = row.get("windows_with_scores", 0) + int(count > 0)
            if item.get("total_ms") is not None:
                row["processing_seconds"] = row.get("processing_seconds", 0) + item["total_ms"] / 1000
            for key in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "peak_cpu_rss_bytes"):
                if item.get(key) is not None:
                    row[key] = max(row.get(key, 0), item[key])
    return dict(result)


def preparation_resources(windows):
    """分别汇总前置工作和实际阻塞等待，不与并行调查耗时相加。"""
    preparation = [row["detector"]["preparation"] for row in windows.values() if "preparation" in row["detector"]]
    fields = ("source_read_seconds", "detector_seconds", "publication_seconds", "cache_read_seconds", "total_seconds")
    return {
        "preparation": {field.removesuffix("_seconds"): durations([row[field] for row in preparation if field in row])
                        for field in fields if any(field in row for row in preparation)},
        "preparation_wait": durations([row["detector"]["preparation_wait_ms"] / 1000 for row in windows.values()
                                       if "preparation_wait_ms" in row["detector"]]),
    }
