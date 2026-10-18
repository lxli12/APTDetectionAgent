"""轨迹存储：新运行按决策记录；历史格式只读适配；检查点关联与完整性核验。"""

from __future__ import annotations

from pathlib import Path
import copy
import json
import os

from storage import atomic_json, canonical, digest


# ── 产物读取与历史格式适配 ──
# 区分完整读完数据流和预算、协议、错误导致的停止。
def investigation_completed(metadata):
    return (
        metadata.get("done") is True
        and metadata.get("termination_reason") == "stream_exhausted"
        and metadata.get("status") != "failed"
    )


# 定位新产物，旧名称仅用于读取既有实验。
def run_metadata_path(root):
    root = Path(root)
    return root / ("run.json" if (root / "run.json").exists() else "manifest.json")


# 统一读取新轨迹及历史 JSONL，恢复时保留尚未提交的尾部。
def read_trace_document(path, recover=False):
    path = Path(path)
    text = path.read_text()
    if path.suffix == ".jsonl":
        return {
            "interrupted_attempts": [],
            "events": [json.loads(x) for x in text.splitlines() if x.strip()],
        }
    try:
        document = json.loads(text)
        if not isinstance(document, dict):
            raise ValueError("invalid trace document")
        if document.get("schema_version") == 2:
            return {**document, "events": _expand_steps(document)}
        if not isinstance(document.get("events"), list):
            raise ValueError("invalid trace document")
        return document
    except json.JSONDecodeError:
        if not recover:
            raise
        # 仅续跑允许读取完整事件前缀；损坏尾部作为同文件的中断记录保留。
        array_name = "steps" if '\n  "steps": [' in text else "events"
        marker = '\n  "' + array_name + '": ['
        start = text.index(marker) + len(marker)
        header = json.loads(text[:start] + "]}")
        events, position = [], start
        decoder = json.JSONDecoder()
        while True:
            position += len(text[position:]) - len(text[position:].lstrip())
            if position < len(text) and text[position] == ",":
                position += 1
                position += len(text[position:]) - len(text[position:].lstrip())
            try:
                event, end = decoder.raw_decode(text, position)
            except json.JSONDecodeError:
                break
            events.append(event)
            position = end
        header[array_name] = events
        header.setdefault("interrupted_attempts", []).append(
            {"incomplete_tail": text[position:]}
        )
        if array_name == "steps":
            header["events"] = _expand_steps(header)
        return header


# 展示可读 JSON 或旧 JSONL；单条选择以事件序号计数。
def iter_artifact_records(path, record=None):
    path = Path(path)
    if record is not None and record < 1:
        raise ValueError("record must be a positive one-based index")
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        if record is None:
            yield value
            return
        rows = (
            value.get("steps", value.get("events"))
            if isinstance(value, dict)
            else value
        )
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


# 将旧分散产物读成统一调查摘要，供评价及历史实验使用。
def read_investigation(root):
    root = Path(root)
    if (root / "investigation.json").exists():
        return json.loads((root / "investigation.json").read_text())
    result = {"alerts": json.loads((root / "final_alerts.json").read_text())}
    for key, name in (
        ("alert_history", "alert_history"),
        ("provisional_snapshots", "provisional_snapshots"),
        ("knowledge", "knowledge_cards"),
    ):
        path = root / (name + ".jsonl")
        if path.exists():
            result[key] = list(iter_artifact_records(path))
    return result


# 导出并校验可用于真实续跑的公开调查检查点。


# ── 检查点导出与恢复校验 ──
# 提取检查点允许公开的运行与资源身份。
def public_identity(environment, memory):
    env = copy.deepcopy(environment)
    mem = copy.deepcopy(memory)
    task = env.get("task", {})
    for key in ("run_id", "seed", "budgets"):
        task.pop(key, None)
    mem.pop("run_id", None)
    env.pop("worker_state_ref", None)
    return digest(env), digest(mem)


# 绑定状态、轨迹前缀与身份后发布检查点。
def export_checkpoint(run_root, state_hash, output):

    root = Path(run_root)
    if (
        not state_hash.startswith("sha256:")
        or len(state_hash) != 71
        or any(c not in "0123456789abcdef" for c in state_hash[7:])
    ):
        raise ValueError("invalid checkpoint hash")
    latest = root / "state/checkpoint.json"
    if not latest.exists():
        latest = root / "checkpoint.json"
    state = json.loads(latest.read_text()) if latest.exists() else None
    if state is None or digest(state) != state_hash:
        archive = root / "state/checkpoints" / (state_hash[7:] + ".json")
        if not archive.exists():
            archive = root / "checkpoints" / (state_hash[7:] + ".json")
        state = json.loads(archive.read_text())
    if digest(state) != state_hash:
        raise ValueError("checkpoint content changed")
    manifest = json.loads(run_metadata_path(root).read_text())
    recorder = TraceRecorder(
        root,
        manifest["task"]["run_id"],
        {
            **manifest["task"]["resource_hashes"],
            "policy": manifest["policy_hash"],
            "ablations": digest(manifest["ablations"]),
        },
    )
    prefix = recorder.read()[: state["trace_sequence"]]
    validate_trace(prefix)
    env_hash, memory_hash = public_identity(state["environment"], state["memory"])
    bundle = {
        "schema_version": 1,
        "state": state,
        "state_hash": state_hash,
        "source_spans": prefix,
        "source_span_hash": prefix[-1]["span_hash"],
        "environment_hash": env_hash,
        "memory_hash": memory_hash,
        "production_data": manifest["production_data"],
    }
    atomic_json(output, bundle)
    return digest(bundle)


# 核验检查点完整性及公开状态后返回续跑数据。
def load_checkpoint(path, expected_hash=None):

    bundle = json.loads(Path(path).read_text())
    if expected_hash and digest(bundle) != expected_hash:
        raise ValueError("source checkpoint differs from task")
    state = bundle["state"]
    if digest(state) != bundle["state_hash"]:
        raise ValueError("source checkpoint state corrupt")
    calls = validate_trace(bundle["source_spans"])
    if (
        len(bundle["source_spans"]) != state["trace_sequence"]
        or bundle["source_spans"][-1]["span_hash"] != bundle["source_span_hash"]
    ):
        raise ValueError("source trace does not end at checkpoint")
    env_hash, memory_hash = public_identity(state["environment"], state["memory"])
    if (env_hash, memory_hash) != (bundle["environment_hash"], bundle["memory_hash"]):
        raise ValueError("source public state hash differs")
    if state["memory"]["run_id"] != state["environment"]["task"]["run_id"]:
        raise ValueError("source state cross-run contamination")
    if calls[-1]["end"]["memory_hash"] != digest(state["memory"]):
        raise ValueError("checkpoint memory differs from executed trace")
    return bundle


# 记录可验证的调查轨迹、决策顺序与追加式运行产物。


# ── 历史事件轨迹兼容 ──
# 维护运行轨迹文件和跨度记录。
class _LegacyTraceRecorder:
    def __init__(self, root, run_id, resource_refs, recover_sequence=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.resources = resource_refs
        self.sequence = 0
        self.previous = None
        self.path = self.root / "trace.json"
        legacy = self.root / "spans.jsonl"
        if not self.path.exists() and legacy.exists():
            self.path = legacy
        if self.path.exists() and recover_sequence is not None:
            document = read_trace_document(self.path, recover=True)
            events = document["events"]
            if len(events) < recover_sequence:
                raise ValueError("checkpoint ahead of durable trace")
            self._verify(events[:recover_sequence])
            if len(events) > recover_sequence:
                document["interrupted_attempts"].append(
                    {
                        "after_sequence": recover_sequence,
                        "events": events[recover_sequence:],
                    }
                )
            document["events"] = events[:recover_sequence]
            # 历史续跑迁移为单份新轨迹；成功发布后移除旧轨迹文件。
            old = self.path
            self.path = self.root / "trace.json"
            atomic_json(self.path, document)
            if old != self.path:
                old.unlink()
        if self.path.exists():
            for record in self.read():
                self.sequence = record["sequence_id"]
                self.previous = record["span_hash"]

    # 核验事件前缀的顺序和内容指纹。
    @staticmethod
    def _verify(records):
        previous = None
        for index, record in enumerate(records):
            body = {k: v for k, v in record.items() if k != "span_hash"}
            if (
                record["sequence_id"] != index + 1
                or record["previous_hash"] != previous
                or digest(body) != record["span_hash"]
            ):
                raise ValueError("trace order or integrity mismatch")
            previous = record["span_hash"]
        return records

    # 单份轨迹保存所有事件；中断尝试仍保留在同一文件。
    def read(self):
        if not self.path.exists():
            return []
        return self._verify(read_trace_document(self.path)["events"])

    # 追加带公共资源引用的轨迹跨度。
    def append(self, kind, payload, parent=None):
        self.sequence += 1
        record = {
            "rollout_id": self.run_id,
            "attempt_id": self.run_id + "-attempt-1",
            "sequence_id": self.sequence,
            "span_id": f"SPAN-{self.sequence:08}",
            "parent_span_id": parent,
            "kind": kind,
            "resource_refs": self.resources,
            "previous_hash": self.previous,
            "payload": payload,
        }
        record["span_hash"] = digest(record)
        if not self.path.exists():
            atomic_json(self.path, {"interrupted_attempts": [], "events": []})
        # 原位追加数组尾部，避免每次重写已有的大型上下文。
        with self.path.open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            handle.seek(max(0, end - 64))
            tail = handle.read()
            closing = tail.rfind(b"]")
            if closing < 0:
                raise ValueError("trace missing array terminator")
            position = max(0, end - 64) + closing
            handle.seek(position)
            # 去掉闭括号前的排版空白，保留上一条事件的末尾。
            while position > 0:
                handle.seek(position - 1)
                if handle.read(1) not in b" \t\r\n":
                    break
                position -= 1
            handle.seek(position)
            formatted = json.dumps(
                json.loads(canonical(record)), ensure_ascii=False, indent=2
            )
            body = "\n".join("    " + line for line in formatted.splitlines())
            handle.write(
                (
                    ("," if self.sequence > 1 else "") + "\n" + body + "\n  ]\n}\n"
                ).encode()
            )
            handle.truncate()
            handle.flush()
            os.fsync(handle.fileno())
        self.previous = record["span_hash"]
        return record["span_id"]

    # 写入指定运行产物文件。
    def write(self, name, value):
        atomic_json(self.root / name, value)


# ── 决策记录格式：输入、模型输出、执行结果各保存一份 ──
_STEP_FIELDS = {
    "decision_start": "input",
    "llm": "model_output",
    "memory_transaction": "memory_update",
    "validation_error": "validation_error",
    "execution_error": "execution_error",
    "tool": "tool_result",
    "wake": "awakened_cases",
    "cards": "evidence_refs",
    "decision_end": "completion",
}


def _trace_decision(value):
    """规范化用于历史读取的决策，保留旧版本结案的原始含义。"""
    from env.schemas import DecisionEnvelope

    value = copy.deepcopy(value)
    if value.get("schema_version", "2") == "2":
        for op in value.get("memory_ops", []):
            if op["op"] == "close_case":
                args = op["arguments"]
                args.setdefault(
                    "outcome",
                    (
                        "inconclusive"
                        if args.get("insufficient_evidence_boundary")
                        else "benign"
                    ),
                )
    return DecisionEnvelope.model_validate(value)


def _decision_operations(value):
    """恢复默认字段；旧轨迹未声明 outcome 时保持其原始操作形状。"""
    operations = [op.model_dump() for op in _trace_decision(value).memory_ops]
    if value.get("schema_version", "2") == "2":
        for original, normalized in zip(value.get("memory_ops", []), operations):
            if (
                original["op"] == "close_case"
                and "outcome" not in original["arguments"]
            ):
                normalized["arguments"].pop("outcome", None)
    return operations


# ── 决策步骤的单份存储与投影 ──
def _pack_input(payload):
    """只保存实际模型消息；上下文结构可从同一消息无损恢复。"""
    payload = copy.deepcopy(payload)
    context = payload.get("context", {})
    # 仅当消息与 body 完全一致时才去重，兼容旧的离线输入。
    messages = context.get("messages", [])
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            value = json.loads(content)
        except (ValueError, TypeError):
            continue
        if canonical(value) == content and isinstance(value, dict):
            if value.get("context") == context.get("body") and "context" in value:
                context.pop("body", None)
            # 将 JSON 消息呈现为可展开对象，读取时恢复原始字节内容。
            message["content"] = value
            message["content_encoding"] = "canonical_json"
    return payload


def _unpack_input(payload):
    payload = copy.deepcopy(payload)
    context = payload.get("context", {})
    for message in context.get("messages", []):
        if message.pop("content_encoding", None) == "canonical_json":
            value = message["content"]
            if "context" in value:
                context.setdefault("body", copy.deepcopy(value["context"]))
            message["content"] = canonical(value)
    return payload


def _pack_event(step, kind, payload):
    """删除同一步内的重复副本，保留模型原始输出与执行层补齐的字段。"""
    value = copy.deepcopy(payload)
    if kind == "decision_start":
        return _pack_input(value)
    if kind == "llm":
        value.pop("context_ref", None)
    elif kind == "memory_transaction":
        # 已提交操作与模型请求相同，读取时按合同补默认字段。
        value.pop("operations")
    elif kind == "cards":
        return {
            name: [c[key] for c in cards]
            for name, key in (
                ("evidence", "evidence_id"),
                ("anomalies", "anomaly_id"),
                ("knowledge", "knowledge_id"),
            )
            for cards in [value.get(name, [])]
        }
    elif kind == "decision_end":
        value.pop("context_ref", None)
        value.pop("result", None)
        value.pop("usage", None)
        decision = value.pop("decision", None)
        if "memory_update" in step and isinstance(decision, dict):
            # 工具参数、记忆操作和摘要来自原始输出；这里只留执行层元数据。
            value["resolved"] = {
                "decision_id": decision["decision_id"],
                "focus_case_id": decision["focus_case_id"],
                "action": {
                    key: decision["next_action"][key]
                    for key in (
                        "workflow_phase",
                        "target_level",
                        "temporal_scope",
                        "knowledge_level",
                    )
                },
            }
    return value


def _step_payloads(step):
    """旧评价/学习接口的只读适配；磁盘中仍只有一份按决策组织的轨迹。"""
    if "kind" in step:
        yield step["kind"], step["data"]
        return
    for kind, field in _STEP_FIELDS.items():
        if field not in step:
            continue
        value = copy.deepcopy(step[field])
        if kind == "decision_start":
            value = _unpack_input(value)
        elif kind == "memory_transaction":
            value["operations"] = _decision_operations(step["model_output"]["response"])
        elif kind == "cards":
            payload = step["tool_result"].get("payload", {})
            value = {
                name: payload.get(key, [])
                for name, key in (
                    ("evidence", "evidence"),
                    ("anomalies", "anomalies"),
                    ("knowledge", "knowledge_cards"),
                )
            }
            for name, key in (
                ("evidence", "evidence_id"),
                ("anomalies", "anomaly_id"),
                ("knowledge", "knowledge_id"),
            ):
                if [c[key] for c in value[name]] != step[field][name]:
                    raise ValueError(
                        "trace evidence references differ from observation"
                    )
        elif kind == "decision_end":
            raw = step.get("model_output", {}).get("response")
            resolved = value.pop("resolved", None)
            if resolved:
                decision = _trace_decision(raw).model_dump()
                decision.update(
                    {k: resolved[k] for k in ("decision_id", "focus_case_id")}
                )
                decision["next_action"].update(resolved["action"])
            else:
                decision = raw
            value.update(
                decision=decision,
                result=step.get("tool_result"),
                usage=step.get("model_output", {}).get("usage", {}),
            )
        yield kind, value


def _expand_step(step, run, sequence, previous):
    checksum = step.get("checksum")
    if checksum != digest({k: v for k, v in step.items() if k != "checksum"}):
        raise ValueError("trace step integrity mismatch")
    records, parent = [], None
    for kind, payload in _step_payloads(step):
        sequence += 1
        span_id = f"SPAN-{sequence:08}"
        if kind == "decision_start":
            parent = span_id
        if kind in ("llm", "decision_end"):
            payload["context_ref"] = parent
        row = {
            "rollout_id": run["run_id"],
            "attempt_id": run["run_id"] + "-attempt-1",
            "sequence_id": sequence,
            "span_id": span_id,
            "parent_span_id": (
                None if kind in ("decision_start", "initial_state") else parent
            ),
            "kind": kind,
            "resource_refs": run["resources"],
            "previous_hash": previous,
            "payload": payload,
        }
        row["span_hash"] = digest(row)
        previous = row["span_hash"]
        records.append(row)
    return records


def _expand_steps(document):
    records, previous = [], None
    for step in document["steps"]:
        rows = _expand_step(step, document["run"], len(records), previous)
        records.extend(rows)
        if rows:
            previous = rows[-1]["span_hash"]
    return records


# ── 新轨迹：按决策写入与恢复 ──
# ── 写入接口：每个决策更新文件尾部，已完成步骤保持不变 ──
class TraceRecorder:
    """新运行使用按步骤组织的单文件；历史运行沿用原格式读取和续接。"""

    def __new__(cls, root, run_id, resource_refs, recover_sequence=None):
        path = Path(root) / "trace.json"
        # 只读取格式头，避免为识别历史格式扫描完整轨迹。
        header = ""
        if path.exists():
            with path.open() as stream:
                header = stream.read(128)
        if (path.exists() and '"schema_version": 2' not in header) or (
            not path.exists() and (Path(root) / "spans.jsonl").exists()
        ):
            return _LegacyTraceRecorder(root, run_id, resource_refs, recover_sequence)
        return super().__new__(cls)

    def __init__(self, root, run_id, resource_refs, recover_sequence=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "trace.json"
        self.run = {"run_id": run_id, "resources": resource_refs}
        self.sequence, self.previous = 0, None
        self._current, self._offset = None, None
        if not self.path.exists():
            atomic_json(
                self.path,
                {
                    "schema_version": 2,
                    "run": self.run,
                    "interrupted_attempts": [],
                    "steps": [],
                },
            )
        document = read_trace_document(self.path, recover=recover_sequence is not None)
        if document["run"] != self.run:
            raise ValueError("trace run identity differs")
        records = document.pop("events")
        if recover_sequence is not None:
            if len(records) < recover_sequence:
                raise ValueError("checkpoint ahead of durable trace")
            count, keep = 0, []
            for step in document["steps"]:
                size = len(list(_step_payloads(step)))
                if count + size > recover_sequence:
                    break
                keep.append(step)
                count += size
            if count != recover_sequence:
                raise ValueError("checkpoint must end at a saved step boundary")
            discarded = document["steps"][len(keep) :]
            if discarded:
                document["interrupted_attempts"].append(
                    {"after_sequence": count, "steps": discarded}
                )
            document["steps"] = keep
            atomic_json(self.path, document)
            records = records[:count]
        if records:
            self.sequence, self.previous = (
                records[-1]["sequence_id"],
                records[-1]["span_hash"],
            )
        self._base_sequence, self._base_previous = self.sequence, self.previous
        self._next_step = len(document["steps"]) + 1

    def read(self):
        return read_trace_document(self.path)["events"]

    def _persist(self, new):
        self._current["checksum"] = digest(
            {k: v for k, v in self._current.items() if k != "checksum"}
        )
        with self.path.open("r+b") as handle:
            if new:
                handle.seek(0, os.SEEK_END)
                end = handle.tell()
                handle.seek(max(0, end - 64))
                tail = handle.read()
                closing = tail.rfind(b"]")
                if closing < 0:
                    raise ValueError("trace missing steps terminator")
                self._offset = max(0, end - 64) + closing
                handle.seek(self._offset)
                # 新步骤只追加一次逗号；之后仅替换当前步骤的尾部。
                prefix = ",\n" if self._next_step > 1 else "\n"
                handle.write(prefix.encode())
                self._offset = handle.tell()
            else:
                handle.seek(self._offset)
            body = json.dumps(
                self._current, ensure_ascii=False, indent=2, allow_nan=False
            )
            handle.write(
                (
                    "\n".join("    " + line for line in body.splitlines())
                    + "\n  ]\n}\n"
                ).encode()
            )
            handle.truncate()
            handle.flush()
            os.fsync(handle.fileno())

    def append(self, kind, payload, parent=None):
        standalone = kind not in _STEP_FIELDS
        new = kind == "decision_start" or standalone
        if new:
            if (
                self._current is not None
                and "completion" not in self._current
                and "kind" not in self._current
            ):
                raise ValueError("previous trace step is unfinished")
            self._base_sequence, self._base_previous = self.sequence, self.previous
            self._current = {"step": self._next_step}
            if standalone:
                self._current.update(kind=kind, data=copy.deepcopy(payload))
        elif self._current is None or "input" not in self._current:
            raise ValueError("trace event needs an active decision")
        if not standalone:
            field = _STEP_FIELDS[kind]
            if field in self._current:
                raise ValueError("duplicate trace step field")
            if not new and parent != f"SPAN-{self._base_sequence + 1:08}":
                raise ValueError("trace event belongs to another decision")
            self._current[field] = _pack_event(self._current, kind, payload)
        self._persist(new)
        rows = _expand_step(
            self._current, self.run, self._base_sequence, self._base_previous
        )
        self.sequence, self.previous = rows[-1]["sequence_id"], rows[-1]["span_hash"]
        if new:
            self._next_step += 1
        return rows[-1]["span_id"]

    def write(self, name, value):
        atomic_json(self.root / name, value)


# ── 轨迹一致性校验 ──
# 校验轨迹身份、跨度顺序及实际执行的决策链。
def validate_trace(records):
    previous = None
    known_e = {}
    known_a = {}
    known_k = {}
    resources = records[0]["resource_refs"] if records else {}
    pending = None
    calls = []
    current = None
    last_time = None
    # 逐跨度检查哈希链、调用顺序与卡片生产来源。
    for index, original in enumerate(records):
        row = dict(original)
        checksum = row.pop("span_hash")
        if (
            row["sequence_id"] != index + 1
            or row["previous_hash"] != previous
            or digest(row) != checksum
        ):
            raise ValueError("invalid trace chain")
        previous = checksum
        if row["resource_refs"] != resources:
            raise ValueError("trace changes frozen resources")
        kind = row["kind"]
        p = row["payload"]
        if kind == "initial_state":
            if pending is not None or calls or index != 0:
                raise ValueError("initial state must precede all decisions")
            known_e = dict(p["memory"]["evidence"])
            known_a = dict(p["memory"]["anomalies"])
            known_k = dict(p["memory"].get("knowledge", {}))
            if any(
                c["visible_until_exclusive"] > p["visible_until_exclusive"]
                or (
                    c["event_time_max"] is not None
                    and c["event_time_max"] >= c["visible_until_exclusive"]
                )
                for c in list(known_e.values()) + list(known_a.values())
            ):
                raise ValueError("future warm-start facts")
            continue
        if kind == "decision_start":
            if pending is not None:
                raise ValueError("nested decision")
            pending = row["span_id"]
            current = {
                "start": p,
                "operations": [],
                "cards": {"evidence": [], "anomalies": [], "knowledge": []},
                "wake": {},
                "valid": False,
            }
            continue
        if pending is None or row["parent_span_id"] != pending:
            raise ValueError("span outside decision boundary")
        if kind == "llm":
            if "llm" in current:
                raise ValueError("multiple policy invocations per decision")
            current["llm"] = p
        elif kind == "memory_transaction":
            if "transaction" in current:
                raise ValueError("multiple transactions")
            if _decision_operations(current["llm"]["response"]) != p["operations"]:
                raise ValueError("transaction differs from policy output")
            context = current["start"].get("context", current["llm"].get("context"))
            context_ids = set(context["included_record_ids"])
            for op in p["operations"]:
                if (
                    not (
                        set(op["evidence_refs"])
                        | set(op["anomaly_refs"])
                        | set(op.get("knowledge_refs", []))
                    )
                    <= context_ids
                ):
                    raise ValueError("memory reference outside serialized context")
                if (
                    not set(op["evidence_refs"]) <= known_e.keys()
                    or not set(op["anomaly_refs"]) <= known_a.keys()
                    or not set(op.get("knowledge_refs", [])) <= known_k.keys()
                ):
                    raise ValueError("unobserved memory reference")
            current["transaction"] = p
            current["operations"] = p["operations"]
            current["valid"] = True
        elif kind == "validation_error":
            current["validation_error"] = p
        elif kind == "execution_error":
            current["execution_error"] = p
        elif kind == "tool":
            if "result" in current:
                raise ValueError("multiple tools in one decision")
            if last_time is not None and p["visible_until_exclusive"] < last_time:
                raise ValueError("time moved backward")
            last_time = p["visible_until_exclusive"]
            current["result"] = p
            if p["status"] == "ok" and not current["valid"]:
                raise ValueError("tool executed without validated transaction")
            if (
                current["valid"]
                and p["tool_name"]
                != current["llm"]["response"]["next_action"]["tool_name"]
            ):
                raise ValueError("executed tool differs from policy")
        elif kind == "cards":
            result = current.get("result", {})
            if result.get("status") != "ok" and (
                p["evidence"] or p["anomalies"] or p.get("knowledge")
            ):
                raise ValueError("failed tool produced facts")
            for name, key, store, payload_key in [
                ("evidence", "evidence_id", known_e, "evidence"),
                ("anomalies", "anomaly_id", known_a, "anomalies"),
                ("knowledge", "knowledge_id", known_k, "knowledge_cards"),
            ]:
                if [c[key] for c in p.get(name, [])] != result.get(
                    {
                        "evidence": "evidence_card_ids",
                        "anomalies": "anomaly_card_ids",
                        "knowledge": "knowledge_card_ids",
                    }[name],
                    [],
                ):
                    raise ValueError("card IDs disagree with tool")
                payload_cards = {
                    c[key]: c for c in result.get("payload", {}).get(payload_key, [])
                }
                for card in p.get(name, []):
                    if name != "knowledge" and (
                        (
                            card["event_time_max"] is not None
                            and card["event_time_max"]
                            >= card["visible_until_exclusive"]
                        )
                        or card["visible_until_exclusive"]
                        > result["visible_until_exclusive"]
                    ):
                        raise ValueError("future evidence")
                    if (
                        card[key] not in payload_cards
                        or payload_cards[card[key]] != card
                    ):
                        raise ValueError("fabricated card span")
                    if card[key] in store:
                        if store[card[key]] != card:
                            raise ValueError("immutable card changed")
                    elif card["produced_by_call_id"] != result["call_id"]:
                        raise ValueError("new card has wrong producer")
                    if name == "knowledge":
                        from env.schemas import KnowledgeCard

                        KnowledgeCard.model_validate(card)
                        if not resources.get("knowledge_manifest_hash"):
                            raise ValueError("knowledge trace lacks frozen manifest")
                        if card[key] not in store and result["tool_name"] not in (
                            "search_attack_knowledge",
                            "get_attack_object",
                            "expand_attack_relations",
                        ):
                            raise ValueError(
                                "knowledge cannot originate from an environment evidence tool"
                            )
                    store.setdefault(card[key], card)
            current["cards"] = p
        elif kind == "wake":
            current["wake"] = p
        elif kind == "decision_end":
            current["end"] = p
            if p.get("result") != current.get("result"):
                raise ValueError("end observation differs from executed tool")
            if (
                current.get("llm")
                and p["decision"] != current["llm"]["response"]
                and current["valid"]
            ):
                supplied = _trace_decision(current["llm"]["response"]).model_dump()
                executed = _trace_decision(p["decision"]).model_dump()
                for key in ("decision_id", "focus_case_id"):
                    if not supplied[key]:
                        supplied[key] = executed[key]
                for key in (
                    "workflow_phase",
                    "target_level",
                    "temporal_scope",
                    "knowledge_level",
                ):
                    if supplied["next_action"][key] is None:
                        supplied["next_action"][key] = executed["next_action"][key]
                if supplied != executed:
                    raise ValueError("decision output changed")
            calls.append(current)
            pending = None
    if pending is not None or not calls:
        raise ValueError("incomplete or empty trace")
    return calls
