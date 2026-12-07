"""按窗口保存可读轨迹、检测线索及独立续算状态，并恢复已提交前缀。"""

from collections import OrderedDict
import copy
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from threading import Lock
import uuid

from apt_detection_agent.environment.windows import task_inputs
from apt_detection_agent.utils.configuration import ResumeStateMismatch
from apt_detection_agent.utils.storage import atomic_json, digest, durable_json, sync_directory, utc_time

TRACE_SCHEMA_VERSION = "3.0"


@dataclass(frozen=True, eq=False)
class BinaryState:
    """独立持有不可变二进制状态，不向策略暴露或在存储层执行解码。"""

    data: bytes

    def __deepcopy__(self, memo):
        """不可变字节直接复用，避免复制大型模型状态。"""
        return self


class EventRecorder:
    """按窗口和调用顺序保存自包含 JSON，调查与压缩共用编号。"""

    PAYLOAD_FIELDS = {
        "decision_start": "input",
        "llm": "model_response",
        "memory_transaction": "memory_transaction",
        "tool": "tool_result",
        "decision_rejection": "decision_rejection",
        "cards": "produced_records",
        "wake": "wake",
        "validation_error": "validation_error",
        "alert_review": "alert_review",
        "case_disposition": "case_disposition",
        "execution_error": "execution_error",
        "model_response_error": "model_response_error",
        "decision_end": "outcome",
        "decision_interrupted": "interruption",
        "context_compaction": "compaction",
    }

    def __init__(self, root, run_id, resource_refs, model_name=None, model_context=None, episode_id=None):
        """绑定运行身份并建立独立写锁。"""
        self.root = Path(root)
        self.path = self.root / "calls"
        self.path.mkdir(parents=True, exist_ok=True)
        self.run_id, self.resources = run_id, resource_refs
        self.model_name = model_name
        self.window = None
        self.attempt_id = uuid.uuid4().hex
        self._lock = (self.root / ".writer.lock").open("a+")
        self.active_path = None
        self.active_document = None
        self.window_index = None
        self.window_document = None
        self.shared_refs = set()
        self._message_refs = {}
        self.next_call = 1
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            metadata = self.root / "run.json"
            identity = {
                "schema_version": TRACE_SCHEMA_VERSION,
                "run_id": run_id,
                "episode_id": episode_id,
                "resource_refs": resource_refs,
                "model_name": model_name,
                "model_context": model_context,
            }
            if metadata.exists():
                if json.loads(metadata.read_text()) != identity:
                    raise ResumeStateMismatch("trace belongs to another run")
            else:
                durable_json(metadata, identity)
            rows = self.read()
            self.sequence = rows[-1]["sequence_id"] if rows else 0
        except BaseException:
            self.close()
            raise

    def set_window(self, index, window=None):
        """切窗时一次保存窗口事件；同窗复用编号，调用文件各自只写一次。"""
        if self.window_index == index:
            return
        self._flush_window()
        self.window_index = index
        self.window = {
            key: (utc_time(value) if key in {"window_start", "window_end", "visible_until_exclusive"} else value)
            for key, value in (window or {}).items()
        }
        self.active_path = self.active_document = None
        folder = self.path / f"win-{index:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        existing = sorted(folder.glob("call-*.json"))
        self.next_call = int(existing[-1].stem[5:]) + 1 if existing else 1
        self.window_document = {"schema_version": TRACE_SCHEMA_VERSION, "window_index": index, "window": self.window, "events": []}

    def append(self, kind, payload, parent=None):
        """内存追加事件，仅在决策、摘要或显式中断结束时一次保存调用。"""
        self.sequence += 1
        row = {
            "attempt_id": self.attempt_id,
            "sequence_id": self.sequence,
            "span_id": f"calls/win-{self.window_index:06d}/event-{self.sequence:08}",
            "parent_span_id": parent,
            "kind": kind,
        }
        folder = self.path / f"win-{self.window_index:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        if kind in {"decision_start", "context_compaction"}:
            self.active_path = folder / f"call-{self.next_call:06d}.json"
            self.active_document = {
                "schema_version": TRACE_SCHEMA_VERSION,
                "kind": ("context_compaction" if kind == "context_compaction" else "investigation"),
                "run_id": self.run_id,
                "model_name": self.model_name,
                "window_index": self.window_index,
                "window": self.window,
                "call_index": self.next_call,
                "step_index": payload.get("step_index"),
                "status": "running",
                "events": [],
            }
            self.next_call += 1
        if self.active_document is not None:
            row["span_id"] = str(self.active_path.resolve()) + f"#events/{len(self.active_document['events'])}"
            field = self.PAYLOAD_FIELDS[kind]
            if kind in {"decision_start", "context_compaction", "alert_review", "case_disposition"}:
                source = payload["context"]
                saved = {key: copy.deepcopy(value) for key, value in payload.items() if key != "context"}
                saved["context"] = {
                    key: copy.deepcopy(source[key])
                    for key in ("serialized_token_count", "token_budget", "max_output_tokens", "purpose")
                    if key in source
                }
                context = saved["context"]
                if source.get("purpose"):
                    for key in ("decision_schema", "thinking"):
                        if key in source:
                            context[key] = copy.deepcopy(source[key])
                context["message_refs"] = [self._share_message(message) for message in source["messages"]]
                if "tools" in source:
                    context["tools_ref"] = self._share(source["tools"])
            else:
                saved = copy.deepcopy(payload)
            if kind == "decision_end":
                for key in ("requested_decision", "result", "usage"):
                    saved.pop(key, None)
            elif kind == "memory_transaction":
                saved.pop("resolved_decision", None)
            self.active_document[field] = saved
            self.active_document["events"].append({**row, "payload_field": field})
            if kind in {"decision_end", "context_compaction"}:
                self.active_document["status"] = (
                    "failed"
                    if "execution_error" in self.active_document
                    else (
                        "rejected"
                        if "validation_error" in self.active_document or kind == "context_compaction" and not payload["accepted"]
                        else "completed"
                    )
                )
            if kind == "decision_interrupted":
                self.active_document["status"] = "interrupted"
            if kind in {"decision_end", "context_compaction", "decision_interrupted"}:
                durable_json(self.active_path, self.active_document)
                self.active_path = self.active_document = None
        else:
            path = folder / "window.json"
            body = self.window_document
            row["span_id"] = str(path.resolve()) + f"#events/{len(body['events'])}"
            body["events"].append({**row, "payload": copy.deepcopy(payload)})
        return row["span_id"]

    def _share(self, value):
        """按内容保存本实验实际发给模型的静态消息或工具定义。"""
        key = digest(json.dumps(value, ensure_ascii=False, separators=(",", ":"))).removeprefix("sha256:")
        if key not in self.shared_refs:
            durable_json(self.root / "shared" / (key + ".json"), value)
            self.shared_refs.add(key)
        return key

    def _share_message(self, message):
        """已冻结消息仅首次序列化和取摘要，后续请求复用其身份引用。"""
        identity = id(message)
        if identity not in self._message_refs:
            self._message_refs[identity] = (message, self._share(message))
        return self._message_refs[identity][1]

    def result_reference(self, rejected=False):
        """返回当前决策文件中的真实工具结果或决策拒绝位置。"""
        return {"path": str(self.active_path.resolve()), "field": "decision_rejection" if rejected else "tool_result"}

    def read(self):
        """收尾时保存当前窗口事件，再读取完整已结束调用。"""
        self._flush_window()
        return read_events(self.path)

    def close(self):
        """保存窗口事件并释放写锁，不补写未结束的调用。"""
        self._flush_window()
        if getattr(self, "_lock", None) is not None:
            self._lock.close()
            self._lock = None

    def _flush_window(self):
        """仅在切窗或收尾时一次保存累计窗口事件。"""
        if self.window_document is not None:
            durable_json(self.path / f"win-{self.window_index:06d}" / "window.json", self.window_document)
            self.window_document = None


class DetectorWindowStore:
    """单写者窗口存储；结果不可变，续算状态独立于 Agent 提交位置。"""

    def __init__(self, root, identity, *, history_start=None):
        """核对窗口存储身份并加载最近完成位置，缓存少量窗口。"""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.history_start = history_start
        self.cache = OrderedDict()
        self.cache_lock = Lock()
        index = self.root / "index.json"
        self.window_bounds = json.loads(index.read_text()) if index.exists() else {}
        manifest = self.root / "identity.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if "task" in saved:
                saved["task"] = task_inputs(saved["task"])
            expected = dict(identity)
            if "task" in expected:
                expected["task"] = task_inputs(expected["task"])
            if "resource_paths" in expected and "resource_paths" not in saved:
                saved = {"task": saved["task"]}
                expected = {"task": expected["task"]}
            if saved != expected:
                raise ResumeStateMismatch("detector window store identity differs")
        else:
            durable_json(manifest, identity)
        path = self.root / "latest.json"
        self.latest = json.loads(path.read_text()) if path.exists() else None
        self.score_index = self.root / "scores.sqlite"
        with sqlite3.connect(self.score_index) as db:
            db.executescript(
                "CREATE TABLE IF NOT EXISTS scores (id INTEGER PRIMARY KEY, window INTEGER, detector TEXT, event INTEGER, available INTEGER, position INTEGER); CREATE INDEX IF NOT EXISTS score_time ON scores(detector,event,available); CREATE TABLE IF NOT EXISTS members (node TEXT, score INTEGER, PRIMARY KEY(node,score));"
            )
            indexed = {r[0] for r in db.execute("SELECT DISTINCT window FROM scores")}
        for sequence in range(identity.get("task", {}).get("start_window", 1), (self.latest or {}).get("sequence", 0) + 1):
            if sequence not in indexed:
                self._index_scores(sequence, self.window(sequence))

    def window(self, sequence):
        """读取已提交窗口并维护至多两个窗口的缓存。"""
        with self.cache_lock:
            if sequence not in self.cache:
                path = self.root / f"win-{sequence:06d}.json"
                self.cache[sequence] = _decode_json(path.read_bytes())
                while len(self.cache) > 2:
                    self.cache.popitem(last=False)
            return self.cache[sequence]

    def commit(self, sequence, window, state):
        """先落盘全部组件，最后发布完成位置；未发布组件不会用于恢复。"""
        name = f"win-{sequence:06d}"
        state_store = StateStore(self.root / "state" / name)
        state_store.save(state)
        durable_json(self.root / f"{name}.json", window)
        self._index_scores(sequence, window)
        self.window_bounds[name] = {
            "path": f"{name}.json",
            "start": window["manifest"]["window_start"],
            "end": window["manifest"]["window_end"],
        }
        durable_json(self.root / "index.json", self.window_bounds)
        latest = {"sequence": sequence, "window": f"{name}.json", "state": f"state/{name}/state.json"}
        durable_json(self.root / "latest.json", latest)
        previous = self.latest
        self.latest = latest
        if previous and previous["sequence"] != sequence:
            shutil.rmtree((self.root / previous["state"]).parent)
        with self.cache_lock:
            self.cache[sequence] = window
            while len(self.cache) > 2:
                self.cache.popitem(last=False)

    def restore(self):
        """恢复最近完成窗口的检测器继续推理状态。"""
        if not self.latest:
            return None
        path = self.root / self.latest["state"]
        return StateStore(path.parent).load(path.name)

    def _index_scores(self, sequence, window):
        """发布时一次索引评分与实体归属，查询不再扫描全部历史窗口。"""
        with sqlite3.connect(self.score_index) as db:
            db.execute("DELETE FROM members WHERE score IN (SELECT id FROM scores WHERE window=?)", (sequence,))
            db.execute("DELETE FROM scores WHERE window=?", (sequence,))
            for detector, rows in window["scores"].items():
                for position, row in enumerate(rows):
                    cursor = db.execute(
                        "INSERT INTO scores(window,detector,event,available,position) VALUES (?,?,?,?,?)",
                        (sequence, detector, row.get("score_event_time", row["event_ns"]), window["manifest"]["window_end"], position),
                    )
                    db.executemany("INSERT INTO members VALUES (?,?)", ((node, cursor.lastrowid) for node in set(row["node_uuids"])))

    def rows(self, detector, start, end, visible, node_uuids=None):
        """按已发布时间与可选实体索引读取评分。"""
        sql = "SELECT window,position FROM scores WHERE detector=? AND event>=? AND event<? AND available<=? AND window<=?"
        params = [detector, start, end, visible, (self.latest or {}).get("sequence", 0)]
        if node_uuids:
            sql += " AND id IN (SELECT score FROM members WHERE node IN (" + ",".join("?" for _ in node_uuids) + "))"
            params.extend(node_uuids)
        with sqlite3.connect(self.score_index) as db:
            locations = db.execute(sql + " ORDER BY window,position", params).fetchall()
        for sequence, position in locations:
            row = self.window(sequence)["scores"][detector][position]
            # 复用源窗口时，跨越调查起点的整张证据卡不能交给模型。
            if self.history_start is None or row.get("event_time_min", row["event_ns"]) >= self.history_start:
                yield row

    def close(self):
        """清空窗口缓存，释放已加载评分。"""
        self.cache.clear()


class StateStore:
    """用完整 JSON 和按字段命名的二进制文件保存最近 detector 续算状态。"""

    def __init__(self, root):
        """绑定一个窗口的状态目录，不建立哈希碎块存储。"""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, value):
        """保存可直接浏览的结构，二进制模型状态通过普通相对路径引用。"""

        def encode(item, parts):
            """按字段层级组织二进制文件，普通结构直接保留在 JSON 中。"""
            if isinstance(item, BinaryState):
                relative = Path("binary", *parts).with_suffix(".bin")
                path = self.root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as handle:
                    handle.write(item.data)
                    handle.flush()
                    os.fsync(handle.fileno())
                for directory in path.parents:
                    sync_directory(directory)
                    if directory == self.root:
                        break
                return {"binary_file": relative.as_posix()}
            if isinstance(item, dict):
                return {key: encode(child, [*parts, str(key)]) for key, child in item.items()}
            if isinstance(item, list):
                return [encode(child, [*parts, f"item-{number:06d}"]) for number, child in enumerate(item, 1)]
            return item

        durable_json(self.root / "state.json", encode(value, ["state"]))
        return "state.json"

    def load(self, path="state.json"):
        """读取状态结构，并按相对路径恢复不可变二进制状态。"""

        def decode(item):
            """保留普通字典和列表，仅恢复明确标记的二进制引用。"""
            if isinstance(item, dict):
                if set(item) == {"binary_file"}:
                    return BinaryState((self.root / item["binary_file"]).read_bytes())
                return {key: decode(child) for key, child in item.items()}
            if isinstance(item, list):
                return [decode(child) for child in item]
            return item

        return decode(_decode_json((self.root / path).read_bytes()))


def read_call_document(file, shared=None):
    """还原静态消息和工具定义，兼容原先自包含的调用记录。"""
    file = Path(file)
    doc = json.loads(file.read_text())
    if not isinstance(doc, dict):
        return doc
    shared = {} if shared is None else shared
    for field in ("input", "compaction", "alert_review", "case_disposition"):
        context = doc.get(field, {}).get("context", {})
        if "message_refs" in context:
            messages = []
            for key in context.pop("message_refs"):
                if key not in shared:
                    shared[key] = json.loads((file.parents[2] / "shared" / (key + ".json")).read_text())
                messages.append(shared[key])
            context["messages"] = messages
        for locator in ("system_ref", "tools_ref"):
            if locator in context:
                key = context.pop(locator)
                if key not in shared:
                    shared[key] = json.loads((file.parents[2] / "shared" / (key + ".json")).read_text())
                if locator == "system_ref":
                    context["messages"].insert(0, shared[key])
                else:
                    context["tools"] = shared[key]
    return doc


def read_events(path):
    """从按窗口组织的自包含 JSON 还原实际执行顺序。"""
    path = Path(path)
    root = path.parent if path.name == "calls" else path
    directory = path if path.name == "calls" else path / "calls"
    identity = json.loads((root / "run.json").read_text())
    identity.pop("model_context", None)
    rows = []
    shared = {}
    for file in sorted(directory.glob("win-*/*.json")):
        document = read_call_document(file, shared)
        model_response = document.get("model_response", {})
        for stored in document["events"]:
            row = {
                **stored,
                "run_id": identity["run_id"],
                "episode_id": identity["episode_id"],
                "artifact_path": str(file.resolve()),
                "window_index": document["window_index"],
                "call_index": document.get("call_index"),
                "step_index": document.get("step_index"),
            }
            if "payload_field" in row:
                row["payload"] = document[row.pop("payload_field")]
                if row["kind"] == "decision_end":
                    row["payload"] = {
                        **row["payload"],
                        "requested_decision": model_response.get("response"),
                        "result": document.get("decision_rejection") or document.get("tool_result"),
                        "usage": model_response.get("usage", {}),
                    }
                elif row["kind"] == "memory_transaction":
                    row["payload"] = {**row["payload"], "resolved_decision": document.get("outcome", {}).get("decision")}
            rows.append(row)
    return sorted(rows, key=lambda row: row["sequence_id"])


def export_readable(root, output=None):
    """导出完整新格式轨迹；正常运行只保存逐窗口决策 JSON。"""
    root = Path(root)
    target = Path(output) if output else root / "trace.json"
    atomic_json(
        target, {"schema_version": TRACE_SCHEMA_VERSION, "run": json.loads((root / "run.json").read_text()), "events": read_events(root)}
    )
    return target


def _decode_json(raw):
    """解码块内容并共享短字符串，独立保留可变容器。"""

    def string(value):
        """复用长度受限的字符串，减少重复图标识的常驻内存。"""
        return sys.intern(value) if len(value) <= 256 else value

    def value(item):
        """递归处理字符串和列表，字典由对象钩子处理。"""
        if isinstance(item, str):
            return string(item)
        if isinstance(item, list):
            for index, child in enumerate(item):
                item[index] = value(child)

        return item

    def object_hook(item):
        """处理当前字典中的值，不共享可变字典。"""
        for key, child in item.items():
            item[key] = value(child)
        return item

    return value(json.loads(raw, object_hook=object_hook))
