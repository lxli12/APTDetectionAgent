"""原始事件与检查点的增量持久化、去重存储和已提交前缀恢复。"""

from collections import OrderedDict
import copy
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from threading import Lock
import uuid
from weakref import WeakKeyDictionary

from apt_detection_agent.environment.windows import task_inputs
from apt_detection_agent.utils.runtime import measured
from apt_detection_agent.utils.storage import (
    atomic_json,
    canonical,
    durable_json,
    sync_directory,
)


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
        "cards": "produced_records",
        "wake": "wake",
        "validation_error": "validation_error",
        "execution_error": "execution_error",
        "model_response_error": "model_response_error",
        "decision_end": "outcome",
        "context_compaction": "compaction",
    }

    def __init__(
        self, root, run_id, resource_refs, recover_sequence=None, model_name=None
    ):
        """绑定运行身份，恢复已提交记录并建立独立写锁。"""
        self.root = Path(root)
        self.path = self.root / "decisions"
        self.path.mkdir(parents=True, exist_ok=True)
        self.run_id, self.resources = run_id, resource_refs
        self.model_name = model_name
        self.window = None
        self.attempt_id = uuid.uuid4().hex
        self._lock = (self.root / ".writer.lock").open("a+")
        self.active_path = None
        self.active_document = None
        self.window_index = 1
        self.next_decision = 1
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            metadata = self.root / "run.json"
            identity = {
                "rollout_id": run_id,
                "resource_refs": resource_refs,
                "model_name": model_name,
            }
            if metadata.exists():
                if json.loads(metadata.read_text()) != identity:
                    raise ValueError("trace belongs to another run")
            else:
                durable_json(metadata, identity)
            if recover_sequence is not None:
                self._recover(recover_sequence)
            rows = self.read()
            self.sequence = rows[-1]["sequence_id"] if rows else 0
        except BaseException:
            self.close()
            raise

    def set_window(self, index, window=None):
        """选择实际回放窗口编号；新窗口内的调用从 dec-000001 开始。"""
        self.window_index = index
        self.window = window
        self.active_path = self.active_document = None
        folder = self.path / f"win-{index:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        existing = sorted(folder.glob("dec-*.json"))
        self.next_decision = int(existing[-1].stem[4:]) + 1 if existing else 1
        manifest = folder / "window.json"
        if not manifest.exists():
            durable_json(
                manifest, {"window_index": index, "window": window, "events": []}
            )

    def append(self, kind, payload, parent=None):
        """原子更新本轮 JSON；辅助压缩请求也各自占用一个调用编号。"""
        self.sequence += 1
        row = {
            "attempt_id": self.attempt_id,
            "sequence_id": self.sequence,
            "span_id": f"{self.run_id}/SPAN-{self.sequence:08}",
            "parent_span_id": parent,
            "kind": kind,
        }
        folder = self.path / f"win-{self.window_index:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        if kind in {"decision_start", "context_compaction"}:
            self.active_path = folder / f"dec-{self.next_decision:06d}.json"
            self.active_document = {
                "kind": (
                    "context_compaction"
                    if kind == "context_compaction"
                    else "investigation"
                ),
                "run_id": self.run_id,
                "model_name": self.model_name,
                "window_index": self.window_index,
                "window": self.window,
                "decision_index": self.next_decision,
                "status": "running",
                "events": [],
            }
            self.next_decision += 1
        if self.active_document is not None:
            field = self.PAYLOAD_FIELDS[kind]
            self.active_document[field] = copy.deepcopy(payload)
            self.active_document["events"].append({**row, "payload_field": field})
            if kind in {"decision_end", "context_compaction"}:
                self.active_document["status"] = "completed"
            durable_json(self.active_path, self.active_document)
            if kind in {"decision_end", "context_compaction"}:
                self.active_path = self.active_document = None
        else:
            path = folder / "window.json"
            body = (
                json.loads(path.read_text())
                if path.exists()
                else {"window_index": self.window_index, "window": None, "events": []}
            )
            body["events"].append({**row, "payload": copy.deepcopy(payload)})
            durable_json(path, body)
        return row["span_id"]

    def result_reference(self):
        """返回当前决策文件中工具结果的普通路径与字段名。"""
        return {"path": str(self.active_path.resolve()), "field": "tool_result"}

    def read(self):
        """还原新格式决策文件与窗口事件，不读取旧 JSONL。"""
        return read_events(self.path)

    def close(self):
        """释放运行写锁，保留未完成决策供查看或下次恢复归档。"""
        if getattr(self, "_lock", None) is not None:
            self._lock.close()
            self._lock = None

    def _recover(self, sequence):
        """按检查点的提交序号归档未完成尾部，不覆盖已完成调用。"""
        archive = self.root / "interrupted" / self.attempt_id
        for path in sorted(self.path.glob("win-*/*.json")):
            document = json.loads(path.read_text())
            events = document.get("events", [])
            kept = [event for event in events if event["sequence_id"] <= sequence]
            if len(kept) == len(events):
                continue
            target = archive / path.relative_to(self.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            if not kept and path.name != "window.json":
                path.unlink()
            else:
                document["events"] = kept
                durable_json(path, document)


class DetectorWindowStore:
    """单写者窗口存储；结果不可变，续算状态独立于 Agent 提交位置。"""

    def __init__(self, root, identity):
        """核对窗口存储身份并加载最近完成位置，缓存少量窗口。"""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.blocks = BlockStore(self.root / "objects")
        self.identity = identity
        self.cache = OrderedDict()
        self.cache_lock = Lock()
        self.window_bounds = {}
        manifest = self.root / "identity.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if "task" in saved:
                saved["task"] = task_inputs(saved["task"])
            expected = dict(identity)
            if "task" in expected:
                expected["task"] = task_inputs(expected["task"])
            if saved != expected:
                raise ValueError("detector window store identity differs")
        else:
            durable_json(manifest, identity)
        path = self.root / "latest.json"
        self.latest = json.loads(path.read_text()) if path.exists() else None

    def window(self, sequence):
        """读取已提交窗口并维护至多两个窗口的缓存。"""
        with self.cache_lock:
            if sequence not in self.cache:
                path = self.root / f"{sequence:08}.json"
                ref = json.loads(path.read_text())["ref"]
                self.cache[sequence] = self.blocks.load(ref)
                while len(self.cache) > 2:
                    self.cache.popitem(last=False)
            return self.cache[sequence]

    def commit(self, sequence, window, state):
        """先落盘全部组件，最后发布完成位置；未发布组件不会用于恢复。"""
        ref, _ = self.blocks.save(window)
        state_store = BlockStore(self.root / "state" / str(sequence))
        state_ref, _ = state_store.save(state)
        durable_json(
            self.root / f"{sequence:08}.json",
            {
                "ref": ref,
                "start": window["manifest"]["window_start"],
                "end": window["manifest"]["window_end"],
            },
        )
        self.window_bounds[sequence] = {
            "start": window["manifest"]["window_start"],
            "end": window["manifest"]["window_end"],
        }
        latest = {"sequence": sequence, "state_ref": state_ref}
        durable_json(self.root / "latest.json", latest)
        previous = self.latest
        self.latest = latest
        if previous and previous["sequence"] != sequence:
            shutil.rmtree(self.root / "state" / str(previous["sequence"]))
        with self.cache_lock:
            self.cache[sequence] = window
            while len(self.cache) > 2:
                self.cache.popitem(last=False)

    def restore(self):
        """恢复最近完成窗口的检测器继续推理状态。"""
        if not self.latest:
            return None
        store = BlockStore(self.root / "state" / str(self.latest["sequence"]))
        return store.load(self.latest["state_ref"])

    def rows(self, detector, start, end, visible):
        """只读取查询范围内已提交窗口；后台位置不改变调用者的可见性。"""
        sequence = self.latest["sequence"] if self.latest else 0
        for index in range(1, sequence + 1):
            path = self.root / f"{index:08}.json"
            # 不可变窗口的边界只读取一次，评分正文按需加载。
            if index not in self.window_bounds:
                self.window_bounds[index] = json.loads(path.read_text())
            meta = self.window_bounds[index]
            if meta["end"] > visible or meta["end"] <= start or meta["start"] >= end:
                continue
            window = self.window(index)
            if window["manifest"]["window_end"] <= visible:
                for row in window["scores"].get(detector, []):
                    if start <= row.get("score_event_time", row["event_ns"]) < end:
                        yield row

    def close(self):
        """清空窗口缓存，释放已加载评分。"""
        self.cache.clear()


class BlockStore:
    """按内容保存 JSON 和二进制块，复用未变化内容并重建恢复数据。"""

    def __init__(self, root, *, binary_chunk_bytes=4 * 1024 * 1024, list_items=1024):
        """建立块目录、分块大小与不可变二进制引用缓存。"""
        if binary_chunk_bytes <= 0 or list_items <= 0:
            raise ValueError("checkpoint block sizes must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        sync_directory(self.root.parent)
        self.binary_chunk_bytes, self.list_items = binary_chunk_bytes, list_items
        self._known = set()
        self._binary_refs = WeakKeyDictionary()
        self._lock = Lock()

    def save(self, value):
        """递归分块保存状态，返回根引用和新增、复用字节统计。"""
        stats = dict(
            logical_bytes=0,
            binary_bytes=0,
            reused_binary_bytes=0,
            written_bytes=0,
            blocks=0,
            written_blocks=0,
        )

        def block(node):
            """序列化结构块并写入内容存储。"""
            return self._put(canonical(node).encode(), stats)

        def json_only(item):
            """判断列表叶子能否直接保存为 JSON，避免拆成大量标量文件。"""
            if isinstance(item, BinaryState):
                return False
            if isinstance(item, dict):
                return all(json_only(v) for v in item.values())
            if isinstance(item, list):
                return all(json_only(v) for v in item)
            return True

        def visit(item):
            """按不可变二进制、字典、列表或标量选择分块表示。"""
            if isinstance(item, BinaryState):
                stats["binary_bytes"] += len(item.data)
                if item in self._binary_refs:
                    stats["reused_binary_bytes"] += len(item.data)
                    return self._binary_refs[item]
                raw = item.data
                chunks = [
                    self._put(raw[i : i + self.binary_chunk_bytes], stats)
                    for i in range(0, len(raw), self.binary_chunk_bytes)
                ]
                ref = block(["binary", len(raw), chunks])
                self._binary_refs[item] = ref
                return ref
            if isinstance(item, dict):
                return block(["dict", [[k, visit(v)] for k, v in sorted(item.items())]])
            if isinstance(item, list):
                chunks = []
                for i in range(0, len(item), self.list_items):
                    leaf = item[i : i + self.list_items]
                    chunks.append(
                        block(["json", leaf])
                        if json_only(leaf)
                        else block(["items", [visit(v) for v in leaf]])
                    )
                return block(["list", len(item), chunks])

            return block(["json", item])

        with measured("checkpoint.v3_encode_write"):
            ref = visit(value)
        return ref, stats

    def load(self, ref):
        # 仅缓存少量原始块，避免与完整解码状态同时保留整份输入字节。
        """在有界字节缓存下读取内容块并重建独立状态容器。"""
        verified = OrderedDict()
        cached_bytes = 0
        cache_limit = 16 * 1024 * 1024

        def raw(key):
            """读取原始块，按字节上限淘汰最近最少使用缓存。"""
            nonlocal cached_bytes
            if key in verified:
                verified.move_to_end(key)
                return verified[key]
            data = self._path(key).read_bytes()
            if len(data) <= cache_limit:
                while cached_bytes + len(data) > cache_limit:
                    _, discarded = verified.popitem(last=False)
                    cached_bytes -= len(discarded)
                verified[key] = data
                cached_bytes += len(data)
            return data

        def visit(key):
            """按块类型还原结构并检查声明长度。"""
            node = _decode_json(raw(key))
            kind = node[0]
            if kind == "json" and len(node) == 2:
                return node[1]
            if kind == "dict" and len(node) == 2:
                pairs = node[1]
                if len({p[0] for p in pairs}) != len(pairs):
                    raise ValueError("duplicate checkpoint key")
                return {k: visit(v) for k, v in pairs}
            if kind in ("items", "list"):
                values = (
                    [visit(k) for k in node[1]]
                    if kind == "items"
                    else [v for k in node[2] for v in visit(k)]
                )
                if kind == "list" and len(values) != node[1]:
                    raise ValueError("checkpoint list length differs")
                return values
            if kind == "binary" and len(node) == 3:
                data = b"".join(raw(k) for k in node[2])
                if len(data) != node[1]:
                    raise ValueError("checkpoint binary length differs")
                return BinaryState(data)
            raise ValueError("unsupported checkpoint block")

        return visit(ref)

    def _path(self, ref):
        """校验内容引用并定位块文件。"""
        if not valid_ref(ref):
            raise ValueError("invalid checkpoint block ref")
        return self.root / ref[7:]

    def _put(self, raw, stats):
        """复用或原子发布内容块，累加本次存储开销。"""
        ref = "sha256:" + hashlib.sha256(raw).hexdigest()
        path = self._path(ref)
        with self._lock:
            if ref not in self._known:
                if not path.exists():
                    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
                    try:
                        with tmp.open("xb") as f:
                            f.write(raw)
                            f.flush()
                            os.fsync(f.fileno())
                        os.replace(tmp, path)
                        sync_directory(path.parent)
                        stats["written_bytes"] += len(raw)
                        stats["written_blocks"] += 1
                    finally:
                        tmp.unlink(missing_ok=True)
                self._known.add(ref)
        stats["logical_bytes"] += len(raw)
        stats["blocks"] += 1
        return ref


def read_events(path):
    """从按窗口组织的自包含 JSON 还原实际执行顺序。"""
    path = Path(path)
    root = path.parent if path.name == "decisions" else path
    directory = path if path.name == "decisions" else path / "decisions"
    identity = json.loads((root / "run.json").read_text())
    rows = []
    for file in sorted(directory.glob("win-*/*.json")):
        document = json.loads(file.read_text())
        for stored in document["events"]:
            row = {**identity, **stored}
            if "payload_field" in row:
                row["payload"] = document[row.pop("payload_field")]
            rows.append(row)
    return sorted(rows, key=lambda row: row["sequence_id"])


def export_readable(root, output=None):
    """导出完整新格式轨迹；正常运行只保存逐窗口决策 JSON。"""
    root = Path(root)
    target = Path(output) if output else root / "trace.json"
    atomic_json(target, {"events": read_events(root)})
    return target


def valid_ref(ref):
    """判断块引用是否为标准 SHA-256 摘要。"""
    return (
        isinstance(ref, str)
        and len(ref) == 71
        and ref.startswith("sha256:")
        and all(c in "0123456789abcdef" for c in ref[7:])
    )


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
