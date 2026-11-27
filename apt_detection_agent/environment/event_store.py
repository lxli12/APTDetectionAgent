"""原始事件与检查点的增量持久化、完整性校验和已提交前缀恢复。"""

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
    digest,
    durable_json,
    file_hash,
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
    """以单写者事件序列保存调查执行事实，并恢复已提交前缀。"""

    def __init__(self, root, run_id, resource_refs, recover_sequence=None):
        """获取写锁，恢复指定前缀并验证运行身份。"""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "events.jsonl"
        self.run_id, self.resources = run_id, resource_refs
        self.attempt_id = uuid.uuid4().hex
        self._lock = (self.root / ".event-writer.lock").open("a+")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rows = (
                self._recover(recover_sequence)
                if recover_sequence is not None
                else self.read()
            )
            if rows and any(
                r["rollout_id"] != run_id or r["resource_refs"] != resource_refs
                for r in rows
            ):
                raise ValueError("event identity differs")
            self.sequence = len(rows)
            self.previous = rows[-1]["span_hash"] if rows else None
        except BaseException:
            self.close()
            raise

    def append(self, kind, payload, parent=None):
        """追加带父子关系的事件，内容落盘后才推进内存序号。"""
        sequence = self.sequence + 1
        row = {
            "rollout_id": self.run_id,
            "attempt_id": self.attempt_id,
            "sequence_id": sequence,
            "span_id": f"SPAN-{sequence:08}",
            "parent_span_id": parent,
            "kind": kind,
            "resource_refs": self.resources,
            "previous_hash": self.previous,
            "payload": copy.deepcopy(payload),
        }
        row["span_hash"] = digest(row)
        stored = {**row, "payload": store_payload(self.root, kind, payload)}
        with self.path.open("ab") as handle:
            handle.write((canonical(stored) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
        self.sequence, self.previous = sequence, row["span_hash"]
        return row["span_id"]

    def read(self):
        """读取当前持久事件；新运行返回空序列。"""
        return read_events(self.path) if self.path.exists() else []

    def write(self, name, value):
        """原子写入运行目录内的辅助 JSON。"""
        atomic_json(self.root / name, value)

    def close(self):
        """释放事件写入锁，可重复关闭。"""
        if getattr(self, "_lock", None) is not None:
            self._lock.close()
            self._lock = None

    def _recover(self, sequence):
        """校验恢复前缀，将未提交尾部独立归档后截断日志。"""
        raw = self.path.read_bytes() if self.path.exists() else b""
        lines = raw.splitlines(keepends=True)
        if len(lines) < sequence:
            raise ValueError("checkpoint ahead of durable events")
        records = validate_events(self.root, lines[:sequence])
        if len(lines) > sequence:
            directory = self.root / "interrupted"
            directory.mkdir(exist_ok=True)
            tail = directory / (self.attempt_id + ".jsonl")
            with tail.open("xb") as handle:
                handle.write(b"".join(lines[sequence:]))
                handle.flush()
                os.fsync(handle.fileno())
            with self.path.open("r+b") as handle:
                handle.truncate(sum(map(len, lines[:sequence])))
                handle.flush()
                os.fsync(handle.fileno())

        return records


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

    def fork(self, root, identity):
        """显式创建后续任务时复制必要引用；来源运行不再参与写入。"""
        target = DetectorWindowStore(root, identity)
        if target.latest is not None:
            raise ValueError("continuation output already exists")
        for sequence in range(1, self.latest["sequence"] + 1):
            window = self.window(sequence)
            ref, _ = target.blocks.save(window)
            durable_json(
                target.root / f"{sequence:08}.json",
                {
                    "ref": ref,
                    "start": window["manifest"]["window_start"],
                    "end": window["manifest"]["window_end"],
                },
            )
        sequence = self.latest["sequence"]
        state = BlockStore(target.root / "state" / str(sequence))
        ref, _ = state.save(self.restore())
        durable_json(
            target.root / "latest.json", {"sequence": sequence, "state_ref": ref}
        )
        target.latest = {"sequence": sequence, "state_ref": ref}
        return target

    def rows(self, detector, start, end, visible):
        """只读取查询范围内已提交窗口；后台位置不改变调用者的可见性。"""
        sequence = self.latest["sequence"] if self.latest else 0
        for index in range(1, sequence + 1):
            path = self.root / f"{index:08}.json"
            # 窗口边界索引很小，评分正文按需加载。
            meta = json.loads(path.read_text())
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
    """按内容保存 JSON 和二进制块，复用未变化内容并校验恢复数据。"""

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
        # 仅缓存少量已校验原始块，避免与完整解码状态同时保留整份输入字节。
        """在有界字节缓存下校验内容块并重建独立状态容器。"""
        verified = OrderedDict()
        cached_bytes = 0
        cache_limit = 16 * 1024 * 1024

        def raw(key):
            """读取并校验原始块，按字节上限淘汰最近最少使用缓存。"""
            nonlocal cached_bytes
            if key in verified:
                verified.move_to_end(key)
                return verified[key]
            data = self._path(key).read_bytes()
            if "sha256:" + hashlib.sha256(data).hexdigest() != key:
                raise ValueError("checkpoint block corrupt")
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
        """校验或原子发布内容块，累加本次存储开销。"""
        ref = "sha256:" + hashlib.sha256(raw).hexdigest()
        path = self._path(ref)
        with self._lock:
            if ref not in self._known:
                if path.exists():
                    if file_hash(path) != ref:
                        raise ValueError("checkpoint block corrupt")
                else:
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


def seed_events(root, events):
    """校验后的新合同前缀导入独立分支，保留原身份和原始观察。"""
    root = Path(root)
    if (root / "events.jsonl").exists():
        raise ValueError("seed requires a fresh episode")
    with (root / "events.jsonl").open("xb") as handle:
        for row in events:
            stored = {
                **row,
                "payload": store_payload(root, row["kind"], row["payload"]),
            }
            handle.write((canonical(stored) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
    read_events(root / "events.jsonl")


def read_events(path):
    """读取并校验事件序列及其原始内容引用。"""
    path = Path(path)
    with path.open() as handle:
        return validate_events(path.parent, handle)


def validate_events(root, lines):
    """顺序校验事件身份链，普通读取与恢复前缀共用此逻辑。"""
    records, previous = [], None
    for line in lines:
        row = hydrate(root, json.loads(line))
        body = {k: v for k, v in row.items() if k != "span_hash"}
        if (
            row["sequence_id"] != len(records) + 1
            or row["previous_hash"] != previous
            or digest(body) != row["span_hash"]
        ):
            raise ValueError("event order or integrity mismatch")
        records.append(row)
        previous = row["span_hash"]
    return records


def export_readable(root, output=None):
    """将已校验事件按决策分组，导出供人工阅读的轨迹。"""
    root = Path(root)
    steps = []
    for event in read_events(root / "events.jsonl"):
        if (
            event["kind"] in ("decision_start", "initial_state", "local_recovery")
            or not steps
        ):
            steps.append({"step": len(steps) + 1, "events": []})
        steps[-1]["events"].append(event)
    target = Path(output) if output else root / "trace.json"
    atomic_json(target, {"steps": steps})
    return target


def store_payload(root, kind, payload):
    """将大段上下文、模型输出和工具反馈保存为可复用内容引用。"""

    def artifact(folder, value):
        """按内容摘要写入一次 JSON，返回读取和完整性校验所需引用。"""
        identity = digest(value)
        relative = f"{folder}/{identity[7:]}.json"
        path = Path(root) / relative
        if not path.exists():
            atomic_json(path, value)
        return {
            "$artifact": {
                "path": relative,
                "hash": identity,
                "bytes": path.stat().st_size,
            }
        }

    payload = copy.deepcopy(payload)
    if kind in ("tool", "llm", "cards", "model_response_error"):
        return artifact(
            {
                "tool": "observations",
                "llm": "responses",
                "cards": "records",
                "model_response_error": "responses",
            }[kind],
            payload,
        )
    if kind == "decision_start":
        payload["context"] = artifact("contexts", payload["context"])
    if kind == "decision_end" and payload.get("result") is not None:
        payload["result"] = artifact("observations", payload["result"])
    return payload


def hydrate(root, value):
    """还原嵌套内容引用，并校验每份原始产物。"""
    if isinstance(value, list):
        return [hydrate(root, item) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"$artifact"}:
        ref = value["$artifact"]
        path = (Path(root) / ref["path"]).resolve()
        if not path.is_relative_to(Path(root).resolve()):
            raise ValueError("artifact reference escapes episode")
        raw = path.read_bytes()
        if len(raw) != ref["bytes"]:
            raise ValueError("artifact size mismatch")
        payload = json.loads(raw)
        if digest(payload) != ref["hash"]:
            raise ValueError("artifact integrity mismatch")
        return payload
    return {key: hydrate(root, item) for key, item in value.items()}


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
