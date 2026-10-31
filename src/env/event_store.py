"""原始事件与检查点的增量持久化、完整性校验和已提交前缀恢复。"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Lock, Thread
from weakref import WeakKeyDictionary
import copy
import fcntl
import hashlib
import json
import os
import sys
import time
import uuid

from runtime_metrics import measured, timed
from storage import atomic_json, canonical, digest, file_hash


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


def store_payload(root, kind, payload):
    def artifact(folder, value):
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
                "schema_version": 1,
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
    path = Path(path)
    records, previous = [], None
    with path.open() as handle:
        for line in handle:
            row = hydrate(path.parent, json.loads(line))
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


class EventRecorder:
    def __init__(self, root, run_id, resource_refs, recover_sequence=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "events.jsonl"
        self.run_id, self.resources = run_id, resource_refs
        self.attempt_id = uuid.uuid4().hex
        self._lock = (self.root / ".event-writer.lock").open("a+")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not self.path.exists() and any(
                (self.root / name).exists() for name in ("trace.json", "spans.jsonl")
            ):
                raise ValueError(
                    "legacy traces are read-only; start a new-contract episode"
                )
            if recover_sequence is not None:
                self._recover(recover_sequence)
            rows = self.read()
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

    def _recover(self, sequence):
        raw = self.path.read_bytes() if self.path.exists() else b""
        lines = raw.splitlines(keepends=True)
        if len(lines) < sequence:
            raise ValueError("checkpoint ahead of durable events")
        previous = None
        for i, line in enumerate(lines[:sequence]):
            row = hydrate(self.root, json.loads(line))
            if (
                row["sequence_id"] != i + 1
                or row["previous_hash"] != previous
                or digest({k: v for k, v in row.items() if k != "span_hash"})
                != row["span_hash"]
            ):
                raise ValueError("checkpoint event prefix corrupt")
            previous = row["span_hash"]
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

    def read(self):
        return read_events(self.path) if self.path.exists() else []

    def append(self, kind, payload, parent=None):
        sequence = self.sequence + 1
        row = {
            "schema_version": 3,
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

    def write(self, name, value):
        atomic_json(self.root / name, value)

    def close(self):
        if getattr(self, "_lock", None) is not None:
            self._lock.close()
            self._lock = None


def export_readable(root, output=None):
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
    atomic_json(target, {"schema_version": 3, "steps": steps})
    return target


def valid_ref(ref):
    return (
        isinstance(ref, str)
        and len(ref) == 71
        and ref.startswith("sha256:")
        and all(c in "0123456789abcdef" for c in ref[7:])
    )


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_json(path, value):
    atomic_json(path, value, indent=None)
    sync_directory(Path(path).parent)


@dataclass(frozen=True, eq=False)
class BinaryState:
    """Owned immutable bytes, never sent to the policy or decoded as code here."""

    data: bytes

    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True)
class _StoredBlock:
    ref: str


def _decode_json(raw):
    # Graph IDs recur across independently decoded leaves. Intern only short
    # immutable strings, leaving every mutable container independently owned.
    # The interpreter's intern table releases dynamically interned strings when
    # their owners are gone; a separate cache would retain unused IDs or thrash.
    def string(value):
        return sys.intern(value) if len(value) <= 256 else value

    def value(item):
        if isinstance(item, str):
            return string(item)
        if isinstance(item, list):
            for index, child in enumerate(item):
                item[index] = value(child)
        # Nested dictionaries have already passed through object_hook.
        return item

    def object_hook(item):
        for key, child in item.items():
            item[key] = value(child)
        return item

    return value(json.loads(raw, object_hook=object_hook))


class BlockStore:
    def __init__(self, root, *, binary_chunk_bytes=4 * 1024 * 1024, list_items=1024):
        if binary_chunk_bytes <= 0 or list_items <= 0:
            raise ValueError("checkpoint block sizes must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        sync_directory(self.root.parent)
        self.binary_chunk_bytes, self.list_items = binary_chunk_bytes, list_items
        self._known = set()
        self._binary_refs = WeakKeyDictionary()
        self._lock = Lock()

    def _path(self, ref):
        if not valid_ref(ref):
            raise ValueError("invalid checkpoint block ref")
        return self.root / ref[7:]

    def _put(self, raw, stats):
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

    def save(self, value):
        stats = dict(
            logical_bytes=0,
            binary_bytes=0,
            reused_binary_bytes=0,
            written_bytes=0,
            blocks=0,
            written_blocks=0,
        )

        def block(node):
            return self._put(canonical(node).encode(), stats)

        def json_only(item):
            if isinstance(item, BinaryState):
                return False
            if isinstance(item, dict):
                return all(json_only(v) for v in item.values())
            if isinstance(item, list):
                return all(json_only(v) for v in item)
            return True

        def visit(item):
            if isinstance(item, _StoredBlock):
                return item.ref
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
                # Fixed-size leaves preserve the references of the unchanged prefix.
                chunks = []
                for i in range(0, len(item), self.list_items):
                    leaf = item[i : i + self.list_items]
                    chunks.append(
                        block(["json", leaf])
                        if json_only(leaf)
                        else block(["items", [visit(v) for v in leaf]])
                    )
                return block(["list", len(item), chunks])
            # Inline scalars in one small JSON leaf; never one file per tensor value.
            return block(["json", item])

        with measured("checkpoint.v3_encode_write"):
            ref = visit(value)
        return ref, stats

    def load(self, ref):
        # 仅缓存少量已校验原始块，避免与完整解码状态同时保留整份输入字节。
        verified = OrderedDict()
        cached_bytes = 0
        cache_limit = 16 * 1024 * 1024

        def raw(key):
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


def visibility_signature(replay, detector):
    # Wall-clock telemetry and opaque tensor serialization are not semantic IDs.
    value = {
        "replay": replay,
        "detector": {
            k: v for k, v in detector.items() if k not in ("backends", "windows")
        },
    }
    encoder = json.JSONEncoder(
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    # 保持原规范JSON及哈希；分批编码，避免全量字符串与UTF-8字节同时驻留。
    checksum, chunks, size = hashlib.sha256(), [], 0
    for chunk in encoder.iterencode(value):
        chunks.append(chunk)
        size += len(chunk)
        if size >= 1024 * 1024:
            checksum.update("".join(chunks).encode())
            chunks, size = [], 0
    if chunks:
        checksum.update("".join(chunks).encode())
    return "sha256:" + checksum.hexdigest()


class WindowWriter:
    """One submitted disk write; backpressure precedes the next heavy capture.

    A newer query view may be published while that write is pending. Its backend
    remains owned by the producer until capture completes. Only immutable states
    enter the writer; no CUDA fork or second inference owner is introduced.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.windows = self.root / "windows"
        self.windows.mkdir(parents=True, exist_ok=True)
        self.store = BlockStore(self.root / "blocks")
        sync_directory(self.root)
        sync_directory(self.root.parent)
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="checkpoint-io"
        )
        self._future = None
        self._tickets = {}
        self._captures = {}
        self._verified_load = None
        self._tokens = {}
        self._lock = Lock()

    def check(self):
        for capture in list(self._captures.values()):
            if capture.done():
                capture.result()
        future = self._future
        if future is not None and future.done():
            future.result()

    def ticket(self, frontier):
        self.check()
        return self._tickets.get(frontier)

    def reserve(self, frontier, capture):
        """登记实时窗口；不编码后端，也不把临时票据当作持久状态。"""
        with self._lock:
            self.check()
            if frontier in self._tickets:
                if self._tickets[frontier].get("pending"):
                    raise ValueError("window capture already reserved")
                self._captures[frontier] = capture
                return self._tickets[frontier]
            ticket = {"token": uuid.uuid4().hex, "pending": True}
            self._tickets[frontier] = ticket
            self._captures[frontier] = capture
            self._tokens[ticket["token"]] = frontier
            return ticket

    def adopt_loaded(self, frontier):
        """Reuse only a fully hash-verified load after its producer was stopped."""
        with self._lock:
            loaded = self._verified_load
            if loaded is None or loaded[0] != frontier:
                return False
            ticket = loaded[1]
            if not self.ready(ticket):
                raise ValueError("restored checkpoint window disappeared")
            self._tickets[frontier] = dict(ticket)
            self._captures.pop(frontier, None)
            self._verified_load = None
            return True

    def wait_capacity(self):
        # 编码前等待上一份落盘，限制大对象保留量；查询已公开视图不受此等待阻塞。
        if self._future is not None:
            self._future.result()

    def resolve(self, ticket):
        """只为当前进程完成的捕获返回完整签名票据。"""
        self.check()
        if ticket.get("pending") is not True:
            return ticket if self.ready(ticket) else None
        if set(ticket) != {"token", "pending"}:
            raise ValueError("invalid pending window ticket")
        frontier = self._tokens.get(ticket["token"])
        actual = self._tickets.get(frontier)
        if actual is None or actual.get("pending"):
            return None
        return actual if self.ready(actual) else None

    def stage(self, frontier, replay, detector):
        with self._lock:
            prior = self._tickets.get(frontier)
            if prior is not None and not prior.get("pending"):
                self._captures.pop(frontier, None)
                return prior
            self.wait_capacity()
            token = prior["token"] if prior else uuid.uuid4().hex
            with measured("checkpoint.visibility_signature", window=frontier[0]):
                signature = visibility_signature(replay, detector)
            ticket = {"token": token, "signature": signature}
            self._future = self.pool.submit(self._write, token, replay, detector)
            self._tickets[frontier] = ticket
            self._captures.pop(frontier, None)
            return ticket

    @timed("checkpoint.v3_window_total")
    def _write(self, token, replay, detector):
        began = time.perf_counter()
        components, profile = {}, {}
        for name, value in (("replay", replay), ("detector_runtime", detector)):
            if name == "detector_runtime":
                backends = {}
                for key, backend in value["backends"].items():
                    fields = {}
                    for field, payload in backend.items():
                        before = time.perf_counter()
                        ref, stats = self.store.save(payload)
                        profile[f"backend/{key}/{field}"] = {
                            **stats,
                            "seconds": time.perf_counter() - before,
                        }
                        fields[field] = _StoredBlock(ref)
                    before = time.perf_counter()
                    ref, stats = self.store.save(fields)
                    profile["backend/" + key] = {
                        **stats,
                        "seconds": time.perf_counter() - before,
                    }
                    backends[key] = _StoredBlock(ref)
                value = {**value, "backends": backends}
            before = time.perf_counter()
            components[name], profile[name] = self.store.save(value)
            profile[name]["seconds"] = time.perf_counter() - before
        manifest = {"format": "window_blocks_v3", "components": components}
        ref = digest(manifest)
        durable_json(
            self.windows / (token + ".json"), {"ref": ref, "manifest": manifest}
        )
        durable_json(
            self.windows / (token + ".profile.json"),
            {"seconds": time.perf_counter() - began, "fields": profile},
        )

    def ready(self, ticket):
        if not isinstance(ticket, dict):
            raise ValueError("invalid window ticket")
        if ticket.get("pending") is True:
            return False
        if set(ticket) != {"token", "signature"} or not valid_ref(ticket["signature"]):
            raise ValueError("invalid window ticket signature")
        token = ticket["token"]
        if (
            not isinstance(token, str)
            or len(token) != 32
            or any(c not in "0123456789abcdef" for c in token)
        ):
            raise ValueError("invalid window ticket")
        future = self._future
        if future is not None and future.done():
            future.result()  # Surface disk errors, never silently report pending.
        path = self.windows / (token + ".json")
        if not path.is_file():
            return False
        value = json.loads(path.read_text())
        if digest(value["manifest"]) != value["ref"]:
            raise ValueError("checkpoint window manifest corrupt")
        return True

    def repair(self, ticket, replay, detector):
        if visibility_signature(replay, detector) != ticket["signature"]:
            raise ValueError("replayed detector visibility differs; journal retained")
        repaired = self.stage(("repair", ticket["token"]), replay, detector)
        self._future.result()
        value = json.loads((self.windows / (repaired["token"] + ".json")).read_text())
        durable_json(self.windows / (ticket["token"] + ".json"), value)
        self._tickets[(replay["sequence"], replay["window_end"])] = ticket

    def load(self, ticket):
        with self._lock:
            self._verified_load = None
        if not self.ready(ticket):
            raise FileNotFoundError("pending checkpoint window is not durable")
        value = json.loads((self.windows / (ticket["token"] + ".json")).read_text())
        if not valid_ref(value["ref"]) or digest(value["manifest"]) != value["ref"]:
            raise ValueError("checkpoint window manifest corrupt")
        manifest = value["manifest"]
        if manifest["format"] != "window_blocks_v3" or set(manifest["components"]) != {
            "replay",
            "detector_runtime",
        }:
            raise ValueError("invalid window manifest")
        parts = {k: self.store.load(v) for k, v in manifest["components"].items()}
        if (
            visibility_signature(parts["replay"], parts["detector_runtime"])
            != ticket["signature"]
        ):
            raise ValueError("checkpoint visibility signature differs")
        if {"sequence", "window_end"} <= parts["replay"].keys():
            with self._lock:
                self._verified_load = (
                    (parts["replay"]["sequence"], parts["replay"]["window_end"]),
                    dict(ticket),
                )
        return parts

    def close(self):
        self.pool.shutdown(wait=True)
        self.check()


def resume_state(root):
    """Validate the newest fsynced journal against the trace before tail recovery."""
    root = Path(root)
    durable = (
        json.loads((root / "state/checkpoint.json").read_text())
        if (root / "state/checkpoint.json").exists()
        else None
    )
    entries = sorted((root / "state/checkpoint-journal").glob("*.json"))
    latest = durable
    tip = None
    for path in entries:
        if len(path.stem) != 20 or not path.stem.isdigit():
            raise ValueError("invalid checkpoint journal name")
        row = json.loads(path.read_text())
        state = row["state"]
        if digest(state) != row["state_hash"] or state["trace_sequence"] != int(
            path.stem
        ):
            raise ValueError("checkpoint journal corrupt")
        if latest is None or state["trace_sequence"] > latest["trace_sequence"]:
            latest, tip = state, row["trace_hash"]
    if tip is not None:
        previous, count = None, 0
        with (root / "events.jsonl").open() as f:
            for line in f:
                event = hydrate(root, json.loads(line))
                count += 1
                if (
                    event["sequence_id"] != count
                    or event["previous_hash"] != previous
                    or digest({k: v for k, v in event.items() if k != "span_hash"})
                    != event["span_hash"]
                ):
                    raise ValueError("journal trace integrity differs")
                previous = event["span_hash"]
                if count == latest["trace_sequence"]:
                    break
        if count != latest["trace_sequence"] or previous != tip:
            raise ValueError("journal ahead of durable trace")
    return latest, durable


def archive_pending(root, attempt_id, durable_sequence):
    """移动未提交日志供排查；保留事件尾部的归档由 EventRecorder 负责。"""
    root = Path(root)
    source = root / "state/checkpoint-journal"
    if not source.exists():
        return
    destination = root / "interrupted" / (attempt_id + "-checkpoint-journal")
    destination.parent.mkdir(exist_ok=True)
    entries = [int(p.stem) for p in source.glob("*.json") if p.stem.isdigit()]
    source.rename(destination)
    durable_json(
        destination / "rollback.json",
        {
            "reason": "window_not_durable",
            "durable_trace_sequence": durable_sequence,
            "uncommitted_latest_trace_sequence": max(entries, default=durable_sequence),
        },
    )
    sync_directory(source.parent)
    sync_directory(destination.parent)
    live = root / "state/live-progress.json"
    live.unlink(missing_ok=True)
    sync_directory(live.parent)


class CheckpointJournal:
    def __init__(self, root, ready, *, retain=False):
        self.root, self.ready, self.retain = Path(root), ready, retain
        self.directory = self.root / "state/checkpoint-journal"
        self.directory.mkdir(parents=True, exist_ok=True)
        sync_directory(self.directory.parent)
        sync_directory(self.root)
        self._condition = Condition()
        self._pending = []
        self._error = None
        self._closing = False
        self.thread = Thread(target=self._work, name="checkpoint-commit", daemon=True)
        self.thread.start()

    def check(self):
        if self._error is not None:
            raise RuntimeError(
                "background checkpoint commit failed; journal retained"
            ) from self._error

    def submit(self, state, trace_hash):
        self.check()
        # No mutable memory-controller references escape to the background thread.
        state = json.loads(canonical(state))
        sequence = state["trace_sequence"]
        path = self.directory / f"{sequence:020d}.json"
        # The event file is fsynced by EventRecorder; persist artifact directory
        # entries too before the journal declares those recorded results recoverable.
        for name in ("observations", "responses", "records", "contexts"):
            folder = self.root / name
            if folder.is_dir():
                sync_directory(folder)
        sync_directory(self.root)
        durable_json(
            path,
            {"state": state, "state_hash": digest(state), "trace_hash": trace_hash},
        )
        durable_json(
            self.root / "state/live-progress.json",
            {
                "trace_sequence": sequence,
                "visible_until_exclusive": state["visible_until_exclusive"],
                "kind": "live_frontier_not_durable",
            },
        )
        with self._condition:
            self.check()
            self._pending.append((path, state))
            self._condition.notify_all()

    def _work(self):
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._pending or self._closing)
                    if not self._pending:
                        return
                    path, state = self._pending[0]
                resolved = self.ready(state["environment"]["worker_state_ref"])
                if not resolved:
                    with self._condition:
                        self._condition.wait(timeout=0.25)
                    continue
                if isinstance(resolved, dict):

                    if set(resolved) != {"worker_state_ref"} or not valid_ref(
                        resolved["worker_state_ref"]
                    ):
                        raise ValueError("invalid durable checkpoint resolution")
                    state = {
                        **state,
                        "environment": {**state["environment"], **resolved},
                    }
                state["environment"].pop("checkpoint_recovery", None)
                with measured(
                    "checkpoint.v3_commit", trace_sequence=state["trace_sequence"]
                ):
                    durable_json(self.root / "state/checkpoint.json", state)
                if self.retain:
                    durable_json(
                        self.root / "state/checkpoints" / (digest(state)[7:] + ".json"),
                        state,
                    )
                # Commit before removal. Crash between them leaves a safe duplicate.
                for committed in self.directory.glob("*.json"):
                    if (
                        committed.stem.isdigit()
                        and int(committed.stem) <= state["trace_sequence"]
                    ):
                        committed.unlink(missing_ok=True)
                sync_directory(path.parent)
                with self._condition:
                    self._pending.pop(0)
                    self._condition.notify_all()
        except BaseException as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()

    def flush(self):
        with self._condition:
            self._condition.wait_for(
                lambda: not self._pending or self._error is not None
            )
            self.check()

    def close(self):
        try:
            self.flush()
        finally:
            with self._condition:
                self._closing = True
                self._condition.notify_all()
            self.thread.join()
