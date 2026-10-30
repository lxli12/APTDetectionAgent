"""Private content-addressed state blocks and bounded background persistence.

Metadata is JSON; native tensors stay binary. A ticket is a *pending* version,
not a durable checkpoint. Only a fully synced, verified window manifest makes
its dependent Agent journal entries eligible for commit.
"""

from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
import sys
from pathlib import Path
from threading import Lock
import time
import uuid
from weakref import WeakKeyDictionary

from env.performance import measured, timed
from storage import atomic_json, canonical, digest, file_hash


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
