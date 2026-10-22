"""单 Episode 增量事件流；完整观察独立保存，已提交前缀由检查点确定。"""

from pathlib import Path
import copy
import fcntl
import json
import os
import uuid
from storage import atomic_json, canonical, digest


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
