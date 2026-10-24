"""Durable decision journal with an explicitly separate live/durable frontier.

The Agent can continue while window blocks are written. checkpoint.json advances
only after the worker confirms all blocks. Restart keeps recorded model results
and memory snapshots for fully captured states. Published pending captures roll
back to the last durable checkpoint; their model decisions may repeat.
"""

import json
from pathlib import Path
from threading import Condition, Thread

from env.checkpoint_store import durable_json, sync_directory
from env.event_store import hydrate
from env.performance import measured
from storage import canonical, digest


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
                    from env.checkpoint_store import valid_ref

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
