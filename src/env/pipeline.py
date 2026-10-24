"""One-window lookahead with separate computation and public visibility frontiers.

Only the producer touches inference backends. Agent queries use an immutable
published score view. Checkpoints include only that published frontier, so a
restart recomputes at most one uncommitted window and never replays public data.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
import time

from env.performance import measured


def replay_view(replay):
    view = copy(replay)
    view.nodes = set(replay.nodes)
    view.edges = set(replay.edges)
    view.batch = list(replay.batch)
    return view


def score_view(runtime, snapshot):
    view = copy(runtime)
    view.rows = {k: list(v) for k, v in runtime.rows.items()}
    view.released_edges = set(runtime.released_edges)
    view.completed_inputs = {k: set(v) for k, v in runtime.completed_inputs.items()}
    view.windows = list(runtime.windows)
    view._query_index = {}
    view._published_snapshot = snapshot
    return view


class WindowPipeline:
    def __init__(self, env):
        self.replay = replay_view(env.replay)
        self.runtime = env.detectors
        self.writer = getattr(env, "checkpoint_writer", None)
        # Freeze the current backend state before allowing its owner to run ahead.
        with measured("prefetch.initial_snapshot"):
            state = self.runtime.snapshot(binary=self.writer is not None)
        self.state = state
        if self.writer is not None:
            self.writer.stage(
                (self.replay.sequence, self.replay.window_end),
                self.replay.snapshot(),
                state,
            )
        env.detectors = score_view(self.runtime, state)
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="detector-window"
        )
        self.future = self.pool.submit(self._prepare)

    def _prepare(self):
        if self.replay.window_end >= self.replay.task.end_ns:
            return None
        with measured("prefetch.prepare", window=self.replay.sequence + 1):
            began = time.perf_counter()
            manifest = self.replay.advance()
            source_ms = (time.perf_counter() - began) * 1000
            telemetry = self.runtime.advance_window(
                self.replay.window_start,
                self.replay.window_end,
                self.replay.batch,
                rollback_state=self.state,
            )
            telemetry["source_read_ms"] = source_ms
            with measured("prefetch.publish_snapshot"):
                state = self.runtime.snapshot(binary=self.writer is not None)
            self.state = state
            if self.writer is not None:
                self.writer.stage(
                    (self.replay.sequence, self.replay.window_end),
                    self.replay.snapshot(),
                    state,
                )
            return (
                manifest,
                replay_view(self.replay),
                score_view(self.runtime, state),
                telemetry,
            )

    def take(self):
        # No next task is submitted until the previous result is promoted.
        with measured("prefetch.wait"):
            return self.future.result()

    def advance(self):
        self.future = self.pool.submit(self._prepare)

    def close(self):
        self.future.cancel()
        # Never restore/reset shared backend state while inference is in flight.
        self.pool.shutdown(wait=True, cancel_futures=True)
