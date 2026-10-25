"""One-window lookahead with separate computation and public visibility frontiers.

Only the producer touches inference backends. Agent queries use an immutable
published score view. Checkpoints include only that published frontier, so a
restart uses the last durable checkpoint; uncommitted investigations may repeat.
"""

from concurrent.futures import Future, ThreadPoolExecutor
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
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="detector-window"
        )
        self.state = None
        self.stopped = False
        if self.writer is None:
            # 同步模式保留原恢复语义；分离发布需要异步持久化协议。
            with measured("prefetch.initial_snapshot"):
                self.state = self.runtime.snapshot()
            env.detectors = score_view(self.runtime, self.state)
            self.future = self.pool.submit(self._prepare_sync)
        else:
            captured = Future()
            frontier = (self.replay.sequence, self.replay.window_end)
            self.writer.reserve(frontier, captured)
            env.detectors = score_view(self.runtime, captured)
            self.future = Future()
            self._work = self.pool.submit(self._start, captured, self.future)

    def _capture(self, replay, captured):
        """推理与捕获由同一线程持有；编码期间不会修改后端状态。"""
        try:
            with measured("checkpoint.capture_wait_capacity"):
                self.writer.wait_capacity()
            with measured("checkpoint.capture_encode", window=replay.sequence):
                state = self.runtime.snapshot(binary=True)
            self.writer.stage(
                (replay.sequence, replay.window_end), replay.snapshot(), state
            )
            self.state = state
            captured.set_result(state)
        except BaseException as error:
            captured.set_exception(error)
            raise

    def _start(self, captured, publication):
        try:
            self._capture(self.replay, captured)
            self._prepare_async(publication)
        except BaseException as error:
            if not publication.done():
                publication.set_exception(error)
            raise

    def _compute(self):
        if self.writer is not None:
            self.writer.check()
        began = time.perf_counter()
        manifest = self.replay.advance()
        if manifest is None:
            return None
        source_ms = (time.perf_counter() - began) * 1000
        telemetry = self.runtime.advance_window(
            self.replay.window_start,
            self.replay.window_end,
            self.replay.batch,
            rollback_state=self.state,
        )
        telemetry["source_read_ms"] = source_ms
        return manifest, telemetry

    def _prepare_sync(self):
        with measured("prefetch.prepare", window=self.replay.sequence + 1):
            computed = self._compute()
            if computed is None:
                return None
            manifest, telemetry = computed
            with measured("prefetch.publish_snapshot"):
                self.state = self.runtime.snapshot()
            return (
                manifest,
                replay_view(self.replay),
                score_view(self.runtime, self.state),
                telemetry,
            )

    def _prepare_async(self, publication):
        captured = None
        try:
            with measured(
                "prefetch.prepare",
                window=self.replay.sequence + 1,
                state_capture="after_publication",
            ):
                computed = self._compute()
                if computed is None:
                    publication.set_result(None)
                    return
                manifest, telemetry = computed
                # 这里只复制查询容器；原评分记录不可变，后端编码留在发布之后。
                with measured("prefetch.publish_view", window=self.replay.sequence):
                    replay = replay_view(self.replay)
                    captured = Future()
                    self.writer.reserve((replay.sequence, replay.window_end), captured)
                    view = score_view(self.runtime, captured)
                publication.set_result((manifest, replay, view, telemetry))
            self._capture(replay, captured)
        except BaseException as error:
            if not publication.done():
                publication.set_exception(error)
            if captured is not None and not captured.done():
                captured.set_exception(error)
            raise

    def take(self):
        # No next task is submitted until the previous result is promoted.
        with measured("prefetch.wait"):
            return self.future.result()

    def advance(self):
        if self.writer is None:
            self.future = self.pool.submit(self._prepare_sync)
        else:
            # 队列顺序保证上一窗捕获完成后才开始修改下一窗后端状态。
            self.future = Future()
            self._work = self.pool.submit(self._prepare_async, self.future)

    def close(self):
        if self.writer is None:
            self.future.cancel()
        # Never restore/reset shared backend state while inference is in flight.
        self.pool.shutdown(wait=True, cancel_futures=True)
        # 即使生产任务随后抛错，也已经没有线程持有后端修改权。
        self.stopped = True
        work = getattr(self, "_work", None)
        if work is not None and not work.cancelled():
            work.result()
