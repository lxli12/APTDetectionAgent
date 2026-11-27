"""四个 detector 共用的冻结窗口推理接口。"""

from dataclasses import dataclass
from typing import Protocol, Sequence
import platform
import resource
import time
from apt_detection_agent.preprocessing.events import Edge
from apt_detection_agent.utils.runtime import measured




@dataclass(frozen=True)
class WindowResult:
    rows: list[dict]
    metrics: dict


class Detector(Protocol):
    def reset(self) -> None: ...
    def advance_window(
        self, start: int, end: int, edges: Sequence[Edge]
    ) -> WindowResult: ...
    def snapshot(self) -> dict: ...
    def restore(self, state: dict) -> None: ...


class BatchedDetector:
    """保留方法内部批次，在同一环境窗口内依序评分和更新状态。"""

    def advance_window(
        self, start: int, end: int, edges: Sequence[Edge]
    ) -> WindowResult:
        self.synchronize()
        began = time.perf_counter_ns()
        phases = {
            name: 0.0
            for name in (
                "feature_update_ms",
                "inference_ms",
                "state_update_ms",
                "materialization_ms",
            )
        }
        rows = []
        # Native batches retain event/short-batch clocks inside the agent's full window.
        # 逐个处理已完整释放的原生批次并记录各阶段耗时。
        for batch_index, batch in enumerate(self.native_batches(start, end, edges)):
            results = {}
            for key, function in (
                ("feature_update_ms", lambda: self.feature_update(batch)),
                ("inference_ms", lambda: self.infer(results["feature_update_ms"])),
                (
                    "state_update_ms",
                    lambda: self.update_state(
                        results["feature_update_ms"], results["inference_ms"]
                    ),
                ),
                (
                    "materialization_ms",
                    lambda: self.materialize_rows(
                        results["feature_update_ms"], results["inference_ms"]
                    ),
                ),
            ):
                self.synchronize()
                with measured("detector." + key, batch=batch_index):
                    t = time.perf_counter_ns()
                    results[key] = function()
                    self.synchronize()
                    phases[key] += (time.perf_counter_ns() - t) / 1e6
            rows.extend(results["materialization_ms"])
        # 空窗口仍提交进度，不为需要非空图的模型伪造输入。
        self.synchronize()
        total = (time.perf_counter_ns() - began) / 1e6
        telemetry = {
            **phases,
            "total_ms": total,
            "edge_count": len(edges),
            "peak_cpu_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if platform.system() == "Darwin" else 1024),
            **self.memory_usage(),
        }
        return WindowResult(rows, telemetry)
