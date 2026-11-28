"""四个 detector 共用的冻结窗口推理接口。"""

from dataclasses import dataclass
import platform
import resource
import time
from typing import Protocol, Sequence

from apt_detection_agent.preprocessing.events import Edge
from apt_detection_agent.utils.runtime import measured


@dataclass(frozen=True)
class WindowResult:
    """承载当前窗口的检测分数及各阶段计算开销。"""

    rows: list[dict]
    metrics: dict


class Detector(Protocol):
    """所有冻结检测器共享的窗口推进和状态恢复合同。"""

    def reset(self) -> None:
        """恢复正常训练资源对应的初始推理状态。"""
        ...

    def advance_window(
        self, start: int, end: int, edges: Sequence[Edge]
    ) -> WindowResult:
        """处理当前已释放窗口，并返回分数与执行耗时。"""
        ...

    def snapshot(self) -> dict:
        """记录继续逐窗推理所需的最小状态。"""
        ...

    def restore(self, state: dict) -> None:
        """从同一冻结资源对应的状态继续推理。"""
        ...


class BatchedDetector:
    """保留方法内部批次，在同一环境窗口内依序评分和更新状态。"""

    def advance_window(
        self, start: int, end: int, edges: Sequence[Edge]
    ) -> WindowResult:
        """依序执行方法内部批次的特征、评分、状态更新与结果发布，并计时。"""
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
            "resource_scope": "shared_host_process",
            "edge_count": len(edges),
            "peak_cpu_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if platform.system() == "Darwin" else 1024),
            **self.memory_usage(),
        }
        return WindowResult(rows, telemetry)
