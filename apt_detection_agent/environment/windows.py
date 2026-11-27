"""定义调查任务、执行预算、完整窗口日历与可见边界，核对窗口处理时效。"""

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from apt_detection_agent.environment.tools.feedback import ContractError
from apt_detection_agent.preprocessing import dataset
from apt_detection_agent.utils.configuration import Contract, WINDOW_NS, agent_defaults
from apt_detection_agent.utils.runtime import PHASES, profile_identity
from apt_detection_agent.utils.storage import digest


@dataclass(frozen=True)
class Visibility:
    """记录已发布完整窗口的右开时间边界。"""

    event_ns: int

    def allows(self, edge):
        """判断事件是否早于当前可见边界。"""
        return edge.event_ns < self.event_ns


class SourceCalendar:
    """仅枚举完整落在选定源日期内的窗口；日期空档不代表无活动。"""

    def __init__(self, intervals):
        """保存不重叠的完整窗口区间，拒绝空日历和未对齐边界。"""
        self.intervals = tuple(sorted(tuple(pair) for pair in intervals))
        previous = None
        for start, end in self.intervals:
            if (
                type(start) is not int
                or type(end) is not int
                or start >= end
                or start % WINDOW_NS
                or end % WINDOW_NS
                or previous is not None
                and start < previous
            ):
                raise ValueError(
                    "source calendar requires ordered nonoverlapping full windows"
                )
            previous = end
        if not self.intervals:
            raise ValueError("source calendar is empty")
        self.identity = digest({"intervals": self.intervals, "window_ns": WINDOW_NS})

    @classmethod
    def from_dates(cls, dates):
        """从公开源日期构造事件时间日历。"""
        return cls(dataset.date_bounds(day) for day in dates)

    @classmethod
    def for_partition(cls, partition):
        """调查回放使用上游测试日期，与 Agent 的训练或测试角色分开。"""
        return cls.from_dates(dataset.public_dataset(partition)["test_dates"])

    def windows(self, start, end):
        """枚举任务范围内完整可用的十五分钟窗口，跳过源日期空档。"""
        if (
            type(start) is not int
            or type(end) is not int
            or start >= end
            or start % WINDOW_NS
            or end % WINDOW_NS
        ):
            raise ValueError("episode bounds must be aligned full windows")
        return tuple(
            (s, s + WINDOW_NS)
            for lo, hi in self.intervals
            for s in range(max(lo, start), min(hi, end), WINDOW_NS)
            if s + WINDOW_NS <= min(hi, end)
        )

    def source_day(self, start, end):
        """检测器闭图必须使用源日边界，不能跨日拼接尾部。"""
        return next(
            (day for day in self.intervals if day[0] <= start < end <= day[1]), None
        )

    def gaps(self, start, end):
        """返回任务范围内没有公开源日期覆盖的时间区间。"""
        cursor, gaps = start, []
        for lo, hi in self.intervals:
            if hi <= cursor or lo >= end:
                continue
            if cursor < lo:
                gaps.append([cursor, lo])
            cursor = max(cursor, min(hi, end))
        if cursor < end:
            gaps.append([cursor, end])
        return gaps


class Budgets(Contract):
    """定义策略、工具、取证范围及窗口动作的执行额度。"""

    policy_decision_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["policy_decision_limit"],
        gt=0,
    )
    tool_call_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["tool_call_limit"],
        gt=0,
    )
    total_input_token_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["total_input_token_limit"],
        gt=0,
    )
    tool_output_byte_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["tool_output_byte_limit"],
        gt=0,
    )
    retrieved_node_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["retrieved_node_limit"],
        gt=0,
    )
    retrieved_edge_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["retrieved_edge_limit"],
        gt=0,
    )
    consecutive_rejection_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"][
            "consecutive_rejection_limit"
        ],
        gt=0,
    )
    window_action_limit: int = Field(
        default_factory=lambda: agent_defaults()["budgets"]["window_action_limit"],
        gt=0,
    )


class ToolExecution(Contract):
    """定义事件读取批大小和邻居调查展示参数。"""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, strict=True)

    replay_events_per_read: int = Field(
        default_factory=lambda: agent_defaults()["tool_execution"][
            "replay_events_per_read"
        ],
        gt=0,
    )
    neighbor_query_events_per_read: int = Field(
        default_factory=lambda: agent_defaults()["tool_execution"][
            "neighbor_query_events_per_read"
        ],
        gt=0,
    )
    neighbor_event_example_limit: int = Field(
        default_factory=lambda: agent_defaults()["tool_execution"][
            "neighbor_event_example_limit"
        ],
        gt=0,
    )


def default_tool_limits():
    """从唯一 Agent 配置读取工具预算默认值。"""
    return agent_defaults()["tool_limits"]


class EpisodeTask(Contract):
    """声明一次调查的数据范围、冻结资源、预算与续跑来源。"""

    run_id: str
    partition: str
    host: str
    platform: str | None = Field(default=None, min_length=1)
    split_role: Literal["agent_train", "agent_test"]
    start_ns: int
    end_ns: int
    interval_ns: Literal[900_000_000_000] = WINDOW_NS
    tool_limits: dict[str, dict[str, int]] = Field(default_factory=default_tool_limits)
    tool_execution: ToolExecution = Field(default_factory=ToolExecution)
    budgets: Budgets = Field(default_factory=Budgets)
    resource_hashes: dict[str, str]
    frozen_config_hash: str | None = None
    frozen_inventory_path: str | None = None
    public_freeze_receipt: str | None = None
    source_checkpoint_hash: str | None = None
    initial_environment_ref: str | None = None
    initial_memory_hash: str | None = None
    initial_visible_until_exclusive: int | None = None

    @model_validator(mode="after")
    def bounds(self):
        """检查预算结构、完整窗口边界及续跑来源是否自洽。"""
        defaults = default_tool_limits()
        if set(self.tool_limits) != set(defaults) or any(
            set(self.tool_limits[name]) != set(fields)
            or any(
                type(v) is not int or v <= 0 for v in self.tool_limits[name].values()
            )
            for name, fields in defaults.items()
        ):
            raise ContractError("task_must_freeze_complete_positive_tool_limits")
        if any(
            x is not None
            for x in (
                self.source_checkpoint_hash,
                self.initial_environment_ref,
                self.initial_memory_hash,
                self.initial_visible_until_exclusive,
            )
        ) and not all(
            x is not None
            for x in (
                self.source_checkpoint_hash,
                self.initial_environment_ref,
                self.initial_memory_hash,
                self.initial_visible_until_exclusive,
            )
        ):
            raise ContractError(
                "continuation_requires_all_public_initial_state_references"
            )
        if self.end_ns <= self.start_ns:
            raise ContractError("invalid_episode_bounds")
        if self.start_ns % WINDOW_NS or self.end_ns % WINDOW_NS:
            raise ContractError("episode_bounds_must_align_to_utc_quarter_hour_windows")
        if self.initial_visible_until_exclusive is not None and (
            self.initial_visible_until_exclusive % WINDOW_NS
            or not self.start_ns <= self.initial_visible_until_exclusive <= self.end_ns
        ):
            raise ContractError(
                "continuation_visibility_must_be_an_aligned_episode_boundary"
            )
        if self.split_role == "agent_test" and not self.frozen_config_hash:
            raise ContractError("test_requires_frozen_experiment")
        return self


def task_inputs(task: dict) -> dict:
    """执行额度可在续跑时调整，不改变数据、模型或窗口输入。"""
    return {key: value for key, value in task.items() if key != "budgets"}


def verify_timing_evidence(
    report,
    partition,
    artifact_hashes,
    hardware,
    concurrency,
    *,
    require_production=False,
):
    """核对完整窗口的冷推理计时、资源绑定及实时处理能力。"""
    profile_identity(hardware, concurrency)
    if (
        not isinstance(report, dict)
        or report.get("profile") != "cold_integrated"
        or report.get("cold_start") is not True
        or report.get("complete") is not True
        or report.get("partition") != partition
        or report.get("hardware_profile") != hardware
        or report.get("concurrency_profile") != concurrency
        or report.get("artifact_hashes") != artifact_hashes
        or report.get("report_hash")
        != digest({k: v for k, v in report.items() if k != "report_hash"})
    ):
        raise ValueError("matching measured cold timing evidence is required")
    windows = report.get("expected_windows", [])
    if not windows or len({tuple(w) for w in windows}) != len(windows):
        raise ValueError("full-window coverage declaration required")
    if windows != sorted(windows) or any(
        type(s) is not int or type(e) is not int or s % WINDOW_NS or e - s != WINDOW_NS
        for s, e in windows
    ):
        raise ValueError("timing coverage requires ordered aligned full 900s windows")
    # 正式准入额外要求生产来源与完整公开窗口证据。
    if require_production:
        calendar = SourceCalendar.for_partition(partition)
        expected = [
            list(window)
            for window in calendar.windows(
                calendar.intervals[0][0], calendar.intervals[-1][1]
            )
        ]
        if report.get("production_data") is not True or windows != expected:
            raise ValueError(
                "production timing must cover every official mixed-stream window"
            )
        equivalence = report.get("equivalence", [])
        if [r.get("window_start_ns") for r in equivalence] != [w[0] for w in windows]:
            raise ValueError("full cold/cache equivalence evidence required")
        for row in equivalence:
            checks = row.get("detectors", {})
            if set(checks) != set(artifact_hashes) or any(
                check.get("passed") is not True
                or type(check.get("cold_rows")) is not int
                or check["cold_rows"] < 0
                or check["cold_rows"] != check.get("cached_rows")
                for check in checks.values()
            ):
                raise ValueError("cold/cache score equivalence failed or incomplete")
    records = report.get("windows", [])
    if [[r["window_start_ns"], r["window_end_ns"]] for r in records] != windows:
        raise ValueError("timing evidence omits or duplicates expected windows")
    ids = list(concurrency["order"])
    if not ids or set(ids) != set(artifact_hashes):
        raise ValueError("all admitted detectors must be timed together")
    values = {key: [] for key in ids}
    combined = []
    # 逐窗口核对检测器集合、耗时与资源测量。
    for row in records:
        if (
            row.get("profile") != "cold_integrated"
            or row.get("warm_cached") is not False
        ):
            raise ValueError("warm cache cannot establish online capability")
        entries = row["detectors"]
        if [item["detector_id"] for item in entries] != ids:
            raise ValueError("incomplete detector timing matrix")
        total = row["all_detectors_ms"]
        if not isinstance(total, (float, int)) or not isfinite(total) or total < 0:
            raise ValueError("invalid measured wall time")
        combined.append(total)
        for item in entries:
            for key in (*PHASES, "total_ms"):
                if (
                    not isinstance(item[key], (float, int))
                    or not isfinite(item[key])
                    or item[key] < 0
                ):
                    raise ValueError(
                        "all actual cold execution phases must be measured"
                    )
            if (
                item["total_ms"] + 1e-6 < sum(item[key] for key in PHASES)
                or type(item["edge_count"]) is not int
                or item["edge_count"] < 0
            ):
                raise ValueError("timing phases or edge count inconsistent")
            rss = item.get("peak_cpu_rss_bytes")
            if type(rss) is not int or rss < 0:
                raise ValueError("valid RAM measurement missing")
            for name in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes"):
                value = item.get(name)
                if (hardware.get("gpus") and value is None) or (
                    value is not None and (type(value) is not int or value < 0)
                ):
                    raise ValueError("valid GPU memory measurement missing")
            values[item["detector_id"]].append(item["total_ms"])
        if total + 1e-6 < max(item["total_ms"] for item in entries):
            raise ValueError("aggregate time excludes detector execution")
    summary = {}
    for name, times in {**values, "all_detectors": combined}.items():
        p90 = sorted(times)[ceil(0.9 * len(times)) - 1] / 1000
        rtf = sum(times) / 1000 / (len(windows) * 900)
        summary[name] = {"p90_seconds": p90, "real_time_factor": rtf}
        if p90 >= 900 or rtf >= 1:
            raise ValueError("detector cold window real-time admission failed")
    return summary
