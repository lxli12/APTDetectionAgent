"""统一源日期边界、有效窗口与回放序号。"""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from env.schemas import AGENT_WINDOW_NS
from storage import digest


def eastern_ns(value):
    """按上游美东本地时间解释日期，保留夏令时边界。"""
    dt = datetime.fromisoformat(value).replace(tzinfo=ZoneInfo("US/Eastern"))
    return int(dt.timestamp()) * 1_000_000_000


def date_bounds(date):
    dt = datetime.fromisoformat(date)
    return eastern_ns(dt.isoformat()), eastern_ns((dt + timedelta(days=1)).isoformat())


class SourceCalendar:
    """仅枚举完整落在选定源日期内的窗口；日期空档不代表无活动。"""

    def __init__(self, intervals):
        self.intervals = tuple(sorted(tuple(pair) for pair in intervals))
        previous = None
        for start, end in self.intervals:
            if (
                type(start) is not int
                or type(end) is not int
                or start >= end
                or start % AGENT_WINDOW_NS
                or end % AGENT_WINDOW_NS
                or previous is not None
                and start < previous
            ):
                raise ValueError(
                    "source calendar requires ordered nonoverlapping full windows"
                )
            previous = end
        if not self.intervals:
            raise ValueError("source calendar is empty")
        self.identity = digest(
            {"intervals": self.intervals, "window_ns": AGENT_WINDOW_NS}
        )

    @classmethod
    def from_dates(cls, dates):
        return cls(date_bounds(day) for day in dates)

    @classmethod
    def for_partition(cls, partition):
        """调查回放使用上游测试日期，与 Agent 的训练或测试角色分开。"""
        from preprocessing.datasets import public_dataset

        return cls.from_dates(public_dataset(partition)["test_dates"])

    def windows(self, start, end):
        if (
            type(start) is not int
            or type(end) is not int
            or start >= end
            or start % AGENT_WINDOW_NS
            or end % AGENT_WINDOW_NS
        ):
            raise ValueError("episode bounds must be aligned full windows")
        return tuple(
            (s, s + AGENT_WINDOW_NS)
            for lo, hi in self.intervals
            for s in range(max(lo, start), min(hi, end), AGENT_WINDOW_NS)
            if s + AGENT_WINDOW_NS <= min(hi, end)
        )

    def source_day(self, start, end):
        """检测器闭图必须使用源日边界，不能跨日拼接尾部。"""
        return next(
            (day for day in self.intervals if day[0] <= start < end <= day[1]), None
        )

    def gaps(self, start, end):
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
