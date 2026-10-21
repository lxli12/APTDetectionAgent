"""按案件状态、缺口与稳定身份选择焦点。"""

from env.schemas import TERMINAL_CASE_STATUSES


class Scheduler:
    def select(self, memory, now):
        cases = [
            c
            for c in memory.cases.values()
            if c["status"] not in TERMINAL_CASE_STATUSES | {"deferred"}
        ]

        def rank(c):
            gap = sum(
                g["case_id"] == c["case_id"]
                and g["status"] == "open"
                and (g["wait_until"] is None or now >= g["wait_until"])
                for g in memory.gaps.values()
            )
            return (
                -bool(c["wake_reasons"]),
                -("alert_activity" in c["wake_reasons"]),
                -gap,
                -c["priority"],
                c["last_review"],
                c["case_id"],
            )

        return min(cases, key=rank)["case_id"] if cases else None
