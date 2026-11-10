"""实际选择案件与当前问题；最新结果完整交付，不做第二次选卡。"""

from copy import deepcopy

from apt_agent.interfaces import RetrievalResult
from env.schemas import TERMINAL_CASE_STATUSES


def task_ready(task, memory, now):
    if task["state"] == "ready":
        return True
    if task["state"] != "waiting":
        return False
    from apt_agent.validation import utc_ns

    wake = task["wake"]
    if "after" in wake:
        return now >= utc_ns(wake["after"])
    node = memory.entities.get(wake["node_uuid"], {})
    return (node.get("last_seen_event_time") or 0) >= task["waiting_since"]


def current_task(memory, cid, now):
    tasks = [
        t
        for t in memory.tasks.values()
        if t["case_id"] == cid and task_ready(t, memory, now)
    ]
    preferred = memory.cases[cid].get("current_task_id")
    return next(
        (t for t in tasks if t["task_id"] == preferred), tasks[0] if tasks else None
    )


class Scheduler:
    def select(self, memory, now, excluded=()):
        cases = [
            c
            for c in memory.cases.values()
            if c["status"] not in TERMINAL_CASE_STATUSES
            and c["case_id"] not in excluded
        ]
        cases = [
            c
            for c in cases
            if current_task(memory, c["case_id"], now)
            or not any(
                t["case_id"] == c["case_id"] and t["state"] == "waiting"
                for t in memory.tasks.values()
            )
        ]
        if memory.focus in {c["case_id"] for c in cases}:
            return memory.focus
        return (
            min(cases, key=lambda c: (-c["priority"], c["last_review"], c["case_id"]))[
                "case_id"
            ]
            if cases
            else None
        )


class CaseRetriever:
    def retrieve(self, observation, memory, case):
        result = observation.get("last_result") or {}
        payload = result.get("payload", {})
        cards = {}
        for field in ("cards", "evidence", "anomalies"):
            for card in payload.get(field, []):
                key = card.get("evidence_id", card.get("anomaly_id"))
                if key:
                    cards[key] = deepcopy(card)
        if case:
            for key, page in case.get("last_result_pages", {}).items():
                cards.setdefault(key, deepcopy(page))
        refs = set(cards)
        return RetrievalResult(
            cards=cards,
            refs=refs,
            fresh_refs=list(cards),
            case_refs=set(),
            required_refs=refs,
        )
