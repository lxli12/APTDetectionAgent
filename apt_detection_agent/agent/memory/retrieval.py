"""维护显式调查焦点、记忆搜索及可恢复的冻结分页。"""

import base64
from collections import Counter
import copy
import json
import math
import re

from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES, model_view
from apt_detection_agent.environment.tools.feedback import PublicValidationError
from apt_detection_agent.environment.tools.registry import restore_page_arguments
from apt_detection_agent.utils.configuration import agent_defaults
from apt_detection_agent.utils.storage import digest


def task_ready(task, now):
    """检查任务是否已由唤醒机制转为可执行状态。"""
    return task["state"] == "ready"  # 时间和实体条件均由 wake 匹配并记录具体依据。


def current_task(memory, cid, now):
    """返回案件明确选中的就绪任务，不自动选择其他问题。"""
    tasks = [
        t for t in memory.tasks.values() if t["case_id"] == cid and task_ready(t, now)
    ]
    preferred = memory.cases[cid].get("current_task_id")
    return next((t for t in tasks if t["task_id"] == preferred), None)


class Scheduler:
    """保留仍可调查的当前焦点，其他案件通过目录交由 Agent 选择。"""

    def select(self, memory, now):
        """在未关闭、未纯等待的案件中保留已有焦点。"""
        cases = [
            c for c in memory.cases.values() if c["status"] not in CLOSED_CASE_STATUSES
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
        return None  # 其他 ready 任务通过目录交付，由 Agent 明确选择。


def read_memory(self, arguments, size=None):
    """按操作读取记忆或执行 BM25 搜索，续页复用原冻结结果。"""
    size = (
        agent_defaults()["tool_limits"]["read_memory"]["memory_entries_per_page"]
        if size is None
        else size
    )
    arguments = restore_page_arguments(arguments)
    offset = 0
    if arguments.get("page_token"):
        try:
            token = json.loads(base64.urlsafe_b64decode(arguments["page_token"]))
            saved = self.query_pages[token["identity"]]
            if (
                saved["arguments"]
                != {k: v for k, v in arguments.items() if k != "page_token"}
                or type(token["offset"]) is not int
                or token["offset"] not in saved.get("issued_offsets", [])
            ):
                raise ValueError()
            offset = token["offset"]
            identity = token["identity"]
            return memory_page(self, identity, offset, size)
        except (ValueError, KeyError, TypeError):
            raise PublicValidationError(
                "invalid_memory_page_token: use next_page_token from the previous result"
            ) from None
    identity = digest(
        {
            "run": self.run_id,
            "version": self.version,
            "arguments": arguments,
            "retrieval": self.retrieval,
        }
    )
    if arguments["operation"] == "cases":
        rows = [
            copy.deepcopy(c)
            for c in self.cases.values()
            if not c["status"].startswith("closed_")
        ]
        result = {}
    elif arguments["operation"] == "tasks":
        rows = [
            copy.deepcopy(t)
            for t in self.tasks.values()
            if t["state"] not in {"done", "cancelled"}
        ]
        result = {}
    elif arguments["operation"] == "task":
        rows = self.task_records(arguments["task_id"])
        result = {"case_id": self.tasks[arguments["task_id"]]["case_id"]}
    elif arguments["operation"] == "case":
        cid = arguments["case_id"]
        case = self.case_record(cid)
        rows = (
            [{"kind": "note", **n} for n in self.notes.values() if n["case_id"] == cid]
            + [
                {"kind": "task", **t}
                for t in self.tasks.values()
                if t["case_id"] == cid
            ]
            + [{"kind": "link", **x} for x in case.get("links", [])]
            + [
                {"kind": "alert", **x}
                for x in self.alerts.values()
                if x["case_id"] == cid
            ]
        )
        result = {
            "case_id": cid,
            "question": case["question"],
            "state": case["status"],
        }
    else:
        query = arguments["query"].casefold()

        def terms(text):
            """提取英文标识、路径及中文字符作为检索词项。"""
            return re.findall(r"[a-z0-9_./:@-]+|[\u4e00-\u9fff]", text.casefold())

        case_refs = (
            self.case_record_ids(arguments["case_id"])
            if arguments.get("case_id")
            else set()
        )
        query_terms = set(terms(query))
        documents = []
        for kind in ("cases", "notes", "tasks", "alerts", "evidence", "anomalies"):
            for key, value in getattr(self, kind).items():
                if (
                    arguments.get("case_id")
                    and value.get("case_id") != arguments["case_id"]
                    and key not in case_refs
                ):
                    continue
                tr = arguments.get("time_range")
                timestamp = value.get(
                    "event_time_max",
                    value.get("updated_at", value.get("last_review")),
                )
                if tr and (
                    timestamp is None or not tr["start"] <= timestamp < tr["end"]
                ):
                    continue
                # 排序和片段都使用模型可见字段；原记录及其哈希仍用于身份和版本核验。
                text = json.dumps(model_view(value), ensure_ascii=False, sort_keys=True)
                documents.append((key, kind, value, text, Counter(terms(text))))
        frequencies = Counter(token for *_, counts in documents for token in counts)
        average = sum(sum(d[-1].values()) for d in documents) / max(1, len(documents))
        k1, b = self.retrieval["bm25_k1"], self.retrieval["bm25_b"]
        ranked = []
        for key, kind, value, text, counts in documents:
            score = 0.0
            for token in query_terms:
                frequency = counts[token]
                if frequency:
                    idf = math.log(
                        1
                        + (len(documents) - frequencies[token] + 0.5)
                        / (frequencies[token] + 0.5)
                    )
                    score += (
                        idf
                        * frequency
                        * (k1 + 1)
                        / (
                            frequency
                            + k1 * (1 - b + b * sum(counts.values()) / max(average, 1))
                        )
                    )
            exact = query == key.casefold() or query in text.casefold()
            if exact or score > 0:
                pos = text.casefold().find(query)
                if pos < 0:
                    pos = next(
                        (
                            text.casefold().find(t)
                            for t in terms(query)
                            if t in text.casefold()
                        ),
                        0,
                    )
                ranked.append(
                    (
                        not exact,
                        -score,
                        key,
                        {
                            "record_id": key,
                            "content_hash": digest(value),
                            "kind": kind,
                            "snippet": text[
                                max(
                                    0, pos - self.retrieval["snippet_before_chars"]
                                ) : pos
                                + self.retrieval["snippet_after_chars"]
                            ],
                            **{
                                k: value[k]
                                for k in (
                                    "case_id",
                                    "question",
                                    "source",
                                    "event_time_min",
                                    "event_time_max",
                                )
                                if k in value
                            },
                        },
                    )
                )
        rows = [row[-1] for row in sorted(ranked, key=lambda row: row[:3])]
        result = {}
    self.query_pages.setdefault(
        identity,
        {
            "arguments": {k: v for k, v in arguments.items() if k != "page_token"},
            "rows": copy.deepcopy(rows),
            "result": copy.deepcopy(result),
        },
    )
    return memory_page(self, identity, offset, size)


def memory_page(self, identity, offset, size):
    """读取冻结结果的指定区间，并登记允许继续读取的偏移。"""
    saved = self.query_pages[identity]
    rows = saved["rows"]
    result = {
        **copy.deepcopy(saved["result"]),
        "records": copy.deepcopy(rows[offset : offset + size]),
        "page": {
            "query_id": identity,
            "unit": "memory_records",
            "total": len(rows),
            "start": offset + 1 if rows[offset : offset + size] else 0,
            "end": min(offset + size, len(rows)),
        },
    }
    if offset + size < len(rows):
        if offset + size not in saved.setdefault("issued_offsets", []):
            saved["issued_offsets"].append(offset + size)
        result["next_page_token"] = base64.urlsafe_b64encode(
            json.dumps(
                {
                    "identity": identity,
                    "offset": offset + size,
                    "arguments": saved["arguments"],
                }
            ).encode()
        ).decode()
    return result
