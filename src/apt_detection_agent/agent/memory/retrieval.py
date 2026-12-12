"""维护显式调查焦点、记忆搜索及可恢复的冻结分页。"""

from apt_detection_agent.environment.tools.interface import detail_arguments, fragment_coverage_key
import copy
import json
import re
import sqlite3

from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES, case_view, model_view
from apt_detection_agent.environment.tools.feedback import PublicValidationError
from apt_detection_agent.environment.tools.registry import invalid_cursor, restore_page_arguments
from apt_detection_agent.environment.tools.interface import parse_page_token
from apt_detection_agent.utils.configuration import agent_defaults
from apt_detection_agent.utils.storage import canonical, digest


def task_ready(task, now):
    """检查任务是否已由唤醒机制转为可执行状态。"""
    return task["state"] == "ready"  # 时间和实体条件均由 wake 匹配并记录具体依据。


def current_task(memory, cid, now):
    """返回案件明确选中的就绪任务，不自动选择其他问题。"""
    tasks = [t for t in memory.tasks.values() if t["case_id"] == cid and task_ready(t, now)]
    preferred = memory.cases[cid].get("current_task_id")
    return next((t for t in tasks if t["task_id"] == preferred), None)


class Scheduler:
    """保留仍可调查的当前焦点，其他案件通过目录交由 Agent 选择。"""

    def select(self, memory, now):
        """保留未关闭案件焦点，等待任务不改变归属。"""
        case = memory.cases.get(memory.focus)
        return memory.focus if case and case["status"] not in CLOSED_CASE_STATUSES else None


class MemoryIndex:
    """用 SQLite 全文索引保存可重建的检索投影，提交时增量更新。"""

    def __init__(self):
        """创建记录定位与全文查询索引。"""
        self.db = sqlite3.connect(":memory:")
        self.db.execute(
            "CREATE VIRTUAL TABLE documents USING fts5(identifier UNINDEXED, kind UNINDEXED, case_id UNINDEXED, timestamp UNINDEXED, text)"
        )
        self.db.execute("CREATE TABLE identifiers (id INTEGER PRIMARY KEY, identifier TEXT UNIQUE)")
        self.db.execute("CREATE TABLE entities (node TEXT, case_id TEXT, PRIMARY KEY(node, case_id))")

    def __deepcopy__(self, memo):
        """为隔离视图复制派生索引，不共享写入状态。"""
        result = type(self)()
        self.db.commit()
        self.db.backup(result.db)
        return result

    def put(self, identifier, kind, value):
        """更新一条已变化记录的模型可见文本。"""
        if kind == "cases":
            value = case_view(value)
        self.db.execute("INSERT OR IGNORE INTO identifiers(identifier) VALUES (?)", (identifier,))
        rowid = self.db.execute("SELECT id FROM identifiers WHERE identifier=?", (identifier,)).fetchone()[0]
        self.db.execute("DELETE FROM documents WHERE rowid=?", (rowid,))
        stamp = value.get("event_time_max", value.get("updated_at", value.get("last_review", 0)))
        self.db.execute(
            "INSERT INTO documents(rowid,identifier,kind,case_id,timestamp,text) VALUES (?,?,?,?,?,?)",
            (rowid, identifier, kind, value.get("case_id"), stamp, json.dumps(model_view(value), ensure_ascii=False)),
        )

    def remove(self, identifier):
        """撤下被累计摘要替代的活动索引项，原版本仍保存在轨迹中。"""
        self.db.execute("DELETE FROM documents WHERE identifier=?", (identifier,))

    def update_case(self, memory, cid, changes=None):
        """更新指定案件的文本和有依据的实体关联。"""
        case = memory.cases[cid]
        if changes is None:
            self.put(cid, "cases", case)
        else:
            for change in changes:
                value = change["value"]
                if value and (value.get("case_id") == cid):
                    self.put(change["record_id"], change["collection"], value)
        nodes = set(case.get("seed_entities", []))
        for kind in ("notes", "tasks", "alerts"):
            for key, value in getattr(memory, kind).items():
                if value["case_id"] != cid:
                    continue
                if changes is None:
                    self.put(key, kind, value)
                if kind == "alerts" and value["status"] == "active":
                    nodes.update(value["predicted_malicious_nodes"])
                if kind == "notes" and value.get("status") == "supported":
                    for ref in value.get("sources", []):
                        if "record_id" in ref:
                            nodes.update(memory.presented_members.get(ref["record_id"], {}).get("node_uuids", []))
        self.db.execute("DELETE FROM entities WHERE case_id=?", (cid,))
        self.db.executemany("INSERT INTO entities VALUES (?,?)", ((n, cid) for n in nodes))

    def related(self, nodes):
        """按精确实体查找相关案件，不遍历历史案件正文。"""
        result = {}
        for node in set(nodes):
            for (cid,) in self.db.execute("SELECT case_id FROM entities WHERE node=?", (node,)):
                result.setdefault(cid, []).append(node)
        return result

    def search(self, arguments, case_refs=(), *, snippet_tokens):
        """按案件和时间筛选全文命中，返回可继续分页的定位结果。"""
        query = arguments["query"]
        tokens = re.findall(r"[\w./:@-]+", query)
        if not tokens:
            return []
        expression = " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)
        conditions, params = ["documents MATCH ?"], [expression]
        if arguments.get("case_id"):
            conditions.append("(case_id=? OR identifier IN (" + ",".join("?" for _ in case_refs) + "))")
            params.extend([arguments["case_id"], *case_refs])
        if arguments.get("time_range"):
            conditions.append("CAST(timestamp AS INTEGER)>=? AND CAST(timestamp AS INTEGER)<?")
            params.extend(arguments["time_range"][k] for k in ("start", "end"))
        sql = (
            "SELECT identifier,kind,case_id,timestamp,snippet(documents,4,'','', ' … ',?) FROM documents WHERE "
            + " AND ".join(conditions)
            + " ORDER BY identifier=? DESC, rank"
        )
        matches = [
            dict(record_id=r[0], kind=r[1], case_id=r[2], timestamp=r[3], snippet=r[4])
            for r in self.db.execute(sql, (snippet_tokens, *params, query))
        ]
        related = self.related([query])
        if not related:
            return matches
        # 实体索引可定位正文未重复写入 UUID 的案件，优先返回这些精确关联。
        exact = []
        for cid in related:
            if arguments.get("case_id") not in {None, cid}:
                continue
            row = self.db.execute(
                "SELECT identifier,kind,case_id,timestamp FROM documents WHERE rowid=(SELECT id FROM identifiers WHERE identifier=?)",
                (cid,),
            ).fetchone()
            tr = arguments.get("time_range")
            if row and (not tr or tr["start"] <= row[3] < tr["end"]):
                exact.append(dict(record_id=row[0], kind=row[1], case_id=row[2], timestamp=row[3], snippet=f"Shared entity: {query}"))
        ids = {row["record_id"] for row in exact}
        return exact + [row for row in matches if row["record_id"] not in ids]


def read_memory(self, arguments, size=None):
    """按操作读取记忆或执行 BM25 搜索，续页复用原冻结结果。"""
    size = agent_defaults()["tool_limits"]["read_memory"]["memory_entries_per_page"] if size is None else size
    if "fragment_ref" in arguments:
        text, saved = fragment_text(self, arguments)
        fragment = {"total": len(text), **arguments}
        key = fragment_coverage_key(arguments["fragment_ref"], arguments.get("path", []))
        intervals = self.presented_pages.get(key, ())
        if any(first <= arguments.get("offset", 0) and end >= len(text) for first, end in intervals):
            fragment["reused"] = True
            value = saved["fragment"]
            if not arguments.get("path") and isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict) and intervals[0] == [0, len(text)]:
                card = value[0]
                if card.get("record_id"):
                    fragment["record_id"] = card["record_id"]
                    fragment["source_page"] = card.get("page") or {}
        return {"records": [], "fragment": fragment}
    arguments = restore_page_arguments(arguments, self.query_pages, "read_memory")
    offset = 0
    if arguments.get("page_token"):
        saved = None
        try:
            identity, position = parse_page_token(arguments["page_token"])
            saved = self.query_pages[identity]
            if saved["arguments"] != {k: v for k, v in arguments.items() if k != "page_token"} or position not in saved.get(
                "issued_offsets", []
            ):
                raise ValueError()
            offset = position
            return memory_page(self, identity, offset, size)
        except (ValueError, KeyError, TypeError, AttributeError):
            raise invalid_cursor(saved) from None
    identity = f"M{len(self.query_pages) + 1:06d}"
    if arguments["operation"] == "cases":
        rows = [case_view(c) for c in self.cases.values() if not c["status"].startswith("closed_")]
        result = {}
    elif arguments["operation"] == "query_receipt":
        index = self._query_receipts.get(arguments["query_ref"])
        if index is None:
            raise PublicValidationError("source_not_loaded: choose a displayed successful query")
        query = self.queries[index]
        requested = (query.get("requested_decision") or {}).get("action")
        rows = [{"query_ref": query["call_id"], "messages": query["public_messages"]}]
        if requested is not None:
            rows[0]["action"] = requested
        result = {}
    elif arguments["operation"] == "detector_queries":
        rows = self.detector_queries()
        result = {}
    elif arguments["operation"] == "materials":
        case = self.case_record(arguments["case_id"])
        retained = case.get("retained_materials", {})
        keys = arguments.get("record_ids", retained)
        rows = []
        for key in keys:
            if key not in retained:
                raise PublicValidationError("INVALID_REFERENCE: \"record_ids\" must identify materials retained in this case; Read the case material directory and resubmit its retained \"record_ids\".")
            rows.extend({**copy.deepcopy(page["record"]), "retention": {k: page[k] for k in ("task_id", "reason", "member") if k in page}} for page in retained[key].values())
        result = {"case_id": case["case_id"]}
    elif arguments["operation"] == "tasks":
        rows = [copy.deepcopy(t) for t in self.tasks.values() if t["state"] not in {"done", "cancelled"}]
        result = {}
    elif arguments["operation"] == "task":
        rows = self.task_records(arguments["task_id"])
        result = {"case_id": self.tasks[arguments["task_id"]]["case_id"]}
    elif arguments["operation"] == "case":
        cid = arguments["case_id"]
        case = self.case_record(cid)
        rows = (
            [{"kind": "note", **self.ledger.note_view(n, self)} for n in self.notes.values() if n["case_id"] == cid]
            + [{"kind": "task", **t} for t in self.tasks.values() if t["case_id"] == cid]
            + [{"kind": "link", **x} for x in case.get("links", [])]
            + [{"kind": "alert", **x} for x in self.alerts.values() if x["case_id"] == cid]
        )
        rows.extend(
            {"kind": "summary", "record_id": row["summary_id"], "scope": row["scope"], "summary": row["text"]}
            for row in self.summaries.get("history", {}).get("segments", [])
            if cid in row["scope"]["case_ids"]
        )
        rows.extend({"kind": "obligation", **row} for row in self.ledger.visible_obligations() if row["case_id"] == cid)
        result = {"case_id": cid, "question": case["question"], "state": case["status"], **{key: copy.deepcopy(case[key]) for key in ("conclusion", "conclusion_sources") if key in case}}
        if case.get("retained_materials"):
            result["retained_materials"] = case_view(case)["retained_materials"]
    else:
        refs = self.case_record_ids(arguments["case_id"]) if arguments.get("case_id") else ()
        refs = set(refs)
        refs.update(
            row["summary_id"]
            for row in self.summaries.get("history", {}).get("segments", [])
            if arguments.get("case_id") in row["scope"]["case_ids"]
        )
        rows = self._search.search(arguments, refs, snippet_tokens=self.retrieval["snippet_tokens"])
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
        saved = {**saved, "issued_offsets": list(saved.get("issued_offsets", []))}
        self.query_pages[identity] = saved
        if offset + size not in saved.setdefault("issued_offsets", []):
            saved["issued_offsets"].append(offset + size)
        result["next_page_token"] = f"{identity}:{offset + size}"
    return result


def fragment_read(ref, path=(), offset=0):
    """生成定位冻结字段的下一次工具调用。"""
    return {"tool_name": "read_detail", "arguments": detail_arguments({"fragment_ref": ref, "path": list(path), "offset": offset})}


def freeze_fragment(preview, value, records=()):
    """在展示预览中注册不可变字段及其证据成员。"""
    ref = "F-" + digest([value, records]).split(":")[1]
    if ref not in preview.query_pages:
        preview.query_pages[ref] = {"fragment": copy.deepcopy(value), "records": copy.deepcopy(list(records))}
    return {"read": fragment_read(ref), "json_characters": len(canonical(value))}


def fragment_text(memory, args):
    """按路径定位模型可见原文，检查续读起点。"""
    try:
        saved = memory.query_pages[args["fragment_ref"]]
        value = saved["fragment"]
        for key in args.get("path", []):
            if isinstance(value, list) and type(key) is int and key >= 0:
                value = value[key]
            elif isinstance(value, dict) and isinstance(key, str):
                value = value[key]
            else:
                raise KeyError(key)
        text = canonical(value)
        offset = args.get("offset", 0)
        if type(offset) is not int or not 0 <= offset < len(text):
            raise ValueError()
    except (KeyError, IndexError, ValueError, TypeError):
        raise PublicValidationError("INVALID_REFERENCE: fragment location is invalid; Copy a returned \"read_detail\" fragment reference, use JSON keys or zero-based indices in \"ref.path\", and choose \"ref.offset\" inside the serialized field.") from None
    return text, saved
