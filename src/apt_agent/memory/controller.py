"""当前调查记录、分页读视图、原子记忆事务与任务唤醒。"""

# 模块关系：维护案件、笔记、任务、告警及不可变观察引用；查询冻结分页 → 事务预演／提交 → 版本读视图 → 新窗口触发唤醒。摘要独立保存，不替代正式记忆。

from __future__ import annotations

import copy
import math
import re
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from apt_agent.memory.records import append_versions, rebuild_views
from apt_agent.memory.triggers import TriggerIndex, TriggerLimits, subscriptions
from env.schemas import (
    TERMINAL_CASE_STATUSES,
)
from env.tools.feedback import ContractError, validate_references
from env.tools.feedback import PublicValidationError
from storage import agent_defaults, digest


# 类型职责：BM25 排序和命中片段长度配置，拒绝未知字段及非法数值。
class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    # 字段：bm25_k1 — BM25 词频饱和系数。
    bm25_k1: float = Field(gt=0)
    # 字段：bm25_b — BM25 文档长度归一化系数，范围 0 到 1。
    bm25_b: float = Field(ge=0, le=1)
    # 字段：snippet_before_chars — 命中词前保留的字符数。
    snippet_before_chars: int = Field(ge=0)
    # 字段：snippet_after_chars — 命中词后保留的字符数。
    snippet_after_chars: int = Field(gt=0)


# 类型职责：维护权威调查记录、查询历史和冻结检索页，事务及恢复以版本链为依据。
class MemoryController:
    # 用途：初始化 MemoryController 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：run_id：一次运行的唯一标识。
    #       partition：数据分区标识；不能与其他分区的资源混用。
    #       trigger_limits：触发订阅和匹配的配置限制；默认 None。
    #       retrieval：记忆检索的 BM25 及片段展示配置；默认 None。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, run_id, partition, trigger_limits=None, retrieval=None):
        self.run_id, self.partition = run_id, partition
        self.retrieval = RetrievalConfig.model_validate(
            {
                **agent_defaults()["memory"]["retrieval"],
                **(retrieval or {}),
            }
        ).model_dump()
        self.trigger_limits = TriggerLimits.model_validate(
            trigger_limits or {}
        ).model_dump()
        self._trigger_index = TriggerIndex()
        self.committed_decisions = {}
        self.version = 0
        self.focus = None
        self.cases = {}
        self.summaries = {}
        self.query_pages = {}
        self.presented_pages = {}
        self.notes = {}
        self.tasks = {}
        self.presented_records = set()
        self.presented_members = {}
        self.alerts = {}
        self.evidence = {}
        self.anomalies = {}
        self.history = []
        self.investigation_records = []
        self.alert_history = []
        self.queries = []
        self.provisional_snapshots = []

    # 用途：复制并裁出当前窗口涉及的调查状态，供 disable_memory 消融使用。
    # 输入：start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    # 返回：独立记忆视图；原控制器、版本链和历史产物不变。
    def context_view(self, start):
        """生成仅含当前窗口调查的隔离视图，原有持久状态与版本不变。"""
        memory = copy.deepcopy(self)
        memory.cases = {
            k: c for k, c in memory.cases.items() if c["last_review"] > start
        }
        memory.focus = memory.focus if memory.focus in memory.cases else None
        memory.alerts = {
            k: a for k, a in memory.alerts.items() if a["case_id"] in memory.cases
        }
        for field in ("notes", "tasks"):
            setattr(
                memory,
                field,
                {
                    k: v
                    for k, v in getattr(memory, field).items()
                    if v["case_id"] in memory.cases
                },
            )
        memory.summaries = {}
        memory.queries = [
            q for q in memory.queries if q["visible_until_exclusive"] > start
        ]
        return memory

    # 输入：案件 ID；返回仅由案件、笔记和显式案件关联引用的事实记录 ID。
    def case_record_ids(self, case_id):
        case = self._case(case_id)
        refs = set(case.get("source_refs", []))
        for item in [
            *case.get("links", []),
            *(n for n in self.notes.values() if n["case_id"] == case_id),
        ]:
            refs.update(source["record_id"] for source in item.get("sources", []))
        return refs

    # 输入：待选任务 ID；返回当前问题及同案关联笔记、明确来源和真实唤醒依据。
    def task_records(self, task_id):
        if task_id not in self.tasks:
            raise PublicValidationError("unknown_task: choose an existing task_id")
        task = self.tasks[task_id]
        notes = [
            n
            for n in self.notes.values()
            if n["case_id"] == task["case_id"]
            and (
                n["kind"] == "finding"
                or n["note_id"] in task.get("hypothesis_ids", [])
                or n["note_id"] == task.get("completion_note_id")
            )
        ]
        refs = {r["record_id"] for n in notes for r in n.get("sources", [])}
        refs.update(self.cases[task["case_id"]].get("source_refs", []))
        return [
            copy.deepcopy(task),
            *copy.deepcopy(notes),
            *[
                copy.deepcopy(self.evidence.get(key) or self.anomalies[key])
                for key in sorted(refs)
                if key in self.evidence or key in self.anomalies
            ],
        ]

    # 用途：按 operation 读取案件记录或执行词项 BM25 检索；精确命中优先，分页冻结首次结果。
    # 输入：arguments：当前函数或工具操作的入参集合。
    #       size：每页最多返回的记忆记录条数；None 时读取 memory_entries_per_page 配置。
    # 返回：records 结果页、可选案件信息和 next_page_token；无匹配返回空列表，非法续页报合同错误。
    def read_memory(self, arguments, size=None):
        import base64
        import json

        from apt_agent.context import model_view
        from env.tools.registry import restore_page_arguments

        size = (
            agent_defaults()["tool_limits"]["read_memory"]["memory_entries_per_page"]
            if size is None
            else size
        )
        arguments = restore_page_arguments(arguments)
        identity = digest(
            {
                "run": self.run_id,
                "state": digest(
                    [
                        self.cases,
                        self.notes,
                        self.tasks,
                        self.alerts,
                        sorted(self.evidence),
                        sorted(self.anomalies),
                    ]
                ),
                "args": {k: v for k, v in arguments.items() if k != "page_token"},
                "retrieval": self.retrieval,
            }
        )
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
                return self._memory_page(identity, offset, size)
            except (ValueError, KeyError, TypeError):
                raise PublicValidationError(
                    "invalid_memory_page_token: use next_page_token from the previous result"
                ) from None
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
            case = self._case(cid)
            rows = (
                [
                    {"kind": "note", **n}
                    for n in self.notes.values()
                    if n["case_id"] == cid
                ]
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

            # 用途：对检索文本进行小写化和词项切分，供 BM25 词频与查询命中计算。
            # 输入：text：待解析、切分或生成摘要的文本。
            # 返回：re.findall('[a-z0-9_./:@-]+|[\\u4e00-\\u9fff]', text.casefold())。
            def terms(text):
                return re.findall(r"[a-z0-9_./:@-]+|[\u4e00-\u9fff]", text.casefold())

            documents = []
            for kind in ("cases", "notes", "tasks", "alerts", "evidence", "anomalies"):
                for key, value in getattr(self, kind).items():
                    if (
                        arguments.get("case_id")
                        and value.get("case_id") != arguments["case_id"]
                        and key not in self.case_record_ids(arguments["case_id"])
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
                    text = json.dumps(
                        model_view(value), ensure_ascii=False, sort_keys=True
                    )
                    documents.append((key, kind, value, text, Counter(terms(text))))
            frequencies = Counter(token for *_, counts in documents for token in counts)
            average = sum(sum(d[-1].values()) for d in documents) / max(
                1, len(documents)
            )
            k1, b = self.retrieval["bm25_k1"], self.retrieval["bm25_b"]
            ranked = []
            for key, kind, value, text, counts in documents:
                score = 0.0
                for token in set(terms(query)):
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
                                + k1
                                * (1 - b + b * sum(counts.values()) / max(average, 1))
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
        return self._memory_page(identity, offset, size)

    # 用途：从已经冻结的记忆查询行中切出一页，记录合法续页偏移并返回下一页令牌。
    # 输入：identity：本阶段身份与上游依赖身份。
    #       offset：底层分页容量或页起点；不是模型自由填写的控制字段。
    #       size：本次读取／处理的数量限制；其具体单位由当前函数定义。
    # 返回：records 当前页、可选案件头信息和 next_page_token；同时登记允许续接的偏移。
    def _memory_page(self, identity, offset, size):
        import base64
        import json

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

    # 输入：本轮工作集和对应记忆读取操作；返回冻结页，续页走同一个 read_memory 接口。
    # 只用于 Context 已选定的记录；原持久记录不裁剪，页大小不参与查询身份。
    def record_display(self, receipt: dict) -> None:
        if self.queries and receipt["limit"] is not None:
            self.queries[-1].update(display_limit=receipt["limit"], display_page=receipt["page"])
        self.presented_pages.update(receipt["pages"])
        self.presented_records.update(receipt["records"])
        for key, members in receipt["records"].items():
            coverage = self.presented_members.setdefault(key, {})
            for field, values in members.items():
                coverage[field] = sorted(set(coverage.get(field, ())).union(values))

    def page_records(self, arguments, rows, size):
        identity = digest([self.run_id, arguments, rows])
        self.query_pages.setdefault(
            identity,
            {
                "arguments": copy.deepcopy(arguments),
                "rows": copy.deepcopy(rows),
                "result": {},
            },
        )
        return self._memory_page(identity, 0, size)

    # 输入：已返回的记忆结果和条数上限；返回同一冻结查询的较小页面，不重新搜索。
    def present_result(self, result, size):
        shown = copy.deepcopy(result)
        page = shown["page"]
        sliced = self._memory_page(page["query_id"], max(0, page["start"] - 1), size)
        shown["page"] = sliced.pop("page")
        shown["page"]["next_page_token"] = sliced.pop("next_page_token", None)
        shown["payload"] = sliced
        return shown

    # 输入：case_id：现有调查案件标识。
    #       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 focus, version。
    def set_focus(self, case_id, now):
        """工具执行后更新调查焦点；实际变更才推进版本并发布投影。"""
        self._case(case_id)
        if self.focus != case_id:
            self.focus = case_id
            self.version += 1
            self._publish_views("focus", now)

    # 输入：任务 ID 与公开时间；成功读取后记录 Agent 的选择，不替 Agent 执行任务。
    def select_task(self, task_id, now):
        task = self.tasks[task_id]
        case = self._case(task["case_id"])
        if case.get("current_task_id") != task_id:
            case["current_task_id"] = task_id
            self.version += 1
            self._publish_views("select_task", now)

    # 用途：返回当前组件实际公开的能力元数据，供装配和上下文目录使用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：trigger_limits 配置，供运行身份和恢复核对。
    def capabilities(self):
        return {"trigger_limits": self.trigger_limits}

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：可恢复记忆字典；展示记录集合转为排序列表，触发索引保存为原始记录。
    def snapshot(self):
        return {
            **copy.deepcopy(
                {
                    k: v
                    for k, v in vars(self).items()
                    if k not in {"_trigger_index", "presented_records"}
                }
            ),
            "presented_records": sorted(self.presented_records),
            "trigger_records": copy.deepcopy(self._trigger_index.records),
        }

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 presented_records, _trigger_index。
    def restore(self, data):
        if data["run_id"] != self.run_id or data["partition"] != self.partition:
            raise ValueError("cross-run memory restore")
        if "investigation_records" not in data:
            raise ValueError("historical memory checkpoint is read-only")
        if set(data) != (set(vars(self)) - {"_trigger_index"}) | {"trigger_records"}:
            raise ValueError("memory snapshot fields differ from the current contract")
        views = rebuild_views(data["investigation_records"])
        if any(views[name] != data[name] for name in views):
            raise ValueError("memory projection differs from investigation records")
        self.__dict__.update(
            copy.deepcopy({k: v for k, v in data.items() if k != "trigger_records"})
        )
        self.presented_records = set(data.get("presented_records", []))
        self._trigger_index = TriggerIndex(data.get("trigger_records", {}))

    # 用途：保存模型原提议、补全动作、反馈、卡片引用和记忆变化，构成下一轮连续历史。
    # 输入：decision：已解析的动作信封或当前待校验的模型决策。
    #       result：本次工具／模型／阶段的实际返回值。
    #       context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    #       visible_until：当前允许公开数据的 UTC 纳秒上界，右端不含。
    #       requested：模型原始提议或服务响应，不应在补全时原地改写；默认 None。
    #       result_ref：已保存原始工具反馈的内容引用；默认 None。
    #       memory_changes：本次事务实际修改的记忆记录摘要；默认 None。
    # 返回：无返回值；追加 queries 并增加记忆版本，不自动推断调查结论。
    # 状态：更新实例字段 version。
    def record_query(
        self,
        decision,
        result,
        context,
        visible_until,
        requested=None,
        result_ref=None,
        memory_changes=None,
    ):
        self.version += 1
        action = (requested or {}).get("action") or {}
        if not isinstance(action, dict):
            action = {}
        self.queries.append(
            {
                "decision_id": decision.decision_id if decision else None,
                "call_id": result.call_id if result else None,
                "case_id": (
                    decision.focus_case_id if decision else context.get("focus_case_id")
                ),
                "tool": action.get("tool_name")
                or (result.tool_name if result else None),
                "status": result.status if result else None,
                "arguments": action.get(
                    "arguments", decision.action.arguments if decision else {}
                ),
                "requested_decision": requested,
                "result_ref": result_ref,
                "memory_changes": memory_changes or [],
                "resolved_action": (decision.action.model_dump() if decision else None),
                "error": result.error if result else None,
                "feedback": result.feedback if result else None,
                "card_refs": (
                    (
                        result.evidence_card_ids
                        + result.anomaly_card_ids
                        + [
                            c[k]
                            for c in result.payload.get("records", [])
                            for k in ("record_id",)
                            if k in c
                        ]
                    )
                    if result
                    else []
                ),
                "page": result.page if result else None,
                "visible_until_exclusive": visible_until,
            }
        )

    # ── 观察接入：收录环境已产生的不可变证据与异常卡片 ──

    # 用途：接收环境已产生的不可变证据与异常卡片，新增观察才更新记忆版本。
    # 输入：env：实现 Environment 合同的当前调查环境。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 version。
    def ingest(self, env):
        changed = False
        for kind in ("evidence", "anomalies"):
            store = getattr(self, kind)
            for key, card in getattr(env, kind).items():
                if key in store:
                    if store[key] != card.model_dump():
                        raise ValueError("immutable observation identity changed")
                    continue
                changed = True
                store[key] = card.model_dump()
        if changed:
            self.version += 1
            self._publish_views("observation", env.visible_until)

    # 用途：读取现有案件；不存在时抛出可反馈给模型的合同错误。
    # 输入：case_id：现有调查案件标识。
    # 返回：现有案件对象本身；调用者修改会作用于控制器状态。
    def _case(self, case_id):
        if case_id not in self.cases:
            raise ContractError("unknown_case")
        return self.cases[case_id]

    # ── 证据与结论：卡片是观察，假设状态是模型解释 ──

    # 用途：校验记忆操作引用的卡片已被观察且具备展示或上下文引用资格。
    # 输入：op：一个由校验层生成的内部记忆操作。
    #       context_ids：本轮实际允许引用的记录与成员标识集合。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def _refs(self, op, context_ids):
        if not set(op.evidence_refs) <= set(self.evidence) or not set(
            op.anomaly_refs
        ) <= set(self.anomalies):
            raise ContractError("unobserved_evidence_or_anomaly")
        validate_references(
            set(op.evidence_refs) | set(op.anomaly_refs),
            set(context_ids) | self.presented_records,
            field=f"memory_ops.{op.op}.references",
            addressable=set(self.evidence) | set(self.anomalies),
        )

    # 用途：在独立记忆副本上执行同一事务校验，不修改当前正式记忆。
    # 输入：operations：按顺序原子提交的内部记忆操作。
    #       env：实现 Environment 合同的当前调查环境。
    #       context_ids：本轮实际允许引用的记录与成员标识集合。
    #       decision_id：由执行层生成的决策标识，用于事务幂等及轨迹关联。
    # 返回：事务成功后的独立 MemoryController；失败抛出与正式执行相同的合同错误。
    def preview(self, operations, env, context_ids, decision_id):
        """构造隔离的事务后视图；其他存储实现可使用数据库事务/版本视图。"""
        projected = type(self)(
            self.run_id,
            self.partition,
            trigger_limits=self.trigger_limits,
            retrieval=self.retrieval,
        )
        projected.restore(self.snapshot())
        projected.transaction(operations, env, context_ids, decision_id)
        return projected

    # 用途：按决策身份幂等提交整组记忆操作；任一操作失败则恢复事务前快照。
    # 输入：operations：按顺序原子提交的内部记忆操作。
    #       env：实现 Environment 合同的当前调查环境。
    #       context_ids：本轮实际允许引用的记录与成员标识集合。
    #       decision_id：由执行层生成的决策标识，用于事务幂等及轨迹关联。
    #       decision_index：当前轨迹中的决策位置，供训练快照定位；默认 None。
    # 返回：None。
    # 状态：更新实例字段 version。
    def transaction(
        self,
        operations,
        env,
        context_ids,
        decision_id,
        decision_index=None,
    ):
        if not operations:
            return
        operation_hash = digest([op.model_dump() for op in operations])
        if decision_id in self.committed_decisions:
            if self.committed_decisions[decision_id] != operation_hash:
                raise ContractError(
                    "decision_id_reused_with_different_memory_operations"
                )
            return
        before = self.snapshot()
        try:
            for index, op in enumerate(operations):
                try:
                    self._refs(op, context_ids)
                    self._apply(op, env)
                except (ContractError, PublicValidationError) as exc:
                    raise PublicValidationError(
                        f"updates[{index}]: {exc}" if len(operations) > 1 else str(exc)
                    ) from exc
                self.version += 1
                self.history.append(
                    {
                        "version": self.version,
                        "decision_id": decision_id,
                        "operation": op.model_dump(),
                        "state_hash": digest(
                            {
                                "cases": self.cases,
                                "notes": self.notes,
                                "tasks": self.tasks,
                                "alerts": self.alerts,
                            }
                        ),
                    }
                )
            self._trigger_index.synchronize(
                list(subscriptions(self.alerts, self.tasks)),
                env.visible_until,
                self.trigger_limits,
                env.observed_nodes,
            )
            self._publish_views(decision_id, env.visible_until)
            self.committed_decisions[decision_id] = operation_hash
            if operations:
                self.provisional_snapshots.append(
                    {
                        "rollout_id": self.run_id,
                        "decision_index": (
                            env.decisions - 1
                            if decision_index is None
                            else decision_index
                        ),
                        "decision_id": decision_id,
                        "call_id": f"CALL-{env.calls+1:06}",
                        "event_time": env.visible_until,
                        "predicted_incidents": [
                            sorted(c["provisional_malicious_nodes"])
                            for c in self.cases.values()
                            if c["status"] not in TERMINAL_CASE_STATUSES
                            and c["provisional_malicious_nodes"]
                        ],
                        "evidence_refs_by_case": {
                            k: sorted(
                                {
                                    source["record_id"]
                                    for n in self.notes.values()
                                    if n["case_id"] == k
                                    for source in n["sources"]
                                    if source["record_id"] in self.evidence
                                }
                            )
                            for k in self.cases
                        },
                        "anomaly_refs_by_case": {
                            k: [
                                ref for ref in c["source_refs"] if ref in self.anomalies
                            ]
                            for k, c in self.cases.items()
                        },
                        "state_hash": digest(self.cases),
                    }
                )
        except Exception:
            self.restore(before)
            raise

    # 用途：把一个内部记忆操作交给公共记忆工具实现，控制器保留事务边界。
    # 输入：op：一个由校验层生成的内部记忆操作。
    #       env：实现 Environment 合同的当前调查环境。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def _apply(self, op, env):
        from apt_agent.memory.public import apply_public

        apply_public(self, op, env)

    # 用途：验证已观察实体和来源卡片后建立案件，推导事件起点并设置焦点。
    # 输入：env：实现 Environment 合同的当前调查环境。
    #       a：当前函数或工具操作的入参集合。
    #       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
    #       evidence：证据／异常记录或其引用集合；不表示真实攻击标签。
    #       anomalies：证据／异常记录或其引用集合；不表示真实攻击标签。
    #       cid：现有调查案件标识。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 focus。
    def _open_case(self, env, a, now, evidence, anomalies, cid):
        if (
            cid in self.cases
            or not a["seed_entities"]
            or not set(a["seed_entities"]) <= env.observed_nodes
        ):
            raise ContractError("invalid_case_seeds")
        if not (evidence or anomalies):
            raise ContractError("case_requires_source")
        cards = [
            self.evidence.get(ref, self.anomalies.get(ref))
            for ref in evidence | anomalies
        ]
        self.cases[cid] = {
            **a,
            "status": "open",
            "version": 1,
            "source_refs": sorted(evidence | anomalies),
            "provisional_malicious_nodes": [],
            "opened_at": now,
            "event_time_start": min(
                [c["event_time_min"] for c in cards if c["event_time_min"] is not None]
                or [now]
            ),
            "last_review": now,
        }
        self.focus = cid

    # 用途：匹配新公开事件与时间订阅，把命中等待任务置为 ready，并更新案件复查状态。
    # 输入：env：实现 Environment 合同的当前调查环境。
    # 返回：按 case_id 分组的实际触发命中；同时发布变更版本，不生成恶意结论。
    # 状态：更新实例字段 _trigger_index, version。
    def wake(self, env):
        """仅匹配新释放窗口；命中为复查线索，不生成恶意判断。"""
        result = env.match_triggers(self._trigger_index.records)
        self._trigger_index = TriggerIndex(result["records"])
        matches = result["matches"]
        for cid, hits in matches.items():
            for hit in hits:
                owner = result["records"][hit["trigger_id"]]["owner"]
                if owner.startswith("task:"):
                    task = self.tasks[owner.removeprefix("task:")]
                    task["state"] = "ready"
                    task.setdefault("wake_matches", []).append(copy.deepcopy(hit))
                    task.pop("wake", None)
                    task.pop("waiting_since", None)
            self.cases[cid].update(
                status="ready_for_review",
                wake_reasons=sorted({h["wake_reason"] for h in hits}),
                wake_matches=hits,
            )
            self.version += 1
        self._publish_views("trigger", env.visible_until)
        return matches

    # 用途：返回当前仍有效的告警副本，撤回告警只保留在历史中。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：status=active 的告警深拷贝列表。
    def active_alerts(self):
        return [
            copy.deepcopy(a) for a in self.alerts.values() if a["status"] == "active"
        ]

    # 用途：将当前案件、笔记、任务和告警的变化追加为可校验的版本记录。
    # 输入：source：来源对象／源实体与目标实体，具体结构由调用点决定。
    #       event_time：事件时间或版本记录关联的数据时间，UTC 整数纳秒。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def _publish_views(self, source, event_time):
        append_versions(
            self.investigation_records, self, source=source, event_time=event_time
        )
