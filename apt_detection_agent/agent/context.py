"""上下文视图：组合检索记录、保护必要依据并控制输入预算。"""

from __future__ import annotations

import copy
from functools import cache

from apt_detection_agent.agent.interface import Formatter
from apt_detection_agent.agent.memory.records import model_view
from apt_detection_agent.agent.memory.retrieval import Scheduler, current_task
from apt_detection_agent.environment.tools.interface import model_schema
from apt_detection_agent.environment.tools.registry import model_tools
from apt_detection_agent.utils.configuration import agent_defaults, resource_root
from apt_detection_agent.utils.storage import canonical, digest


class ContextBudgetExceeded(ValueError):
    """必需上下文超过预算；与实现错误分开处理。"""


class JSONFormatter:
    """将模型可见调查视图、工具目录和系统提示组织为聊天消息。"""

    def format(self, context: dict, tools: list[dict], system: str) -> list[dict]:
        """投影模型字段并消除重复正文，保留可回溯的记录身份。"""
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": canonical(
                    {
                        "context": deduplicate_records(
                            model_view(reuse_memory_hits(context))
                        ),
                        "tools": tools,
                    }
                ),
            },
        ]


class ContextBuilder:
    """选择调查工作集、组装上下文并控制实际序列化输入预算。"""

    def __init__(
        self,
        token_budget=None,
        token_counter=None,
        message_counter=None,
        model_context=None,
        scheduler=None,
        formatter: Formatter | None = None,
        disable_memory=False,
        disable_detector=False,
        disable_history=False,
        disable_compaction=False,
    ):
        """绑定调度、格式化和真实 token 计数接口，配置独立消融选项。"""
        self.disable_memory = disable_memory
        self.disable_detector = disable_detector
        self.disable_history = disable_history
        self.disable_compaction = disable_compaction
        if token_budget is None:
            limits = agent_defaults()["context"]
            token_budget = (
                limits["context_window_tokens"]
                - limits["max_output_tokens"]
                - limits["safety_margin_tokens"]
            )
        self.scheduler = scheduler or Scheduler()
        self.formatter = formatter or JSONFormatter()
        if type(token_budget) is not int or token_budget <= 0:
            raise ValueError("context token budget must be a positive integer")
        self.token_budget = token_budget
        self.model_context = model_context or {
            "count_method": "utf8_bytes_fixture_only"
        }
        self.message_counter = message_counter
        self.count = token_counter or (lambda text: len(text.encode("utf-8")))

    def build(
        self,
        observation,
        memory,
        registry,
        *,
        result_presenter=None,
        allow_paging=False,
        page_limit=None,
        omit_history=False,
    ):
        # 1. 先选择消融视图与实际工具集合；不能只在提示词中隐藏工具。
        """依次选择工具、调查内容、历史及分页；只有完整输入满足预算才返回展示回执。"""
        persisted_memory = memory
        original_observation = observation
        observation = copy.deepcopy(observation)
        latest_query = memory.queries[-1] if memory.queries else None
        if page_limit is None and latest_query:
            page_limit = latest_query.get("display_limit")
        if page_limit is not None and observation.get("last_result") and latest_query:
            action = latest_query.get("resolved_action") or {
                "tool_name": latest_query["tool"],
                "arguments": latest_query["arguments"],
            }
            if observation["last_result"].get("status") == "ok":
                if action["tool_name"] == "read_memory":
                    observation["last_result"] = memory.present_result(
                        observation["last_result"], page_limit
                    )
                elif result_presenter:
                    observation["last_result"] = result_presenter(
                        observation["last_result"], action, page_limit
                    )
        if self.disable_memory:
            start = (observation.get("window") or {}).get(
                "window_start", observation["visible_until_exclusive"]
            )
            memory = memory.context_view(start)
        registry = registry.filtered(observation.get("available_tools", registry.specs))
        now = observation["visible_until_exclusive"]
        focus = self.scheduler.select(memory, now)
        all_tools = model_tools(registry)
        control = observation.get("loop_control", {})
        tools = model_tools(registry, bool(control.get("submission_required")))
        window = observation.get("window") or {}
        needs_detector = (
            bool(control and observation.get("catalog"))
            and not self.disable_detector
            and not control.get("submission_required")
            and not has_window_detector_result(memory.queries, window, now)
        )
        if needs_detector:
            tools = [t for t in tools if t["name"] == "query_detector"]

        # 2. 选择焦点案件与当前问题，接入最新工具返回的完整页。
        case = memory.cases.get(focus)
        cards = {}
        record_rows = copy.deepcopy(
            (observation.get("last_result") or {}).get("payload", {}).get("records", [])
        )
        for field in ("records",):
            for card in (
                (observation.get("last_result") or {}).get("payload", {}).get(field, [])
            ):
                key = next(
                    (
                        card[k]
                        for k in (
                            "record_id",
                            "note_id",
                            "task_id",
                            "alert_id",
                            "case_id",
                        )
                        if k in card
                    ),
                    None,
                )
                if key:
                    cards[key] = copy.deepcopy(card)

        task = current_task(memory, focus, now) if focus else None
        notes = [
            copy.deepcopy(n) for n in memory.notes.values() if n["case_id"] == focus
        ]
        if task and task.get("hypothesis_ids"):
            wanted = set(task["hypothesis_ids"])
            notes = [
                n
                for n in notes
                if n["kind"] == "finding"
                or n["note_id"] in wanted
                or n["note_id"] == task.get("completion_note_id")
            ]
        observation_view = {
            k: copy.deepcopy(observation[k])
            for k in (
                "window",
                "visible_until_exclusive",
                "done",
                "last_result",
                "loop_control",
            )
            if k in observation
        }
        last = observation_view.get("last_result")
        if last:
            for key in (
                "artifact_refs",
                "state_version_before",
                "state_version_after",
                "usage",
                "evidence_card_ids",
                "anomaly_card_ids",
            ):
                last.pop(key, None)
            if record_rows:
                last["payload"] = {
                    k: v for k, v in last.get("payload", {}).items() if k != "records"
                }
        if needs_detector:
            observation_view["loop_control"]["current_detector_query_required"] = True
        # 3. 公开环境与本轮调查内容分开；执行校验不依赖展示路径。
        body = {
            "environment": {
                "time_standard": "UTC; ranges are [start,end), end excluded",
                "history_start_ns": observation.get("history_start_ns"),
                "schema": observation.get("schema", {}),
                "detector_catalog": (
                    [] if self.disable_detector else observation.get("catalog", [])
                ),
                "detector_processing": (
                    {}
                    if self.disable_detector
                    else observation.get("detector_processing", {})
                ),
            },
            "investigation": {
                "observation": observation_view,
                "focus_case": (
                    {
                        k: copy.deepcopy(case[k])
                        for k in (
                            "case_id",
                            "question",
                            "status",
                            "event_time_start",
                            "source_refs",
                            "seed_entities",
                            "links",
                            "wake_matches",
                        )
                        if k in case
                    }
                    if case
                    else None
                ),
                "notes": notes,
                "current_task": copy.deepcopy(task),
                "records": record_rows,
            },
        }
        # 只使用本窗实际返回且已展示的成员；不把原始子图未读成员泄露给模型。
        navigation, queries = {}, []
        for query in memory.queries:
            if (
                query.get("visible_until_exclusive") != now
                or query.get("tool") != "query_detector"
            ):
                continue
            action = query.get("resolved_action") or {}
            args = action.get("arguments", query.get("arguments", {}))
            refs = [
                key
                for key in query.get("card_refs", [])
                if key in persisted_memory.presented_records or key in cards
            ]
            queries.append(
                {
                    "decision_id": query.get("decision_id"),
                    "detector_id": args.get("detector_id"),
                    "time_range": args.get("time_range"),
                    "status": query.get("status"),
                    "record_ids": refs,
                    "page": (
                        last.get("page")
                        if query is latest_query and last
                        else query.get("display_page", query.get("page"))
                    ),
                    "error": query.get("error"),
                }
            )
            for key in refs:
                shown = cards.get(key, persisted_memory.presented_members.get(key, {}))
                for member in set(shown.get("node_uuids", [])) | set(
                    shown.get("edge_ids", [])
                ):
                    navigation.setdefault(member, []).append(key)
        # 当前最新页尚未写入 presented_members，也参与精确重叠导航。
        for key, card in cards.items():
            for member in set(card.get("node_uuids", [])) | set(
                card.get("edge_ids", [])
            ):
                navigation.setdefault(member, []).append(key)
        shared = [
            {"shared_ref": key, "record_ids": sorted(set(refs))}
            for key, refs in navigation.items()
            if len(set(refs)) > 1
        ]
        if shared:
            body["investigation"]["related_leads"] = shared
        if queries and not self.disable_detector:
            body["investigation"]["detector_queries"] = queries
        alerts = [
            a
            for a in memory.alerts.values()
            if a["case_id"] == focus and a["status"] == "active"
        ]
        if alerts:
            body["investigation"]["alerts"] = [
                {k: a[k] for k in ("alert_id", "summary", "nodes") if k in a}
                for a in alerts
            ]
        # 旧结果不再伪装成新卡；按真实动作顺序恢复历史，并复用原工具产物。
        # 4. 已覆盖前缀用带来源哈希的摘要，未覆盖动作按真实顺序保留；最新结果不再重复复制。
        body["investigation"].update(
            history_view(memory, last, self.disable_history or omit_history)
        )
        body["investigation"]["open_questions"] = [
            {
                k: copy.deepcopy(t[k])
                for k in (
                    "task_id",
                    "case_id",
                    "question",
                    "state",
                    "wake",
                    "wake_matches",
                )
                if k in t
            }
            for t in memory.tasks.values()
            if t["state"] not in {"done", "cancelled"}
            and (not task or t["task_id"] != task["task_id"])
        ]
        body["investigation"]["cases"] = [
            {
                k: copy.deepcopy(c[k])
                for k in ("case_id", "question", "status", "priority")
            }
            for c in memory.cases.values()
            if not c["status"].startswith("closed_") and c["case_id"] != focus
        ]
        members = {n for c in cards.values() for n in c.get("node_uuids", [])}
        related = [
            {
                "case_id": c["case_id"],
                "question": c["question"],
                "shared_entities": sorted(members & set(c["seed_entities"])),
            }
            for c in memory.cases.values()
            if c["case_id"] != focus and members & set(c["seed_entities"])
        ]
        if related:
            body["investigation"]["related_cases"] = related
        if control.get("submission_required"):
            involved = {
                q.get("case_id")
                for q in memory.queries
                if q["visible_until_exclusive"] == now
            }
            body["investigation"]["notes"] = [
                copy.deepcopy(n)
                for n in memory.notes.values()
                if n["case_id"] in involved or n["case_id"] == focus
            ]
            body["investigation"]["alerts"] = [
                copy.deepcopy(a)
                for a in memory.alerts.values()
                if a["status"] == "active"
                and (a["case_id"] in involved or a["case_id"] == focus)
            ]
        if page_limit is not None:
            # 当前工作集分页仍由 read_memory 续接；不能把未展示目录静默裁掉。
            for field, arguments in (
                ("open_questions", {"operation": "tasks"}),
                ("cases", {"operation": "cases"}),
                ("notes", {"operation": "case", "case_id": focus}),
                ("alerts", {"operation": "case", "case_id": focus}),
            ):
                rows = body["investigation"].get(field, [])
                if len(rows) > page_limit:
                    if field in {"notes", "alerts"}:
                        # 提交时可能同时保留多个案件；各续页仍须严格属于自己的案件。
                        visible_rows, pages = [], []
                        remaining = page_limit
                        for case_id in dict.fromkeys(row["case_id"] for row in rows):
                            group = [row for row in rows if row["case_id"] == case_id]
                            size = min(remaining, len(group))
                            sliced = persisted_memory.page_records(
                                {"operation": "case", "case_id": case_id}, group, size
                            )
                            visible_rows.extend(sliced["records"])
                            pages.append(
                                {
                                    "case_id": case_id,
                                    **sliced["page"],
                                    "next_page_token": sliced.get("next_page_token"),
                                }
                            )
                            remaining -= size
                        body["investigation"][field] = visible_rows
                        body["investigation"].setdefault("memory_pages", {})[
                            field
                        ] = pages
                        continue
                    sliced = persisted_memory.page_records(arguments, rows, page_limit)
                    body["investigation"][field] = sliced["records"]
                    body["investigation"].setdefault("memory_pages", {})[field] = {
                        **sliced["page"],
                        "next_page_token": sliced.get("next_page_token"),
                    }
        system = (
            load_prompt("system")
            + "\nDecision schema: "
            + canonical(compact_schema(model_schema(tools, prompt_view=True)))
        )

        # 超预算交回 Agent 压缩连续历史；不能先静默删除证据正文。
        pending_pages = page_coverage(body, persisted_memory.presented_pages)
        messages = self.formatter.format(body, tools, system)
        actual = (
            self.message_counter(messages)
            if self.message_counter
            else self.count(canonical(messages))
        )
        if actual > self.token_budget:
            if allow_paging and result_presenter and page_limit != 1:
                current = page_limit or max(
                    [
                        len(cards),
                        len(notes),
                        len(body["investigation"]["open_questions"]),
                        len(body["investigation"].get("cases", [])),
                        len(body["investigation"].get("alerts", [])),
                        *[
                            len(c.get("observation", {}).get("events", []))
                            for c in cards.values()
                            if isinstance(c.get("observation"), dict)
                        ],
                        2,
                    ]
                )
                return self.build(
                    original_observation,
                    persisted_memory,
                    registry,
                    result_presenter=result_presenter,
                    allow_paging=True,
                    page_limit=max(1, current // 2),
                    omit_history=omit_history,
                )
            raise ContextBudgetExceeded(
                "current investigation state and complete result page exceed input budget; reduce configured tool page size"
            )
        included = set(cards)
        for card in cards.values():
            if card:
                included.update(card.get("node_uuids", []))
                included.update(card.get("edge_ids", []))
        if focus:
            included.add(focus)
        # 展示覆盖累积保存，后续裁剪不使已读取记录失去引用资格。
        # 6. 只有能放进本轮输入的卡片才登记展示覆盖，随后生成供执行层校验的引用集合。
        displayed = {
            key: {field: card.get(field, []) for field in ("node_uuids", "edge_ids")}
            for key, card in cards.items()
            if card.get("kind") in {"evidence", "anomaly"} and "snippet" not in card
        }
        context = {
            "available_tool_names": sorted(t["name"] for t in tools),
            "current_detector_query_required": needs_detector,
            "decision_schema": model_schema(tools),
            "memory_decision_schema": model_schema(
                [
                    t
                    for t in all_tools
                    if t["name"] in {"update_investigation", "manage_alert"}
                ]
            ),
            "memory_version": memory.version,
            "visible_until_exclusive": now,
            "window": copy.deepcopy(window),
            "focus_case_id": focus,
            "included_record_ids": sorted(included),
            "body": body,
            "messages": messages,
            "serialized_token_count": actual,
            "token_budget": self.token_budget,
            "model_context": self.model_context,
        }
        context["display_receipt"] = {
            "pages": pending_pages,
            "records": displayed,
            "limit": page_limit,
            "page": (last or {}).get("page", {}),
        }
        context["read_record_ids"] = sorted(memory.presented_records.union(displayed))
        context["tool_limits"] = observation.get("tool_limits", {})
        context["resolution_state"] = {
            "cases": {
                k: {"event_time_start": c["event_time_start"]}
                for k, c in memory.cases.items()
            },
            "notes": {k: {"case_id": n["case_id"]} for k, n in memory.notes.items()},
            "tasks": {k: {"case_id": n["case_id"]} for k, n in memory.tasks.items()},
            "alerts": {k: {"case_id": n["case_id"]} for k, n in memory.alerts.items()},
            "evidence": {
                k: {
                    "event_time_min": c["event_time_min"],
                    "event_time_max": c["event_time_max"],
                }
                for k, c in memory.evidence.items()
            },
            "anomalies": {
                k: {
                    "event_time_min": c["event_time_min"],
                    "event_time_max": c["event_time_max"],
                }
                for k, c in memory.anomalies.items()
            },
        }
        context["context_hash"] = digest(context)
        return context

    def build_compaction(self, observation, memory, registry, *, result_presenter=None):
        """为尚未摘要的连续历史前缀组装有界输入，保留最新动作供正常决策。"""
        source = memory
        if self.disable_memory:
            start = (observation.get("window") or {}).get(
                "window_start", observation["visible_until_exclusive"]
            )
            source = memory.context_view(start)
        offset = len(memory.queries) - len(source.queries)
        covered = source.summaries.get("history", {}).get("count", 0)
        end = len(source.queries) - 1
        if end <= covered:
            return None
        try:
            retained = self.build(
                observation,
                memory,
                registry,
                result_presenter=result_presenter,
                allow_paging=True,
                omit_history=True,
            )["body"]
        except ContextBudgetExceeded:
            return None
        retained["investigation"].pop("history", None)
        retained["investigation"].pop("history_summary", None)
        actions = history_view(source, None, False)["history"][:-1]
        count = len(actions)
        while count:
            context = self._compaction_input(
                {
                    "previous_summary": source.summaries.get("history", {}).get(
                        "text", ""
                    ),
                    "actions": actions[:count],
                    "retained_context": retained,
                }
            )
            if context["serialized_token_count"] <= self.token_budget:
                return context, offset + covered + count, offset
            count //= 2
        return None

    def compaction_retry(self, context, error):
        """使用恢复模板的重试部分反馈单次摘要格式错误。"""
        _, _, retry = load_prompt("history_compaction").partition("--- RETRY ---")
        return self._compaction_input(
            context["body"], retry.replace("{{error}}", error).strip()
        )

    def _compaction_input(self, body, feedback=None):
        """使用同一分词计数器和生成预算格式化摘要请求。"""
        system, _, _ = load_prompt("history_compaction").partition("--- RETRY ---")
        messages = self.formatter.format(body, [], system.strip())
        if feedback:
            messages.append({"role": "user", "content": feedback})
        actual = (
            self.message_counter(messages)
            if self.message_counter
            else self.count(canonical(messages))
        )
        context = {
            "purpose": "history_compaction",
            "decision_schema": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            },
            "body": body,
            "messages": messages,
            "serialized_token_count": actual,
            "token_budget": self.token_budget,
            "max_output_tokens": self.model_context.get(
                "max_output_tokens", agent_defaults()["context"]["max_output_tokens"]
            ),
        }
        context["context_hash"] = digest(context)
        return context


@cache
def load_prompt(name):
    """从版本控制的文本模板读取提示词，安装后也不依赖当前目录。"""
    return (
        (resource_root() / "apt_detection_agent/prompts" / f"{name}.txt")
        .read_text()
        .rstrip("\n")
    )


def has_window_detector_result(
    queries: list[dict], window: dict, visible_until: int
) -> bool:
    """检查当前窗口是否已有成功的首次检测器查询。"""
    interval = {"start": window.get("window_start"), "end": window.get("window_end")}
    for query in reversed(queries):
        if query.get("visible_until_exclusive") != visible_until:
            continue
        if query.get("tool") != "query_detector" or query.get("status") != "ok":
            continue
        arguments = (query.get("resolved_action") or {}).get(
            "arguments", query.get("arguments", {})
        )
        if not arguments.get("page_token") and arguments.get("time_range") == interval:
            return True
    return False


def history_view(memory, last, disabled):
    """验证摘要来源并按真实动作顺序保留未覆盖历史，最新结果不重复放入正文。"""
    summary = None if disabled else memory.summaries.get("history")
    covered = summary["count"] if summary else 0
    if summary and digest(memory.queries[:covered]) != summary["source_hash"]:
        raise ValueError("history summary source mismatch")
    history = []
    for index, query in enumerate(
        [] if disabled else memory.queries[covered:], covered
    ):
        item = {
            k: copy.deepcopy(query.get(k))
            for k in (
                "decision_id",
                "case_id",
                "tool",
                "arguments",
                "status",
                "error",
                "feedback",
                "card_refs",
                "page",
                "visible_until_exclusive",
                "memory_changes",
            )
            if query.get(k) is not None
        }
        item["decision_summary"] = (query.get("requested_decision") or {}).get(
            "decision_summary"
        )
        if index == len(memory.queries) - 1 and last:
            item["page"] = copy.deepcopy(last.get("page", {}))
        elif query.get("display_page"):
            item["page"] = copy.deepcopy(query["display_page"])
        item["result_location"] = (
            "latest observation"
            if index == len(memory.queries) - 1
            else "saved record IDs"
        )
        history.append(item)
    result = {"history": history}
    if summary and summary["text"]:
        result["history_summary"] = {
            k: summary[k] for k in ("text", "first_decision_id", "last_decision_id")
        }
    return result


def page_coverage(body, presented_pages):
    """为当前展示页补充累计已读和未读范围，返回待提交的覆盖回执。"""
    pending_pages = {}

    def visit(value):
        """合并当前查询的展示区间并递归处理嵌套分页。"""
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if (
                "query_id" in value
                and "total" in value
                and "start" in value
                and "end" in value
            ):
                identity = value["query_id"]
                intervals = copy.deepcopy(presented_pages.get(identity, []))
                if value["start"] and value["end"] >= value["start"]:
                    intervals.append([value["start"], value["end"]])
                merged = []
                for first, last in sorted(intervals):
                    if merged and first <= merged[-1][1] + 1:
                        merged[-1][1] = max(merged[-1][1], last)
                    else:
                        merged.append([first, last])
                missing, start = [], 1
                for first, last in merged:
                    if first > start:
                        missing.append([start, first - 1])
                    start = last + 1
                if start <= value["total"]:
                    missing.append([start, value["total"]])
                value["displayed_ranges"] = merged
                value["undisplayed_ranges"] = missing
                pending_pages[identity] = merged
            for item in list(value.values()):
                visit(item)

    visit(body)
    return pending_pages


def reuse_memory_hits(context):
    """完整正文已在本轮时，命中保留 ID；不生成位置路径引用。"""
    body = copy.deepcopy(context)
    known = set()
    investigation = body.get("investigation", {})
    for field in ("notes", "current_task"):
        values = investigation.get(field) or []
        for item in values if isinstance(values, list) else [values]:
            identity = item.get("note_id", item.get("task_id"))
            if identity:
                known.add((identity, digest(item)))

    def visit(value):
        """已完整展示的调查记录只保留命中身份，避免再复制搜索片段。"""
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if (value.get("record_id"), value.get("content_hash")) in known:
                value.pop("snippet", None)
            for item in value.values():
                visit(item)

    visit(body)
    return body


def deduplicate_records(value):
    """不同版本分别保留；重复位置只保留记录 ID，实体直接展示属性。"""
    seen = set()

    def project(item):
        """递归保留首份相同内容，后续重复项仅呈现其标识。"""
        if isinstance(item, list):
            return [project(row) for row in item]
        if not isinstance(item, dict):
            return item
        identity = next(
            (
                key
                for key in (
                    "record_id",
                    "note_id",
                    "task_id",
                    "alert_id",
                    "event_id",
                    "node_uuid",
                )
                if isinstance(item.get(key), str)
            ),
            None,
        )
        if identity and len(item) > 1:
            signature = digest(
                {
                    k: v
                    for k, v in item.items()
                    if not (k == "kind" and identity in {"task_id", "alert_id"})
                }
            )
            if signature in seen:
                return {identity: item[identity]}
            seen.add(signature)
        return {key: project(row) for key, row in item.items()}

    return project(value)


def compact_schema(value):
    """去掉 schema 自动生成的展示标题；保留类型、说明和所有校验约束。"""
    if isinstance(value, dict):
        return {
            k: (
                {name: compact_schema(schema) for name, schema in v.items()}
                if k in ("properties", "$defs")
                else compact_schema(v)
            )
            for k, v in value.items()
            if k != "title"
        }
    if isinstance(value, list):
        return [compact_schema(v) for v in value]
    return value
