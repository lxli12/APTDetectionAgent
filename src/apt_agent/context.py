"""上下文视图：组合检索记录、保护必要依据并控制输入预算。"""

# 模块关系：观察与持久记忆 → 案件／任务选择 → 最新完整工具页与连续历史 → 去重与消息序列化 → token 预算校验；超限交回 Agent 压缩，原证据不覆盖。

from __future__ import annotations

import copy
from datetime import datetime, timezone


from apt_agent.interfaces import Formatter
from apt_agent.memory.retrieval import Scheduler
from env.schemas import model_schema
from env.tools.registry import model_tools
from env.event_store import hydrate
from storage import agent_defaults, canonical, digest, resource_root


# 输入：value：待转换、校验或计算的输入值。
# 返回：模型展示用的递归副本；保留语义字段，将纳秒时间转为 UTC 文本，隐藏内部哈希和审计字段。
def model_view(value):
    """只投影模型所需语义字段；原记录与执行审计不改写。"""
    if isinstance(value, list):
        return [model_view(item) for item in value]
    if not isinstance(value, dict):
        return value
    hidden = {
        "content_hash",
        "raw_refs",
        "source_row_key",
        "query_id",
        "artifact_hash",
        "query_hash",
        "produced_by_call_id",
        "state_version_before",
        "state_version_after",
        "requested_action",
    }
    result = {
        key: model_view(item)
        for key, item in value.items()
        if key not in hidden and item is not None
    }
    # 只转换有时间语义的字段；持久原文和Validator内部仍用整数纳秒。
    time_fields = {
        "event_ns",
        "event_time_min",
        "event_time_max",
        "visible_until_exclusive",
        "window_start",
        "window_end",
        "event_time_start",
        "opened_at",
        "last_review",
        "updated_at",
        "emitted_at",
        "first_seen",
        "last_seen",
        "start_ns",
        "end_ns",
        "history_start_ns",
    }
    for key in time_fields & result.keys():
        if type(result[key]) is int:
            seconds, nanos = divmod(result[key], 10**9)
            result[key] = (
                datetime.fromtimestamp(seconds, timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%S"
                )
                + (f".{nanos:09d}" if nanos else "")
                + "Z"
            )
    for old, new in {
        "event_ns": "event_time",
        "history_start_ns": "history_start",
        "start_ns": "start",
        "end_ns": "end",
    }.items():
        if old in result:
            result[new] = result.pop(old)
    if "event_fields" in result:
        result["event_fields"] = {
            ({"edge_id": "event_id", "event_ns": "event_time"}).get(k, k): v
            for k, v in result["event_fields"].items()
        }
    if "event_fields" in result and "event_time" in result["event_fields"]:
        result["event_fields"][
            "event_time"
        ] = "UTC event time, up to nine fractional digits"
    if result.get("entities"):
        result.pop("node_uuids", None)
    if result.get("events"):
        result.pop("edge_ids", None)
    # read_records 的证据包装层与 observation 重复保存同一成员目录。
    # 模型已收到完整实体/事件行时，不再重复列出完全相同的成员 ID；
    # 原始卡、分页、引用资格和持久化记录保持不变。
    observation = value.get("observation")
    if isinstance(observation, dict):
        for ids, rows, identifier in (
            ("node_uuids", "entities", "node_uuid"),
            ("edge_ids", "events", "event_id"),
        ):
            members = value.get(ids)
            details = observation.get(rows)
            if (
                isinstance(members, list)
                and members == observation.get(ids)
                and isinstance(details, list)
                and set(members)
                == {row.get(identifier) for row in details if isinstance(row, dict)}
            ):
                result.pop(ids, None)
    if "page" in result:
        result["page"] = {
            k: v
            for k, v in result["page"].items()
            if k not in {"offset", "limit", "next_offset", "truncated"}
        }
        result["page"]["has_more"] = bool(
            value["page"].get("next_page_token")
            or value["page"].get("next_offset") is not None
        )
        if value["page"].get("truncated") and not result["page"]["has_more"]:
            result["page"]["incomplete"] = True
    return result


# 类型职责：只负责模型展示投影与去重；原始反馈及持久数据不改写。
class JSONFormatter:
    # 输入：上下文、实际工具合同和系统指令；输出：去重后的 system/user 消息。
    def format(self, context, tools, system):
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


# 输入：本轮上下文；输出副本，同版本检索命中保留 ID 而不重复片段。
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


# 输入：已投影的本轮数据；返回同身份同正文只出现一次的副本。
def deduplicate_records(value):
    """不同版本分别保留；重复位置只保留记录 ID，实体直接展示属性。"""
    seen = set()

    def project(item):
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
            signature = canonical(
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


# 输入：name：当前对象、资源或字段的名称。
# 返回：去掉末尾换行的版本控制提示词文本。
def load_prompt(name):
    """从版本控制的文本模板读取提示词，安装后也不依赖当前目录。"""
    return (resource_root() / "prompts" / f"{name}.txt").read_text().rstrip("\n")


# 类型职责：必需上下文超过预算；与实现错误分开处理。
class ContextBudgetExceeded(ValueError):
    """必需上下文超过预算；与实现错误分开处理。"""


# 输入：value：待转换、校验或计算的输入值。
# 返回：不含展示 title 的 schema 副本；字段类型、说明和校验约束保留。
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


# 类型职责：组装实际模型上下文并检查输入预算，维护压缩依赖和已展示成员覆盖。
class ContextBuilder:
    # 用途：初始化 ContextBuilder 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：token_budget：max_input_tokens 对应的本次模型输入 token 上限；默认 None。
    #       token_counter：计算文本或完整聊天消息 token 数的回调；默认 None。
    #       message_counter：计算文本或完整聊天消息 token 数的回调；默认 None。
    #       model_context：实际模型容量、计数方式与生成预算元数据；默认 None。
    #       scheduler：实际选择焦点案件／任务的调度器；默认 None。
    #       formatter：将上下文与工具合同转换为模型消息的实现；默认 None。
    #       disable_memory：关闭跨窗调查记忆的上下文使用与记忆工具入口；默认 False。
    #       disable_detector：关闭检测器工具及其上下文目录；默认 False。
    #       disable_history：不把连续动作历史和历史摘要放入模型上下文；默认 False。
    #       disable_compaction：禁止调用模型压缩历史，超预算时明确停止；默认 False。
    # 返回：None；依赖引用与初始状态保存在实例上。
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
        self.disable_memory = disable_memory
        self.disable_detector = disable_detector
        self.disable_history = disable_history
        self.disable_compaction = disable_compaction
        self.compaction_max_output_tokens = (model_context or {}).get(
            "compaction_max_output_tokens",
            agent_defaults()["context"]["compaction_max_output_tokens"],
        )
        if token_budget is None:
            limits = agent_defaults()["context"]
            token_budget = (
                limits["context_window_tokens"]
                - limits["max_output_tokens"]
                - limits["safety_margin_tokens"]
            )
        self.compaction_token_budget = (model_context or {}).get(
            "compaction_input_tokens", token_budget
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

    # 用途：按实际可用工具、焦点案件、完整最新页和连续历史组装本轮输入，并在调用模型前检查预算。
    # 输入：observation：环境当前公开观察，包含窗口、最新反馈及可用能力。
    #       memory：调查记忆控制器或其受限视图。
    #       registry：当前工具或检测器注册表。
    # 返回：上下文字典：messages 供模型，decision_schema／引用集合供校验；超预算或摘要失效抛 ContextBudgetExceeded。
    # 状态：保存本次压缩要保留的 retained_context，不以记忆版本变化触发重压。
    def build(
        self,
        observation,
        memory,
        registry,
        *,
        result_presenter=None,
        allow_paging=False,
        page_limit=None,
    ):
        # 1. 先选择消融视图与实际工具集合；不能只在提示词中隐藏工具。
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
            bool(control)
            and bool(observation.get("catalog"))
            and not self.disable_detector
            and not control.get("submission_required")
            and not any(
                q.get("tool") == "query_detector"
                and q.get("status") == "ok"
                and q.get("visible_until_exclusive") == now
                and not (q.get("resolved_action") or {})
                .get("arguments", q.get("arguments", {}))
                .get("page_token")
                and (q.get("resolved_action") or {})
                .get("arguments", q.get("arguments", {}))
                .get("time_range")
                == {
                    "start": window.get("window_start"),
                    "end": window.get("window_end"),
                }
                for q in memory.queries
            )
        )
        if needs_detector:
            tools = [t for t in tools if t["name"] == "query_detector"]
        registry.model_tools = tools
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
        from apt_agent.memory.retrieval import current_task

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
        summary = None if self.disable_history else memory.summaries.get("history")
        covered = summary["count"] if summary else 0
        if summary and digest(memory.queries[:covered]) != summary["source_hash"]:
            raise ValueError("history summary source mismatch")
        history = []
        for index, query in enumerate(
            [] if self.disable_history else memory.queries[covered:], covered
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
            if query.get("result_ref") and index < len(memory.queries) - 1:
                result = hydrate(self.artifact_root, {"$artifact": query["result_ref"]})
                if query.get("display_limit") and result.get("status") == "ok":
                    if query["tool"] == "read_memory":
                        result = persisted_memory.present_result(
                            result, query["display_limit"]
                        )
                    elif result_presenter:
                        result = result_presenter(
                            result,
                            query.get("resolved_action")
                            or {
                                "tool_name": query["tool"],
                                "arguments": query["arguments"],
                            },
                            query["display_limit"],
                        )
                item["result"] = result["payload"]
            else:
                item["result_location"] = (
                    "latest observation"
                    if index == len(memory.queries) - 1
                    else "saved record IDs"
                )
            history.append(item)
        body["investigation"]["history"] = history
        if summary and summary["text"]:
            body["investigation"]["history_summary"] = {
                k: summary[k] for k in ("text", "first_decision_id", "last_decision_id")
            }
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
            load_prompt("agent")
            + "\nDecision schema: "
            + canonical(compact_schema(model_schema(tools, prompt_view=True)))
        )

        # 用途：用当前 body、工具目录和系统指令生成候选消息。
        # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
        # 返回：system／user 消息列表；不调用模型。
        def messages():
            return self.formatter.format(body, tools, system)

        # 用途：对包含系统指令、工具 schema 和完整正文的候选消息计数。
        # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
        # 返回：本次候选消息的 token 数；夹具无分词器时使用注入计数器。
        def count():
            return (
                self.message_counter(messages())
                if self.message_counter
                else self.count(canonical(messages()))
            )

        # 超预算交回 Agent 压缩连续历史；不能先静默删除证据正文。
        self.retained_context = model_view(
            copy.deepcopy(
                {
                    k: v
                    for k, v in body["investigation"].items()
                    if k not in {"history", "history_summary"}
                }
            )
        )
        # 5. 对最终消息而非局部正文计数，已为有效输出和安全余量预留空间。
        pending_pages = {}

        # 输入：最终候选正文；按查询身份合并实际展示区间，不把未展示记录登记为已读。
        def page_coverage(value):
            if isinstance(value, list):
                for item in value:
                    page_coverage(item)
            elif isinstance(value, dict):
                if (
                    "query_id" in value
                    and "total" in value
                    and "start" in value
                    and "end" in value
                ):
                    identity = value["query_id"]
                    intervals = copy.deepcopy(
                        persisted_memory.presented_pages.get(identity, [])
                    )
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
                    page_coverage(item)

        body = copy.deepcopy(body)
        page_coverage(body)
        actual = count()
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
                )
            raise ContextBudgetExceeded(
                "current investigation state and complete result page exceed input budget; reduce configured tool page size"
            )
        if latest_query and page_limit is not None:
            latest_query["display_limit"] = page_limit
            latest_query["display_page"] = copy.deepcopy((last or {}).get("page", {}))
        persisted_memory.presented_pages.update(pending_pages)
        included = set(cards)
        for card in cards.values():
            if card:
                included.update(card.get("node_uuids", []))
                included.update(card.get("edge_ids", []))
        if focus:
            included.add(focus)
        # 展示覆盖累积保存，后续裁剪不使已读取记录失去引用资格。
        # 6. 只有能放进本轮输入的卡片才登记展示覆盖，随后生成供执行层校验的引用集合。
        persisted_memory.presented_records.update(
            key
            for key, card in cards.items()
            if card.get("kind") in {"evidence", "anomaly"} and "snippet" not in card
        )
        for key, card in cards.items():
            if card.get("kind") not in {"evidence", "anomaly"} or "snippet" in card:
                continue
            coverage = persisted_memory.presented_members.setdefault(
                key, {"node_uuids": [], "edge_ids": []}
            )
            for field in coverage:
                coverage[field] = sorted(
                    set(coverage[field]) | set(card.get(field, []))
                )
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
            "messages": messages(),
            "serialized_token_count": actual,
            "token_budget": self.token_budget,
            "model_context": self.model_context,
        }
        context["read_record_ids"] = sorted(memory.presented_records)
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
