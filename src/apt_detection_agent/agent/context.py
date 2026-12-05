"""上下文视图：组合检索记录、保护必要依据并控制输入预算。"""

from __future__ import annotations

import copy
import json
from functools import cache
from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, model_validator

from apt_detection_agent.agent.interface import Formatter
from apt_detection_agent.agent.model_adapter import chat_messages, tool_definitions
from apt_detection_agent.agent.memory.records import model_view
from apt_detection_agent.agent.memory.retrieval import Scheduler, current_task, fragment_read, fragment_text, freeze_fragment
from apt_detection_agent.environment.tools.interface import model_schema
from apt_detection_agent.environment.tools.registry import model_tools
from apt_detection_agent.utils.configuration import agent_defaults, resource_root, context_settings, context_budgets, ablation_settings, summary_target_tokens
from apt_detection_agent.utils.storage import canonical, digest


class CompactionConfig(BaseModel):
    """在装配时校验摘要预算，默认值只来自 agent.yaml。"""

    model_config = ConfigDict(extra="forbid", strict=True)
    keep_recent_decisions: int = Field(ge=0)
    trigger_ratio: float = Field(gt=0, le=1)
    target_ratio: float = Field(gt=0, lt=1)
    output_ratio: float = Field(gt=0, lt=1)
    summary_target_ratio: float = Field(gt=0, lt=1)
    summary_limit_ratio: float = Field(gt=0, lt=1)
    max_input_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    max_summary_tokens: int = Field(gt=0)
    retry_limit: int = Field(ge=0)
    batch_shrink_factor: int = Field(gt=1)

    @model_validator(mode="after")
    def budget_order(self):
        """触发与目标形成滞回，正文不超过输出额度。"""
        if self.target_ratio >= self.trigger_ratio or self.max_summary_tokens > self.max_output_tokens or self.summary_target_ratio >= self.summary_limit_ratio:
            raise ValueError("invalid compaction budget order")
        return self


class ContextBudgetExceeded(ValueError):
    """必需上下文超过预算；与实现错误分开处理。"""

    def __init__(self, message, serialized_token_count):
        """携带本次已计算的输入长度，供压缩前后统计复用。"""
        super().__init__(message)
        self.serialized_token_count = serialized_token_count


class JSONFormatter:
    """将模型可见状态视图和系统提示组织为聊天消息。"""

    def __init__(self, deduplicate=True):
        """配置正文复用与记录去重；协议字段转换始终保留。"""
        self.deduplicate = deduplicate

    def format(self, context: dict, system: str) -> list[dict]:
        """投影模型字段，可消融正文去重而不改变消息协议。"""
        body = deduplicate_records(model_view(reuse_memory_hits(context))) if self.deduplicate else model_view(context)
        body = decision_view(body) if "investigation" in body else body
        if "investigation" in body:
            state = body["investigation"]
            body["investigation"] = {
                k: state.get(k, None if k in {"focus_case", "current_task"} else [])
                for k in ("focus_case", "current_task", "notes", "alerts", "related_cases", "open_questions", "materials")
            }
            if "pages" in state:
                body["investigation"]["pages"] = state["pages"]
        return chat_messages(system, body)


def compact_read_history(history):
    """模型视图合并同案件、同冻结来源和同一页的成功读取，保留最后发生位置。"""
    seen = {}
    result = []
    for item in reversed(history):
        args = item.get("arguments") or {}
        page = item.get("page") or {}
        if item.get("tool") == "read_records" and item.get("status") == "ok" and args.get("result_ref") and page.get("unit") == "source_members":
            key = (item.get("case_id"), args["result_ref"], page.get("start"), page.get("end"), page.get("total"))
            if key in seen:
                latest = seen[key]
                latest["read_count"] = latest.get("read_count", 1) + 1
                continue
            item = dict(item)
            seen[key] = item
        result.append(item)
    return result[::-1]


def decision_view(body):
    """按唯一分区顺序组织模型输入，最新结果正文只放 observation。"""
    state = body["investigation"]
    observed = state["observation"]
    result = {"action": state.get("latest_action")}
    result.update(copy.deepcopy(observed.get("last_result") or {}))
    result.setdefault("payload", {})["records"] = state.get("records", [])
    for key in ("detector_queries",):
        if key in state:
            result["payload"][key] = state[key]
    investigation = {
        k: state.get(k, None if k in {"focus_case", "current_task"} else [])
        for k in ("focus_case", "current_task", "notes", "alerts", "related_cases", "open_questions", "materials")
    }
    page = result.get("page") or {}
    if page.get("newly_displayed_members") == 0 and page.get("start"):
        sources = (investigation["focus_case"] or {}).get("source_refs", [])
        ids = [row["record_id"] for row in state.get("records", []) if row.get("record_id") in sources]
        if ids:
            page["read_focus_records"] = {"tool_name": "read_records", "arguments": {"record_ids": ids}}
    if state.get("memory_pages"):
        investigation["pages"] = state["memory_pages"]
    return {
        "environment": body["environment"],
        "scope": {k: observed[k] for k in ("window", "visible_until_exclusive", "done", "loop_control") if k in observed},
        "investigation": investigation,
        "history": {"summaries": state.get("history_summary", []), "recent_decisions": compact_read_history(state.get("history", []))},
        "observation": result,
    }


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
        ablations=None,
        compaction=None,
        compaction_identity=None,
    ):
        """绑定调度、格式化和真实 token 计数接口，配置独立消融选项。"""
        limits = context_budgets(context_settings({"compaction": compaction or {}}))
        self.compaction = CompactionConfig.model_validate(limits["compaction"]).model_dump()
        self.compaction_identity = copy.deepcopy(compaction_identity if compaction_identity is not None else self.compaction)
        self.ablations = ablation_settings(ablations)
        if token_budget is None:
            limits = context_budgets(context_settings())
            token_budget = limits["max_input_tokens"] or (
                limits["context_window_tokens"] - limits["max_output_tokens"] - limits["safety_margin_tokens"]
            )
        self.scheduler = scheduler or Scheduler()
        self.formatter = formatter or JSONFormatter(deduplicate=not self.ablations["no_context_deduplication"])
        if type(token_budget) is not int or token_budget <= 0:
            raise ValueError("context token budget must be a positive integer")
        self.token_budget = token_budget
        self.model_context = model_context or {"count_method": "utf8_bytes_fixture_only"}
        self.input_fill_ratio = self.model_context.get("input_fill_ratio", limits["input_fill_ratio"])
        if not 0 < self.input_fill_ratio <= 1:
            raise ValueError("context.input_fill_ratio must be in (0, 1]")
        self.estimate_bytes_per_token = self.model_context.get("estimate_bytes_per_token", limits["estimate_bytes_per_token"])
        if type(self.estimate_bytes_per_token) not in (int, float) or not isfinite(self.estimate_bytes_per_token) or self.estimate_bytes_per_token <= 0:
            raise ValueError("estimate_bytes_per_token must be finite and positive")
        self._history_cache = {}
        self._tool_cache = None
        self.message_counter = message_counter
        self.count = token_counter or (lambda text: len(text.encode("utf-8")))

    def build(self, observation, memory, registry, *, result_presenter=None, allow_paging=False, page_limit=None, _prepared=None, _estimate=False):
        # 先选择消融视图与实际工具集合；不能只在提示词中隐藏工具。
        """依次选择工具、调查内容、历史及分页；只有完整输入满足预算才返回展示回执。"""
        _prepared = self._prepare_build(observation, memory, registry) if _prepared is None else _prepared
        if allow_paging and page_limit is None:
            _prepared["accept_below_hard"] = True
            return self._build_paged(observation, memory, registry, result_presenter, _prepared)
        candidate = self._assemble_candidate(observation, memory, registry, result_presenter, page_limit, _prepared)
        if _estimate:
            body = candidate["body"]
            variable = {
                "environment": body["environment"],
                "investigation": {k: v for k, v in body["investigation"].items() if k not in {"history", "history_summary"}},
            }
            variable_bytes = len(canonical(model_view(variable)).encode("utf-8"))
            return {"fixed_tokens": _prepared["fixed_bytes"] / self.estimate_bytes_per_token,
                    "variable_tokens": variable_bytes / self.estimate_bytes_per_token, "candidate": candidate}
        return self._finish_candidate(candidate)

    def build_compaction(self, observation, memory, registry, *, result_presenter=None, allow_summary_only=True):
        """合并累计摘要与完整决策批次，只读取操作元数据和已保存调查状态。"""
        original_covered = memory.summaries.get("history", {}).get("count", 0)
        covered = original_covered
        summaries = memory.summaries.get("history", {}).get("segments", [])
        end = len(memory.queries) - self.compaction["keep_recent_decisions"]
        if end <= covered and (not allow_summary_only or not any(row["text"] for row in summaries)):
            return None
        end = max(covered, end)
        actions = history_view(memory, None, False, self._history_cache)["history"][covered - original_covered : end - original_covered]
        count = len(actions)
        while count or summaries:
            batch = copy.deepcopy(actions[:count])
            for item in batch:
                item.pop("result_location", None)  # 与当前调用的相对位置不属于动作内容。
            ids = {q.get("case_id") for q in batch} - {None}
            ids.update(cid for row in summaries for cid in row["scope"]["case_ids"])
            # 只读取本批操作直接涉及的状态，递归处理嵌套事务。
            def identifiers(value):
                """遍历本批操作中的字符串，供已有记录索引匹配。"""
                if isinstance(value, str):
                    yield value
                elif isinstance(value, dict):
                    for child in value.values():
                        yield from identifiers(child)
                elif isinstance(value, list):
                    for child in value:
                        yield from identifiers(child)

            refs = set(identifiers(batch))
            ids.update(refs.intersection(memory.cases))
            retained = {}
            referenced = []
            for name in ("cases", "notes", "tasks", "alerts"):
                table = getattr(memory, name)
                for key in sorted(refs.intersection(table)):
                    row = table[key]
                    ids.add(row.get("case_id", key))
                    if name == "cases":
                        row = {k: row[k] for k in ("case_id", "question", "status") if k in row}
                    elif name == "alerts":
                        row = {k: row[k] for k in ("alert_id", "case_id", "status", "summary") if k in row}
                    referenced.append((key, name, row))
            bounds = []
            for key in refs.intersection(memory.evidence) | refs.intersection(memory.anomalies):
                card = memory.evidence.get(key) or memory.anomalies[key]
                if card.get("event_time_min") is not None:
                    bounds.append(card)
            bounds.extend(row["scope"] for row in summaries if row["scope"].get("event_time_min") is not None)
            context = self._compaction_input(
                {
                    "scope": {
                        "event_time_min": min((r["event_time_min"] for r in bounds), default=None),
                        "event_time_max": max((r["event_time_max"] for r in bounds), default=None),
                        "first_decision_id": summaries[0]["scope"]["first_decision_id"] if summaries else batch[0]["decision_id"],
                        "last_decision_id": batch[-1]["decision_id"] if batch else summaries[-1]["scope"]["last_decision_id"],
                        "case_ids": sorted(ids),
                        "visible_until_exclusive": observation["visible_until_exclusive"],
                    },
                    "retained_memory": retained,
                    "relevant_summaries": [{"scope": row["scope"], "summary": row["text"]} for row in summaries],
                    "actions": batch,
                }
            )
            body = context["body"]
            start = summaries[-1]["scope"].get("next_action_offset", 0) if summaries else 0
            if start and count > 1:
                count = 1
                continue
            if count == 1 and (start or context["serialized_token_count"] > self.compaction_input_limit):
                text = canonical(model_view(batch[0]))
                low, high, fitting = start + 1, len(text), None
                while low <= high:
                    stop = (low + high) // 2
                    body["actions"] = [{"decision_id": batch[0]["decision_id"], "start": start, "end_exclusive": stop,
                                        "total": len(text), "action_json_text": text[start:stop]}]
                    body["scope"]["next_action_offset"] = stop if stop < len(text) else 0
                    candidate = self._compaction_input(copy.deepcopy(body))
                    if candidate["serialized_token_count"] <= self.compaction_input_limit:
                        fitting, low = candidate, stop + 1
                    else:
                        high = stop - 1
                if fitting is None:
                    return None
                context = fitting
                if context["body"]["scope"]["next_action_offset"]:
                    return context, covered, covered
            if context["serialized_token_count"] <= self.compaction_input_limit:
                # 当前状态逐项按完整请求实测装入，原记录可独立回读。
                for key, name, row in sorted(referenced):
                    enriched = copy.deepcopy(context["body"])
                    enriched["retained_memory"].setdefault(name, []).append(row)
                    candidate = self._compaction_input(enriched)
                    if candidate["serialized_token_count"] <= self.compaction_input_limit:
                        context = candidate
                return context, covered + count, covered
            if not count:
                return None
            count //= self.compaction["batch_shrink_factor"]
        return None

    @property
    def compaction_input_limit(self):
        """返回包含提示词与消息包装的摘要输入上限。"""
        return self.compaction["max_input_tokens"]

    def compaction_retry(self, context, error, response=None):
        """长度错误重压上次摘要，格式错误保留原批次并附上纠正提示。"""
        _, _, retry = load_prompt("history_compaction").partition("--- RETRY ---")
        body = context["body"]
        if error.startswith("LENGTH_LIMIT:") and isinstance(response, dict) and isinstance(response.get("summary"), str):
            body = {"scope": body["scope"], "previous_summary": response["summary"]}
        return self._compaction_input(body, retry.replace("{{error}}", error).strip())

    def _assemble_candidate(self, observation, memory, registry, result_presenter, page_limit, _prepared):
        """装配隔离候选及其页回执，不格式化或精确分词完整历史。"""
        preview = memory.context_preview()
        environment_receipt = {}
        observation = copy.deepcopy(observation)
        latest_query = memory.queries[-1] if memory.queries else None
        if page_limit is None and latest_query:
            page_limit = latest_query.get("display_limit")
        if page_limit is not None and observation.get("last_result") and latest_query:
            action = latest_query.get("resolved_action") or {"tool_name": latest_query["tool"], "arguments": latest_query["arguments"]}
            if observation["last_result"].get("status") == "ok":
                if action["tool_name"] == "read_memory":
                    observation["last_result"] = preview.present_result(observation["last_result"], page_limit)
                elif result_presenter:
                    observation["last_result"] = result_presenter(observation["last_result"], action, page_limit)
        if observation.get("last_result"):
            environment_receipt = observation["last_result"].pop("_display_receipt", {})
        now = observation["visible_until_exclusive"]
        focus = self.scheduler.select(memory, now)
        registry = _prepared["selected"]
        needs_detector = _prepared["needs_detector"]

        # 选择焦点案件与当前问题，接入最新工具返回的完整页。
        case = memory.cases.get(focus)
        cards = {}
        record_rows = copy.deepcopy((observation.get("last_result") or {}).get("payload", {}).get("records", []))
        if latest_query and latest_query.get("tool") == "read_records":
            for card in record_rows:
                if card.get("kind") == "evidence":
                    seen = memory.presented_members.get(card["record_id"], {})
                    card["previously_displayed"] = {
                        field: sorted(set(card.get(field, [])) & set(seen.get(field, [])))
                        for field in ("edge_ids", "node_uuids")
                    }
        for field in ("records",):
            for card in (observation.get("last_result") or {}).get("payload", {}).get(field, []):
                key = next((card[k] for k in ("record_id", "note_id", "task_id", "alert_id", "case_id") if k in card), None)
                if key:
                    cards[key] = copy.deepcopy(card)

        task = current_task(memory, focus, now) if focus else None
        notes = [copy.deepcopy(n) for n in memory.notes.values() if n["case_id"] == focus]
        if task and task.get("hypothesis_ids"):
            wanted = set(task["hypothesis_ids"])
            notes = [n for n in notes if n["kind"] == "finding" or n["note_id"] in wanted]
        observation_view = {
            k: copy.deepcopy(observation[k])
            for k in ("window", "visible_until_exclusive", "done", "last_result", "loop_control")
            if k in observation
        }
        last = observation_view.get("last_result")
        if last:
            for key in ("artifact_refs", "state_version_before", "state_version_after", "usage", "evidence_card_ids", "anomaly_card_ids"):
                last.pop(key, None)
            if record_rows:
                last["payload"] = {k: v for k, v in last.get("payload", {}).items() if k != "records"}
        if needs_detector:
            observation_view["loop_control"]["current_detector_query_required"] = True
        # 公开环境与本轮调查内容分开；执行校验不依赖展示路径。
        body = {
            "environment": {
                "time_standard": "UTC; ranges are [start,end), end excluded",
                "disabled_components": observation.get("disabled_components", []),
                "history_start_ns": observation.get("history_start_ns"),
                "schema": observation.get("schema", {}),
                "detector_catalog": ([] if self.ablations["no_detector"] else observation.get("catalog", [])),
                "detector_processing": ({} if self.ablations["no_detector"] else observation.get("detector_processing", {})),
            },
            "investigation": {
                "observation": observation_view,
                "focus_case": (
                    {
                        k: copy.deepcopy(case[k])
                        for k in (
                            "case_id",
                            "report_number",
                            "question",
                            "status",
                            "event_time_start",
                            "source_refs",
                            "seed_entities",
                            "links",
                            "conclusion",
                            "conclusion_sources",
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
                "latest_action": (latest_query or {}).get("resolved_action"),
                "materials": [
                    copy.deepcopy(value)
                    for pages in (case or {}).get("retained_materials", {}).values()
                    for value in pages.values()
                    if value.get("task_id") == (task or {}).get("task_id") and not case["status"].startswith("closed_")
                ],
            },
        }
        # 检测器导航与调查记忆共用冻结分页，只展示查询定位和重叠计数。
        if not self.ablations["no_detector"]:
            queries = memory.detector_queries(now, cards)
            body["investigation"]["detector_queries"] = queries
            describe_detector_queries(body["environment"]["detector_processing"], observation.get("window") or {}, queries)
        # 已摘要历史按范围选取，最新结果不重复展示。
        history = _prepared["history"]
        if last and history["history"]:
            rows = list(history["history"])
            rows[-1] = {**rows[-1], "page": copy.deepcopy(last.get("page", {}))}
            history = {**history, "history": rows}
        body["investigation"].update(history)
        body["investigation"]["open_questions"] = [
            {k: copy.deepcopy(t[k]) for k in ("task_id", "case_id", "question", "state", "wake", "wake_matches") if k in t}
            for t in memory.tasks.values()
            if t["state"] not in {"done", "cancelled"} and (not task or t["task_id"] != task["task_id"])
        ]
        members = {n for c in cards.values() for n in c.get("node_uuids", [])}
        related = [] if self.ablations["no_case_context"] else memory.related_cases(members, focus)
        body["investigation"]["related_cases"] = related
        associations = {row["case_id"] for row in related}
        body["investigation"]["alerts"] = [
            {k: a[k] for k in ("alert_id", "case_id", "status", "summary", "nodes") if k in a}
            for a in memory.alerts.values()
            if a["case_id"] in {focus, *associations}
        ]
        memory_limit = page_limit or agent_defaults()["tool_limits"]["read_memory"]["memory_entries_per_page"]
        if memory_limit:
            # 当前工作集分页仍由 read_memory 续接；不能把未展示目录静默裁掉。
            for field, arguments in (
                ("materials", {"operation": "materials", "case_id": focus}),
                ("open_questions", {"operation": "tasks"}),
                ("related_cases", {"operation": "cases"}),
                ("detector_queries", {"operation": "detector_queries"}),
                ("notes", {"operation": "case", "case_id": focus}),
                ("alerts", {"operation": "case", "case_id": focus}),
            ):
                rows = body["investigation"].get(field, [])
                if len(rows) > memory_limit:
                    if field in {"notes", "alerts"}:
                        # 提交时可能同时保留多个案件；各续页仍须严格属于自己的案件。
                        visible_rows, pages = [], []
                        remaining = memory_limit
                        for case_id in dict.fromkeys(row["case_id"] for row in rows):
                            group = [row for row in rows if row["case_id"] == case_id]
                            size = min(remaining, len(group))
                            sliced = preview.page_records({"operation": "case", "case_id": case_id}, group, size)
                            visible_rows.extend(sliced["records"])
                            pages.append({"case_id": case_id, **sliced["page"], "next_page_token": sliced.get("next_page_token")})
                            remaining -= size
                        body["investigation"][field] = visible_rows
                        body["investigation"].setdefault("memory_pages", {})[field] = pages
                        continue
                    if field == "materials":
                        members = [{"retention": {k: row[k] for k in ("reason", "task_id", "member") if k in row}, **row["record"]} for row in rows]
                        sliced = preview.page_records(arguments, members, memory_limit)
                        sliced["records"] = rows[:memory_limit]
                    else:
                        sliced = preview.page_records(arguments, rows, memory_limit)
                    body["investigation"][field] = sliced["records"]
                    body["investigation"].setdefault("memory_pages", {})[field] = {
                        **sliced["page"],
                        "next_page_token": sliced.get("next_page_token"),
                    }
        if self.ablations["no_case_context"]:
            body["investigation"]["focus_case"] = None
            body["investigation"]["related_cases"] = []
            body["investigation"].get("memory_pages", {}).pop("related_cases", None)
        if self.ablations["no_alert_context"]:
            body["investigation"]["alerts"] = []
            body["investigation"].get("memory_pages", {}).pop("alerts", None)
        return {"body": body, "preview": preview, "observation": observation, "memory": memory,
                "registry": registry, "prepared": _prepared, "record_rows": record_rows, "cards": cards,
                "focus": focus, "last": last, "latest_query": latest_query, "environment_receipt": environment_receipt, "page_limit": page_limit}

    def _finish_candidate(self, candidate):
        """只对实际候选执行完整投影、精确计数及已有超限分片流程。"""
        body, preview = candidate["body"], candidate["preview"]
        observation, memory = candidate["observation"], candidate["memory"]
        persisted_memory = memory
        registry, _prepared = candidate["registry"], candidate["prepared"]
        record_rows, cards = candidate["record_rows"], candidate["cards"]
        focus, last = candidate["focus"], candidate["last"]
        latest_query = candidate["latest_query"]
        environment_receipt, page_limit = candidate["environment_receipt"], candidate["page_limit"]
        all_tools, tools = _prepared["all_tools"], _prepared["tools"]
        needs_detector = _prepared["needs_detector"]
        now = observation["visible_until_exclusive"]
        window = observation.get("window") or {}
        system = load_prompt("system")
        # 超预算交回 Agent 压缩连续历史；不能先静默删除证据正文。
        # 只有本轮交付的页增加已读范围，历史页和来源页仅作导航。
        current_pages = body["investigation"].get("memory_pages", {})
        pending_pages = page_coverage(current_pages, persisted_memory.presented_pages)
        if last and last.get("page"):
            pending_pages.update(page_coverage(last["page"], persisted_memory.presented_pages))
        messages = self.formatter.format(body, system)
        declared_tools = _prepared["declared_tools"]
        actual = self.message_counter(messages, tools=declared_tools) if self.message_counter else self.count(canonical({"messages": messages, "tools": declared_tools}))
        target = int(self.token_budget * self.input_fill_ratio)
        before_fragment_tokens = actual
        fragment_args = (latest_query or {}).get("arguments") or {}
        reading = (latest_query or {}).get("tool") == "read_records" and "fragment_ref" in fragment_args and (last or {}).get("status") == "ok"
        fragment_limit = self.token_budget if _prepared.get("accept_below_hard") else target
        if reading or (page_limit == 1 and actual > fragment_limit and "read_records" in registry.specs):
            public = json.loads(messages[-1]["content"])
            observed = public["observation"]
            payload = observed["payload"]

            def measure():
                """重新序列化实际消息并计入工具模板。"""
                messages[-1]["content"] = json.dumps(public, ensure_ascii=False, separators=(",", ":"))
                return self.message_counter(messages, tools=declared_tools) if self.message_counter else self.count(canonical({"messages": messages, "tools": declared_tools}))

            if reading:
                text, saved = fragment_text(preview, fragment_args)
                ref = fragment_args["fragment_ref"]
                path = fragment_args.get("path", [])
                start = fragment_args.get("offset", 0)

                def show(end):
                    """展示半开区间，并实测包含续读参数的请求大小。"""
                    payload["fragment"] = {"fragment_ref": ref, "path": path, "start": start, "end_exclusive": end,
                                           "total": len(text), "json_text": text[start:end],
                                           "next_read": fragment_read(ref, path, end) if end < len(text) else None}
                    return measure()

                actual = show(len(text))

            # 先保留焦点和操作身份，证据视图整体冻结以便精确提交已读回执。
            slots = []
            def slot(parent, key):
                """记录可以独立回读的字段位置。"""
                value = parent[key]
                if value:
                    slots.append((len(canonical(value)), parent, key))
            for group in (public["environment"], public["scope"], public["investigation"], public["history"], observed, payload):
                for key, value in group.items():
                    if key in {"payload", "fragment"}:
                        continue
                    if key in {"current_task", "focus_case", "action"} and isinstance(value, dict):
                        for field in value:
                            slot(value, field)
                    else:
                        slot(group, key)
            for size, parent, key in sorted(slots, key=lambda item: -item[0]):
                if actual <= target:
                    break
                evidence = parent is payload and key == "records"
                value = model_view(record_rows) if evidence else parent[key]
                # 比定位符还小的值保留原文。
                if size <= len(canonical({"read": fragment_read("F-" + "0" * 64), "json_characters": len(canonical(value))})):
                    continue
                parent[key] = freeze_fragment(preview, value, record_rows if evidence else ())
                if needs_detector and key == "detector_catalog":
                    parent[key]["available_detectors"] = [row["detector_id"] for row in value if row.get("ready")]
                if key == "recent_decisions" and value:
                    parent[key]["latest"] = {k: value[-1][k] for k in ("decision_id", "tool", "status") if k in value[-1]}
                if evidence:
                    original_page = (last or {}).get("page", {})
                    if original_page.get("query_id") and isinstance(observed.get("page"), dict):
                        page = observed["page"]
                        page.pop("read_focus_records", None)
                        page.pop("newly_displayed_members", None)
                        page.pop("displayed_ranges", None)
                        page.pop("undisplayed_ranges", None)
                        page["records_deferred"] = True
                    record_rows, cards = [], {}
                if parent is payload and key in {"records", "scores"}:
                    pending_pages.pop((last or {}).get("page", {}).get("query_id"), None)
                if parent is public["investigation"] and key in current_pages:
                    for entry in (current_pages[key] if isinstance(current_pages[key], list) else [current_pages[key]]):
                        pending_pages.pop(entry.get("query_id"), None)
                    directory = parent.get("pages")
                    if isinstance(directory, dict) and key in directory:
                        for entry in (directory[key] if isinstance(directory[key], list) else [directory[key]]):
                            entry.pop("displayed_ranges", None)
                            entry.pop("undisplayed_ranges", None)
                            entry["records_deferred"] = True
                actual = measure()

            if reading:
                actual = show(start + 1)
            if reading and actual <= self.token_budget:
                limit = target if actual < target else self.token_budget
                low, high, best = start + 1, len(text), start + 1
                while low <= high:
                    end = (low + high) // 2
                    if show(end) <= limit:
                        best, low = end, end + 1
                    else:
                        high = end - 1
                actual = show(best)
                # 只有区间完整覆盖卡片后才登记其原始成员。
                interval_key = "fragment:" + digest([ref, path])
                intervals = sorted([*memory.presented_pages.get(interval_key, []), [start, best]])
                merged = []
                for first, end in intervals:
                    if merged and first <= merged[-1][1]:
                        merged[-1][1] = max(end, merged[-1][1])
                    else:
                        merged.append([first, end])
                pending_pages[interval_key] = merged
                complete_records = saved["records"]
                if len(path) == 1 and type(path[0]) is int:
                    complete_records = complete_records[path[0]:path[0] + 1]
                elif path:
                    complete_records = []
                if complete_records and merged == [[0, len(text)]]:
                    record_rows = complete_records
                    cards = {c["record_id"]: c for c in record_rows if "record_id" in c}
        if actual > self.token_budget:
            sections = json.loads(messages[-1]["content"])
            counts = {k: self.count(canonical(v)) for k, v in sections.items()}
            counts.update(system=self.count(system), tools=self.count(canonical(declared_tools)))
            raise ContextBudgetExceeded(f"Required input {actual} exceeds {self.token_budget}; section token counts excluding template overhead: {counts}", actual)
        included = set(cards)
        for card in cards.values():
            if card:
                included.update(card.get("node_uuids", []))
                included.update(card.get("edge_ids", []))
        if focus:
            included.add(focus)
        # 只登记本轮实际展示的成员，并保留累计覆盖，避免后续分页使已有引用失效。
        displayed = {}
        material_views = {}
        for card in record_rows:
            if card.get("kind") not in {"evidence", "anomaly"} or "snippet" in card:
                continue
            key = card["record_id"]
            material_views.setdefault(key, []).append(card)
            entry = displayed.setdefault(key, {"edge_ids": [], "node_uuids": []})
            for field in entry:
                entry[field].extend(card.get(field, []))
                included.update(card.get(field, []))
        context = {
            "available_tool_names": sorted(t["name"] for t in tools),
            "current_detector_query_required": needs_detector,
            "decision_schema": model_schema(tools),
            "memory_decision_schema": model_schema([t for t in all_tools if t["name"] in {"update_investigation", "manage_alert"}]),
            "memory_version": memory.version,
            "visible_until_exclusive": now,
            "window": copy.deepcopy(window),
            "focus_case_id": focus,
            "included_record_ids": sorted(included),
            "body": body,
            "messages": messages,
            "tools": declared_tools,
            "serialized_token_count": actual,
            "token_budget": self.token_budget,
            "before_fragment_tokens": before_fragment_tokens,
        }
        context["display_receipt"] = {
            "query_pages": preview.query_pages.maps[0],
            "page_keys": preview.page_keys.maps[0],
            "environment": environment_receipt,
            "pages": pending_pages,
            "records": displayed,
            "material_views": material_views,
            "limit": page_limit,
            "page": (last or {}).get("page", {}),
        }
        context["read_record_ids"] = sorted(memory.presented_records.union(displayed))
        context["tool_limits"] = observation.get("tool_limits", {})
        context["resolution_state"] = {
            "cases": {k: {"event_time_start": c["event_time_start"]} for k, c in memory.cases.items()},
            "notes": {k: {"case_id": n["case_id"]} for k, n in memory.notes.items()},
            "tasks": {k: {"case_id": n["case_id"]} for k, n in memory.tasks.items()},
            "alerts": {k: {"case_id": n["case_id"]} for k, n in memory.alerts.items()},
            "evidence": {
                k: {"event_time_min": c["event_time_min"], "event_time_max": c["event_time_max"]} for k, c in memory.evidence.items()
            },
            "anomalies": {
                k: {"event_time_min": c["event_time_min"], "event_time_max": c["event_time_max"]} for k, c in memory.anomalies.items()
            },
        }
        return context

    def _build_paged(self, observation, memory, registry, result_presenter, prepared):
        """估算一次展示规模；硬上限内直接接受，真实超限才缩页重试。"""
        payload = (observation.get("last_result") or {}).get("payload", {})
        if "fragment" in payload:
            return self.build(observation, memory, registry, result_presenter=result_presenter, page_limit=1, _prepared=prepared)
        sizes = [len(payload.get("records", [])), len(payload.get("scores", [])),
                 len(memory.cases), len(memory.notes), len(memory.tasks), len(memory.alerts)]
        sizes.extend(len(a.get("nodes", [])) for a in memory.alerts.values())
        sizes.extend(sum(len(group) for group in c.get("retained_materials", {}).values()) for c in memory.cases.values())
        for row in payload.get("records", []):
            content = row.get("observation", {})
            if isinstance(content, dict):
                sizes.extend(len(content.get(k, [])) for k in ("neighbors", "events", "entities"))
        high = max(1, *sizes, payload.get("selection", {}).get("selected_count", 0))
        estimate = self.build(observation, memory, registry, result_presenter=result_presenter, page_limit=high, _prepared=prepared, _estimate=True)
        target = int(self.token_budget * self.input_fill_ratio)
        fixed, variable = estimate["fixed_tokens"], estimate["variable_tokens"]
        limit = high if fixed + variable <= target else max(1, min(high, int(high * max(0, target - fixed) / max(1, variable))))
        while True:
            try:
                if limit == high:
                    return self._finish_candidate(estimate["candidate"])
                return self.build(observation, memory, registry, result_presenter=result_presenter, page_limit=limit, _prepared=prepared)
            except ContextBudgetExceeded:
                if limit == 1:
                    raise
                limit = max(1, limit // 2)

    def _prepare_build(self, observation, memory, registry):
        """固定本轮工具与压缩边界；工具集合变化时才派生并编译子集。"""
        names = frozenset(observation.get("available_tools", registry.specs))
        cached = self._tool_cache
        if cached is None or cached["registry"] is not registry or cached["names"] != names:
            selected = registry if names == registry.specs.keys() else registry.filtered(names)
            cached = {"registry": registry, "names": names, "all_tools": model_tools(selected), "selected": selected, "variants": {}}
            self._tool_cache = cached
        all_tools = cached["all_tools"]
        needs_detector = (
            bool(observation.get("loop_control") and observation.get("catalog"))
            and not self.ablations["no_detector"]
            and not has_window_detector_result(memory.queries, observation.get("window") or {}, observation["visible_until_exclusive"])
        )
        if needs_detector not in cached["variants"]:
            tools = [t for t in all_tools if t["name"] == "query_detector"] if needs_detector else all_tools
            declared_tools = tool_definitions(tools)
            protocol_bytes = len(load_prompt("system").encode("utf-8")) + len(canonical(declared_tools).encode("utf-8"))
            cached["variants"][needs_detector] = (tools, declared_tools, protocol_bytes)
        tools, declared_tools, protocol_bytes = cached["variants"][needs_detector]
        history = history_view(memory, None, self.ablations["no_action_history"], self._history_cache)
        rows = history["history"]
        history_bytes = self._history_cache.get("bytes", 0) + len(canonical(rows[-1]).encode("utf-8")) + len(rows) if rows else 0
        fixed_bytes = history_bytes + len(canonical(history.get("history_summary", [])).encode("utf-8"))
        fixed_bytes += protocol_bytes
        return {"selected": cached["selected"], "all_tools": all_tools, "tools": tools, "needs_detector": needs_detector,
                "declared_tools": declared_tools, "history": history, "fixed_bytes": fixed_bytes}

    def _compaction_input(self, body, feedback=None):
        """使用同一分词计数器和生成预算格式化摘要请求。"""
        system, _, _ = load_prompt("history_compaction").partition("--- RETRY ---")
        target = summary_target_tokens(self.compaction)
        system = system.replace("{{summary_target_words}}", str(int(target * 0.6))).replace("{{summary_target_tokens}}", str(target)).replace("{{summary_limit_tokens}}", str(self.compaction["max_summary_tokens"]))
        messages = self.formatter.format(body, system.strip())
        if feedback:
            messages.append({"role": "user", "content": feedback})
        actual = self.message_counter(messages, thinking=False) if self.message_counter else self.count(canonical(messages))
        context = {
            "purpose": "history_compaction",
            "thinking": False,
            "decision_schema": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            },
            "body": body,
            "messages": messages,
            "serialized_token_count": actual,
            "token_budget": self.compaction_input_limit,
            "max_output_tokens": self.compaction["max_output_tokens"],
        }
        return context


@cache
def load_prompt(name):
    """从版本控制的文本模板读取提示词，安装后也不依赖当前目录。"""
    return (resource_root() / "apt_detection_agent/prompts" / f"{name}.txt").read_text().rstrip("\n")


def describe_detector_queries(processing, window, queries):
    """在本轮环境副本中标明最近成功的整窗发现与局部查询，复用由新到旧排列的回执。"""
    interval = {"start": window.get("window_start"), "end": window.get("window_end")}
    for query in queries:
        detector = processing.get(query["detector_id"])
        if detector is None or query["status"] != "ok":
            continue
        lookup = query.get("lookup")
        whole_window = not lookup and query["time_range"] == interval
        field = "window_discovery" if whole_window else "latest_scoped_query"
        if field in detector:
            continue
        receipt = {"call_id": query["call_id"]}
        if not whole_window:
            receipt.update(lookup=lookup or "time_range", time_range=query["time_range"])
        if "source_page_selection" in query:
            receipt["source_page_selection"] = query["source_page_selection"]
        else:
            receipt["page"] = query["page"]
        detector[field] = receipt
    for detector in processing.values():
        detector.setdefault("window_discovery", "not_queried")


def has_window_detector_result(queries: list[dict], window: dict, visible_until: int) -> bool:
    """检查当前窗口是否已有成功的首次检测器查询。"""
    interval = {"start": window.get("window_start"), "end": window.get("window_end")}
    for query in reversed(queries):
        if query.get("visible_until_exclusive") != visible_until:
            continue
        if query.get("tool") != "query_detector" or query.get("status") != "ok":
            continue
        arguments = (query.get("resolved_action") or {}).get("arguments", query.get("arguments", {}))
        if not arguments.get("page_token") and not arguments.get("node_uuids") and arguments.get("time_range") == interval:
            return True
    return False


def history_view(memory, last, disabled, cache=None):
    """复用未变的历史前缀，只投影追加记录和仍可更新的末条展示信息。"""
    if disabled:
        return {"history": []}
    summary = memory.summaries.get("history")
    covered = summary["count"] if summary else 0
    queries = memory.queries
    cache = {} if cache is None else cache
    if cache.get("queries") is not queries or cache.get("covered") != covered or covered + len(cache.get("rows", ())) > max(covered, len(queries) - 1):
        cache.clear()
        cache.update(queries=queries, covered=covered, rows=[], bytes=0)
    rows = cache["rows"]
    for index in range(covered + len(rows), len(queries) - 1):
        item = history_entry(queries[index], index, len(queries))
        rows.append(item)
        cache["bytes"] += len(canonical(item).encode("utf-8"))
    history = list(rows)
    if len(queries) > covered:
        history.append(history_entry(queries[-1], len(queries) - 1, len(queries), last))
    result = {"history": history}
    if summary:
        result["history_summary"] = [{"scope": row["scope"], "summary": row["text"]} for row in summary["segments"]]
    return result


def history_entry(query, index, total, last=None):
    """沿用历史字段和分页语义投影一条查询，不展开证据原文。"""
    item = {
        k: copy.deepcopy(query[k])
        for k in ("case_id", "tool", "arguments", "status", "error", "feedback", "card_refs", "raw_read", "selection_progress", "page", "visible_until_exclusive", "memory_changes")
        if query.get(k) is not None
    }
    item["decision_id"] = query["decision_id"]
    if index == total - 1 and last:
        item["page"] = copy.deepcopy(last.get("page", {}))
    elif query.get("display_page"):
        item["page"] = copy.deepcopy(query["display_page"])
    item["result_location"] = "latest observation" if index == total - 1 else "saved record IDs"
    return item


def page_coverage(body, presented_pages):
    """为当前展示页补充累计已读和未读范围，返回待提交的覆盖回执。"""
    pending_pages = {}

    def visit(value):
        """合并当前查询的展示区间并递归处理嵌套分页。"""
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if "query_id" in value and "total" in value and "start" in value and "end" in value:
                identity = value["query_id"]
                intervals = copy.deepcopy(presented_pages.get(identity, []))
                if value.get("unit") == "source_members":
                    overlap = sum(max(0, min(end, value["end"]) - max(start, value["start"]) + 1) for start, end in intervals)
                    value["newly_displayed_members"] = (value["end"] - value["start"] + 1 if value["start"] else 0) - overlap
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
            for key, item in list(value.items()):
                if key != "selection":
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
            (key for key in ("record_id", "note_id", "task_id", "alert_id", "event_id", "node_uuid") if isinstance(item.get(key), str)),
            None,
        )
        if identity and len(item) > 1:
            signature = digest({k: v for k, v in item.items() if not (k == "kind" and identity in {"task_id", "alert_id"})})
            if signature in seen:
                return {identity: item[identity]}
            seen.add(signature)
        return {key: project(row) for key, row in item.items()}

    return project(value)


def compact_schema(value):
    """去掉 schema 自动生成的展示标题；保留类型、说明和所有校验约束。"""
    if isinstance(value, dict):
        return {
            k: ({name: compact_schema(schema) for name, schema in v.items()} if k in ("properties", "$defs") else compact_schema(v))
            for k, v in value.items()
            if k != "title"
        }
    if isinstance(value, list):
        return [compact_schema(v) for v in value]
    return value
