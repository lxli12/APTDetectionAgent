"""上下文视图：组合检索记录、保护必要依据并控制输入预算。"""

from __future__ import annotations

from apt_detection_agent.environment.tools.interface import detail_arguments

import copy
import json
from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, model_validator

from apt_detection_agent.agent.interface import Formatter
from apt_detection_agent.models.messages import load_prompt, chat_messages, conversation_messages, tool_definitions
from apt_detection_agent.agent.memory.records import model_view
from apt_detection_agent.agent.memory.retrieval import Scheduler, current_task, fragment_read, fragment_text, freeze_fragment
from apt_detection_agent.environment.tools.interface import model_schema
from apt_detection_agent.environment.tools.registry import model_tools
from apt_detection_agent.utils.configuration import agent_defaults, context_settings, context_budgets, ablation_settings, summary_target_tokens
from apt_detection_agent.utils.storage import canonical, digest


STATE_RECORD_KEYS = {"notes": "note_id", "alerts": "alert_id", "related_cases": "case_id", "open_questions": "task_id", "nodes": "node_uuid", "obligations": "obligation_id"}


class AlertReviewConfig(BaseModel):
    """冻结告警复核开关与用户批准的生成重试次数。"""

    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool = Field(default_factory=lambda: agent_defaults()["alert_review"]["enabled"])
    retry_limit: int = Field(default_factory=lambda: agent_defaults()["alert_review"]["retry_limit"], ge=0)

    @model_validator(mode="before")
    @classmethod
    def shared_budget(cls, value):
        """读取旧冻结配置时移除已撤销的复核比例，预算统一由主调查提供。"""
        if isinstance(value, dict) and "output_ratio" in value:
            return {k: v for k, v in value.items() if k != "output_ratio"}
        return value


class CompactionConfig(BaseModel):
    """在装配时校验摘要预算，默认值只来自 agent.yaml。"""

    model_config = ConfigDict(extra="forbid", strict=True)
    keep_recent_decisions: int = Field(ge=0)
    keep_recent_decisions_after_compact: int = Field(ge=0)
    trigger_ratio: float = Field(gt=0, le=1)
    batch_target_ratio: float = Field(gt=0, lt=1)
    soft_round_limit: int = Field(ge=1)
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
        """校验正文长度和摘要输出额度的大小关系。"""
        if self.max_summary_tokens > self.max_output_tokens or self.summary_target_ratio >= self.summary_limit_ratio:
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

    def format(self, context: dict, system: str, *, previous_state: dict | None = None) -> list[dict]:
        """投影状态变化后对实际交付内容去重，保留唯一正文。"""
        body = self.project(context, previous_state=previous_state)
        body = deduplicate_records(reuse_memory_hits(body)) if self.deduplicate else body
        return chat_messages(system, body)

    def project(self, context: dict, *, previous_state: dict | None = None) -> dict:
        """为分页预估与最终编码复用同一公开状态投影，不重复执行正文去重。"""
        body = model_view(context)
        body = decision_view(body) if "investigation" in body else body
        if "investigation" in body:
            state = body["investigation"]
            body["investigation"] = {
                k: state.get(k, None if k in {"focus_case", "current_task"} else [])
                for k in ("focus_case", "current_task", "notes", "alerts", "related_cases", "open_questions", "materials", "pending_alert_reviews", "obligations")
            }
            if "pages" in state:
                body["investigation"]["pages"] = state["pages"]
            if previous_state is not None:
                for group in ("environment", "scope", "investigation"):
                    before = previous_state.get(group, {})
                    current = body[group]
                    changes = {}
                    for key in dict.fromkeys([*current, *before]):
                        value, old = current.get(key), before.get(key)
                        if value == old:
                            continue
                        if group == "investigation" and key in STATE_RECORD_KEYS and isinstance(value, list) and isinstance(old, list):
                            patch = record_delta(value, old, STATE_RECORD_KEYS[key])
                            if patch["upsert"] or patch["remove"]:
                                changes[key] = patch
                        else:
                            changes[key] = value
                    body[group] = changes
            body = {"state_mode": "delta" if previous_state is not None else "snapshot", **body}
        return body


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
        for k in ("focus_case", "current_task", "notes", "alerts", "related_cases", "open_questions", "materials", "pending_alert_reviews", "obligations")
    }
    page = result.get("page") or {}
    if page.get("newly_displayed_members") == 0 and page.get("start"):
        sources = (investigation["focus_case"] or {}).get("source_refs", [])
        ids = [row["record_id"] for row in state.get("records", []) if row.get("record_id") in sources]
        if ids:
            page["read_focus_records"] = [{"tool_name": "read_detail", "arguments": detail_arguments({"record_ids": [key]})} for key in ids]
    if state.get("memory_pages"):
        investigation["pages"] = state["memory_pages"]
    return {
        "environment": body["environment"],
        "scope": {k: observed[k] for k in ("window", "visible_until_exclusive", "done", "loop_control") if k in observed},
        "investigation": investigation,
        "observation": result,
    }


def record_delta(current, previous, identity):
    """按现有记录身份只交付变化字段，告警成员沿用同一增量形式。"""
    before = {row[identity]: row for row in previous}
    present = {row[identity] for row in current}
    changed = []
    for row in current:
        key = row[identity]
        old = before.get(key)
        if old == row:
            continue
        if old is None:
            changed.append(row)
            continue
        patch = {identity: key}
        for field in dict.fromkeys([*row, *old]):
            value, prior = row.get(field), old.get(field)
            if value != prior:
                patch[field] = record_delta(value, prior, "node_uuid") if field == "nodes" and isinstance(value, list) and isinstance(prior, list) else value
        changed.append(patch)
    return {"upsert": changed, "remove": [key for key in before if key not in present]}


def apply_record_delta(previous, patch, identity):
    """复原实际交付的记录增量，遗漏字段保留，显式空值移除字段。"""
    rows = {row[identity]: copy.deepcopy(row) for row in previous}
    for key in patch["remove"]:
        rows.pop(key, None)
    for item in patch["upsert"]:
        row = rows.setdefault(item[identity], {})
        for field, value in item.items():
            if field == "nodes" and isinstance(value, dict) and "upsert" in value:
                row[field] = apply_record_delta(row.get(field, []), value, "node_uuid")
            elif value is None:
                row.pop(field, None)
            else:
                row[field] = copy.deepcopy(value)
    return list(rows.values())


def apply_public_state(previous, delivered):
    """缓存实际交付后的完整工作视图，不把未展示的后台正文写入缓存。"""
    state = copy.deepcopy(previous) if delivered["state_mode"] == "delta" else {}
    for group in ("environment", "scope", "investigation"):
        view = state.setdefault(group, {})
        for field, value in delivered[group].items():
            if group == "investigation" and field in STATE_RECORD_KEYS and isinstance(value, dict) and "upsert" in value:
                view[field] = apply_record_delta(view.get(field, []) if isinstance(view.get(field), list) else [], value, STATE_RECORD_KEYS[field])
            else:
                view[field] = copy.deepcopy(value)
    return state


def evidence_source_locators(delivered, pages):
    """为本次真实交付正文生成轻量位置索引，不复制后台候选或历史正文。"""
    result = []
    observed = delivered.get("observation", {}).get("payload", {})
    groups = []
    rows = observed.get("records", [])
    if isinstance(rows, list):
        groups.extend((row, ["observation", "payload", "records", index]) for index, row in enumerate(rows))
    materials = delivered.get("investigation", {}).get("materials", [])
    if isinstance(materials, list):
        groups.extend((row["record"], ["investigation", "materials", index, "record"]) for index, row in enumerate(materials) if "record" in row)
    for row, path in groups:
        if row.get("kind") in {"evidence", "anomaly"} and "observation" in row:
            result.append({"record_id": row["record_id"], "signature": digest([row["record_id"], row["observation"]]), "path": path})
    fragment = observed.get("fragment")
    if isinstance(fragment, dict) and "json_text" in fragment:
        records = pages[fragment["fragment_ref"]]["records"]
        path = fragment.get("path", [])
        if len(path) == 1 and type(path[0]) is int:
            records = records[path[0]:path[0] + 1]
        elif path:
            records = []
        for row in records:
            result.append({"record_id": row["record_id"], "signature": digest(fragment), "path": ["observation", "payload", "fragment"]})
    return result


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
        self.alert_review_enabled = AlertReviewConfig().enabled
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
            delta = bool(memory.public_state) and memory.initial_message is not None and not self.ablations["no_action_history"]
            variable = self.formatter.project(body, previous_state=memory.public_state if delta else None)
            variable_bytes = len(canonical(variable).encode("utf-8"))
            return {"fixed_tokens": _prepared["fixed_bytes"] / self.estimate_bytes_per_token,
                    "variable_tokens": variable_bytes / self.estimate_bytes_per_token, "candidate": candidate}
        return self._finish_candidate(candidate)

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
                if action["tool_name"] == "read_memory" and action["arguments"].get("operation") != "evidence":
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
        if latest_query and latest_query.get("tool") == "read_detail":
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
        notes = [memory.ledger.note_view(note, memory) for note in notes]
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
                "detector_discovery": ({} if self.ablations["no_detector"] else detector_discovery(memory, observation)),
                "detector_processing": ({} if self.ablations["no_detector"] else observation.get("detector_processing", {})),
            },
            "investigation": {
                "observation": observation_view,
                "pending_alert_reviews": [
                    {"review_id": key, "status": value["status"],
                     "read": value["read"], "case_ids": list(dict.fromkeys(p["case_id"] for p in value["proposals"]))}
                    for key, value in memory.pending_alert_reviews.items()
                ],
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
                "obligations": memory.ledger.visible_obligations(),
                "current_task": copy.deepcopy(task),
                "records": record_rows,
                "latest_action": ((latest_query or {}).get("requested_decision") or {}).get("action") or
                                 ({"tool_name": latest_query["tool"], "arguments": latest_query["arguments"]} if latest_query else None),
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
            body["investigation"]["detector_queries"] = memory.detector_queries(now, cards)
        body["investigation"]["open_questions"] = [
            {k: copy.deepcopy(t[k]) for k in ("task_id", "case_id", "question", "state", "reason", "hypothesis_ids", "wake", "wake_matches") if k in t}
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
        system = self.system_prompt()
        # 超预算交回 Agent 压缩连续历史；不能先静默删除证据正文。
        # 只有本轮交付的页增加已读范围，历史页和来源页仅作导航。
        current_pages = body["investigation"].get("memory_pages", {})
        pending_pages = page_coverage(current_pages, persisted_memory.presented_pages)
        if last and last.get("page"):
            pending_pages.update(page_coverage(last["page"], persisted_memory.presented_pages))
        delta = bool(memory.public_state) and memory.initial_message is not None and not self.ablations["no_action_history"]
        public = json.loads(self.formatter.format(body, system, previous_state=memory.public_state if delta else None)[-1]["content"])
        if memory.initial_message is None and latest_query and latest_query.get("tool") == "advance_time":
            public["observation"].update(model_view({"status": latest_query["status"], "feedback": latest_query["feedback"], "window_transition": {"status": "opened", "previous": {"visible_until_exclusive": latest_query["visible_until_exclusive"]}, "current": {"visible_until_exclusive": now}}}))
        current = json.dumps(public, ensure_ascii=False, separators=(",", ":"))
        previous = _prepared["history"]
        history_messages = previous["messages"]
        if not self.ablations["no_context_deduplication"]:
            history_messages = deduplicate_history_results(history_messages, public, self._history_cache.setdefault("parsed", {}))
        messages, delivery = conversation_messages(
            system,
            None if self.ablations["no_action_history"] else memory.initial_message,
            history_messages,
            None if self.ablations["no_action_history"] else (latest_query or {}).get("model_message"),
            current,
            previous.get("history_summary", []),
        )
        declared_tools = _prepared["declared_tools"]
        actual = self.message_counter(messages, tools=declared_tools) if self.message_counter else self.count(canonical({"messages": messages, "tools": declared_tools}))
        target = int(self.token_budget * self.input_fill_ratio)
        before_fragment_tokens = actual
        fragment_args = ((latest_query or {}).get("resolved_action") or {}).get("arguments", (latest_query or {}).get("arguments") or {})
        reading = (latest_query or {}).get("tool") == "read_detail" and "fragment_ref" in fragment_args and (last or {}).get("status") == "ok"
        fragment_limit = self.token_budget if _prepared.get("accept_below_hard") else target
        if reading or (page_limit == 1 and actual > fragment_limit and "read_detail" in registry.specs):
            public = json.loads(messages[-1]["content"])
            observed = public["observation"]
            payload = observed["payload"]

            def measure():
                """重新序列化实际消息并计入工具模板。"""
                content = json.dumps(public, ensure_ascii=False, separators=(",", ":"))
                nonlocal messages, delivery
                projected_history = previous["messages"]
                if not self.ablations["no_context_deduplication"]:
                    projected_history = deduplicate_history_results(projected_history, public, self._history_cache.setdefault("parsed", {}))
                messages, delivery = conversation_messages(
                    system, None if self.ablations["no_action_history"] else memory.initial_message,
                    projected_history, None if self.ablations["no_action_history"] else (latest_query or {}).get("model_message"),
                    content, previous.get("history_summary", []),
                )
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
            for group in (public["environment"], public["scope"], public["investigation"], observed, payload):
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
            counts.update(system=self.count(system), tools=self.count(canonical(declared_tools)), retained_prefix=self.count(canonical(messages[1:-1])))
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
        delivered = json.loads(messages[-1]["content"])
        public_state = apply_public_state(memory.public_state, delivered)
        context["display_receipt"] = {
            "conversation": delivery,
            "observation": delivered.get("observation", {}),
            "public_state": public_state,
            "evidence_sources": evidence_source_locators(delivered, preview.query_pages),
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
        """先估算再按真实输入软目标缩页，最小页仍过大时交给历史压缩。"""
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
                context = (self._finish_candidate(estimate["candidate"]) if limit == high else
                           self.build(observation, memory, registry, result_presenter=result_presenter, page_limit=limit, _prepared=prepared))
                actual = context["serialized_token_count"]
                if actual <= target or limit == 1:
                    return context
                limit = max(1, min(limit - 1, int(limit * target / actual)))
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
            protocol_bytes = len(canonical(declared_tools).encode("utf-8"))
            cached["variants"][needs_detector] = (tools, declared_tools, protocol_bytes)
        tools, declared_tools, protocol_bytes = cached["variants"][needs_detector]
        history = history_view(memory, None, self.ablations["no_action_history"], self._history_cache,
                               keep_recent=self.compaction["keep_recent_decisions"])
        history_bytes = history["bytes"]
        if memory.initial_message is not None and not self.ablations["no_action_history"]:
            history_bytes += len(canonical(memory.initial_message).encode("utf-8"))
        fixed_bytes = history_bytes + len(canonical(history.get("history_summary", [])).encode("utf-8"))
        fixed_bytes += protocol_bytes + len(self.system_prompt().encode("utf-8"))
        return {"selected": cached["selected"], "all_tools": all_tools, "tools": tools, "needs_detector": needs_detector,
                "declared_tools": declared_tools, "history": history, "fixed_bytes": fixed_bytes}

    def system_prompt(self):
        """从实际组件开关派生调查提示，状态集合名称复用唯一协议定义。"""
        if self.ablations["no_action_history"]:
            rules = load_prompt("history_disabled")
        elif self.ablations["no_history_compaction"]:
            rules = load_prompt("history_uncompacted")
        else:
            rules = load_prompt("history_handoff")
        rules += load_prompt("review_enabled") if self.alert_review_enabled else load_prompt("review_disabled")
        collections = ", ".join(f"{field} by {key}" for field, key in STATE_RECORD_KEYS.items() if field != "nodes")
        protocol = load_prompt("state_protocol").replace("{{collections}}", collections)
        return load_prompt("system").replace("{{component_rules}}", rules).replace("{{state_protocol}}", protocol)

    def build_compaction(self, observation, memory, registry, *, result_presenter=None, window_boundary=False, allow_summary_only=False):
        """合并累计摘要、已交付的完整消息批次和本批涉及的调查状态。"""
        original_covered = memory.summaries.get("history", {}).get("count", 0)
        covered = original_covered
        summaries = memory.summaries.get("history", {}).get("segments", [])
        end = len(memory.queries) - (1 if window_boundary else max(1, self.compaction["keep_recent_decisions_after_compact"]))
        if end <= covered and (not allow_summary_only or not any(row["text"] for row in summaries)):
            return None
        end = max(covered, end)
        actions = history_view(memory, None, False, self._history_cache)["history"][covered - original_covered : end - original_covered]
        count = len(actions)
        while count or summaries:
            batch = copy.deepcopy(actions[:count])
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
            retained = {"obligations": memory.ledger.visible_obligations()}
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
            context = self.compaction_input(
                {
                    "scope": {
                        "event_time_min": min((r["event_time_min"] for r in bounds), default=None),
                        "event_time_max": max((r["event_time_max"] for r in bounds), default=None),
                        "first_decision_id": summaries[0]["scope"]["first_decision_id"] if summaries else batch[0]["decision_id"],
                        "last_decision_id": batch[-1]["decision_id"] if batch else summaries[-1]["scope"]["last_decision_id"],
                        "case_ids": sorted(ids),
                        "visible_until_exclusive": observation["visible_until_exclusive"],
                        "coverage_window": observation.get("window"),
                        "query_coverage": memory.ledger.handoff_coverage(memory.queries[memory.window_start_index : covered + count]),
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
                    candidate = self.compaction_input(copy.deepcopy(body))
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
                    candidate = self.compaction_input(enriched)
                    if candidate["serialized_token_count"] <= self.compaction_input_limit:
                        context = candidate
                return context, covered + count, covered
            if not count:
                return None
            count //= self.compaction["batch_shrink_factor"]
        return None

    def build_case_disposition(self, memory, case_ids, data_scope, query_contracts):
        """为结案及切窗构造独立证据视图，不沿用主模型私有推理。"""
        proposals, coverage, refs, source_queries = [], {}, set(), set()
        for cid in case_ids:
            case = memory.cases[cid]
            notes = [copy.deepcopy(row) for row in memory.notes.values() if row["case_id"] == cid]
            tasks = [copy.deepcopy(row) for row in memory.tasks.values() if row["case_id"] == cid]
            obligations = [row for row in memory.ledger.visible_obligations() if row["case_id"] == cid]
            rows = memory.ledger.coverage(cid, unreviewed=True)
            reviewed_alerts = memory.ledger.approved_alerts(memory, cid)
            refs.update(key for alert in reviewed_alerts for key in alert["evidence_refs"])
            refs.update(memory.case_record_ids(cid))
            refs.update(key for row in rows for key in row["record_ids"])
            for row in [case, *notes, *tasks, *obligations]:
                for source in row.get("sources", row.get("basis_sources", row.get("conclusion_sources", []))):
                    if "record_id" in source:
                        refs.add(source["record_id"])
                    elif "query_ref" in source:
                        key = source["query_ref"]
                        source_queries.add(key)
                        refs.update(memory.ledger["coverage"].get(key, {}).get("record_ids", []))
            proposals.append({"case": copy.deepcopy(case), "notes": notes, "tasks": tasks, "reviewed_alerts": reviewed_alerts,
                              "reviewed_delivery_count": memory.ledger["reviewed_delivery_counts"].get(cid, 0),
                              "obligations": obligations})
            coverage[cid] = rows
        deliveries = memory.evidence_deliveries(refs)
        record_ids = sorted(refs & memory.presented_records)
        query_ids = sorted(({row["call_id"] for rows in coverage.values() for row in rows} | source_queries) & memory._query_receipts.keys())
        sources = []
        for name, ids in (("record_id", record_ids), ("query_ref", query_ids)):
            if ids:
                sources.append({"type": "object", "properties": {name: {"enum": ids}}, "required": [name], "additionalProperties": False})
        action_schema = model_schema([{"name": name, "parameters": copy.deepcopy(contract["parameters"])} for name, contract in query_contracts.items()])["properties"]["action"]
        obligation = {
            "type": "object", "properties": {
                "question": {"type": "string", "minLength": 1},
                "decision_relevance": {"type": "string", "minLength": 1},
                "basis_sources": {"type": "array", "items": {"anyOf": sources}, "minItems": 1},
                "completion_kind": {"enum": ["action", "judgment"]},
                "next_action": {"anyOf": [{"$ref": "#/$defs/investigation_action"}, {"type": "null"}]},
            }, "required": ["question", "decision_relevance", "basis_sources", "completion_kind", "next_action"], "additionalProperties": False,
        }
        result = {"type": "object", "properties": {
            "case_id": {"enum": case_ids}, "verdict": {"enum": ["allow", "needs_evidence"]},
            "reason": {"type": "string", "minLength": 1}, "obligations": {"type": "array", "items": obligation},
        }, "required": ["case_id", "verdict", "reason", "obligations"], "additionalProperties": False}
        obligation_ids = [row["obligation_id"] for row in memory.ledger.visible_obligations() if row["case_id"] in case_ids and row["status"] == "open"]
        releases = {"type": "array", "items": {"type": "object", "properties": {
            "obligation_id": {"enum": obligation_ids}, "reason": {"type": "string", "minLength": 1},
            "basis_sources": {"type": "array", "items": {"anyOf": sources}, "minItems": 1},
        }, "required": ["obligation_id", "reason", "basis_sources"], "additionalProperties": False}} if obligation_ids else {"type": "array", "maxItems": 0}
        result["properties"]["release_obligations"] = releases
        result["required"].append("release_obligations")
        schema = {"type": "object", "properties": {"cases": {"type": "array", "items": result, "minItems": len(case_ids), "maxItems": len(case_ids)}},
                  "required": ["cases"], "additionalProperties": False, "$defs": {"investigation_action": action_schema}}
        body = {"proposals": proposals, "coverage": coverage, "evidence_deliveries": deliveries,
                "data_scope": data_scope, "query_contracts": query_contracts}
        messages = chat_messages(load_prompt("case_disposition").partition("--- RETRY ---")[0] + "\nResponse schema: " + canonical(schema), body)
        count = self.message_counter(messages) if self.message_counter else self.count(canonical(messages))
        limits = context_budgets(context_settings())
        return {"purpose": "case_disposition", "messages": messages, "body": body, "decision_schema": schema,
                "serialized_token_count": count, "token_budget": self.token_budget,
                "max_output_tokens": self.model_context.get("max_output_tokens", limits["max_output_tokens"])}

    def case_disposition_retry(self, context, feedback):
        """只修正独立处置响应合同，不把失败生成当作证据裁决。"""
        retry = load_prompt("case_disposition").partition("--- RETRY ---")[2].replace("{{error}}", feedback)
        messages = [*context["messages"], {"role": "user", "content": retry}]
        count = self.message_counter(messages) if self.message_counter else self.count(canonical(messages))
        return {**context, "messages": messages, "serialized_token_count": count}

    def build_alert_review(self, memory, proposals, data_scope, query_contracts):
        """仅为告警级提案收集实际交付来源，不展开后台卡片或未读成员。"""
        wanted = {source["record_id"] for proposal in proposals for node in proposal["review_nodes"] for source in node["sources"]}
        prior_sources = {
            source["record_id"] for proposal in proposals
            for node in memory.alerts.get(proposal["alert_id"], {}).get("nodes", [])
            for source in node["sources"]
        }
        deliveries = memory.evidence_deliveries(wanted | prior_sources)
        body = {"query_contracts": query_contracts, "data_scope": data_scope, "proposals": proposals, "evidence_deliveries": deliveries, "authority": "Proposed reasons are unverified assessments. Only the supplied original deliveries establish observed facts. A missing body is not permission to reconstruct it from backend candidates."}
        cases = {proposal["case_id"] for proposal in proposals}
        related = {}
        for index, query in enumerate(memory.queries):
            if query.get("case_id") in cases and query.get("status") == "ok":
                arguments = (query.get("resolved_action") or {}).get("arguments", query.get("arguments", {}))
                locator = {"call_id": query.get("call_id"), "tool_name": query.get("tool"),
                           "scope": {k: arguments[k] for k in ("operation", "node_uuid", "time", "time_range", "direction", "relation_types") if k in arguments}}
                for record_id in query.get("displayed_record_ids", []):
                    related[record_id] = (index, locator)
        directory = {}
        for record_id, (index, locator) in related.items():
            group = directory.setdefault(index, {**locator, "submitted_record_ids": [],
                                                  "record_reads": []})
            group["record_reads"].append({"tool_name": "read_detail", "arguments": {"ref": {"kind": "record", "id": record_id}}})
            if record_id in wanted:
                group["submitted_record_ids"].append(record_id)
        body["delivered_record_directory"] = list(directory.values())
        body["directory_scope"] = "Records actually displayed across released windows for the proposed cases, grouped by original query. record_reads contains exact read_detail actions for original IDs; submitted_record_ids marks those cited in this proposal. Choose relevant IDs to read. Directory entries are locators, not evidence bodies."
        nodes = sorted({node["node_uuid"] for proposal in proposals for node in proposal["review_nodes"]})
        issue = {"type": "object", "properties": {"node_uuid": {"enum": nodes}, "reason": {"type": "string", "minLength": 1}, "issue_type": {"enum": ["participation", "claim_precision"]}, "next_step": {"type": "string", "minLength": 1}, "gap_type": {"enum": ["queryable", "uncited_record", "unavailable"]}, "missing_evidence": {"type": "string", "minLength": 1}}, "required": ["node_uuid", "reason", "issue_type", "gap_type", "missing_evidence", "next_step"], "additionalProperties": False}
        schema = {"type": "object", "properties": {"verdict": {"enum": ["allow", "needs_evidence"]}, "reason": {"type": "string", "minLength": 1}, "issues": {"type": "array", "items": issue}}, "required": ["verdict", "reason", "issues"], "additionalProperties": False,
                  "oneOf": [{"properties": {"verdict": {"const": "allow"}, "issues": {"maxItems": 0}}}, {"properties": {"verdict": {"const": "needs_evidence"}, "issues": {"minItems": 1}}}]}
        schema["properties"]["investigation_followups"] = {
            "type": "array", "items": {
                "type": "object", "properties": {
                    "case_id": {"enum": sorted(cases)},
                    "basis_record_ids": {"type": "array", "items": {"enum": sorted(wanted | prior_sources | related.keys())}, "minItems": 1},
                    "question": {"type": "string", "minLength": 1},
                    "next_step": {"type": "string", "minLength": 1},
                },
                "required": ["case_id", "basis_record_ids", "question", "next_step"], "additionalProperties": False,
            },
        }
        schema["required"].append("investigation_followups")
        schema["properties"]["corrections"] = {
            "type": "array", "items": {
                "type": "object", "properties": {
                    "node_uuid": {"enum": nodes}, "reason": {"type": "string", "minLength": 1},
                    "replacement_reason": {"type": "string", "minLength": 1},
                },
                "required": ["node_uuid", "reason", "replacement_reason"], "additionalProperties": False,
            },
        }
        schema["required"].append("corrections")
        schema["properties"]["assessment"] = {
            "type": "object", "properties": {
                "observed_chain": {"type": "string", "minLength": 1},
                "attack_basis": {"type": "array", "items": {
                    "type": "object", "properties": {
                        "basis_record_ids": {"type": "array", "items": {"enum": sorted(wanted | prior_sources)}, "minItems": 1},
                        "finding": {"type": "string", "minLength": 1},
                    }, "required": ["basis_record_ids", "finding"], "additionalProperties": False,
                }},
                "alternative_and_limits": {"type": "string", "minLength": 1},
            }, "required": ["observed_chain", "attack_basis", "alternative_and_limits"], "additionalProperties": False,
        }
        schema["required"].append("assessment")
        schema["oneOf"][0]["properties"]["assessment"] = {"properties": {"attack_basis": {"minItems": 1}}}
        schema["$defs"] = {
            "investigation_action": model_schema([
                {"name": name, "parameters": copy.deepcopy(contract["parameters"])}
                for name, contract in query_contracts.items()
            ])["properties"]["action"]
        }
        for tool in schema["$defs"]["investigation_action"]["oneOf"]:
            if tool["properties"]["tool_name"].get("const") == "read_detail":
                reference = tool["properties"]["arguments"]["properties"]["ref"]
                reference["oneOf"] = [
                    {"type": "object", "properties": {"kind": {"const": "record"}, "id": {"enum": sorted(wanted | prior_sources | related.keys())}},
                     "required": ["kind", "id"], "additionalProperties": False},
                    *[{**branch, "properties": {**branch["properties"], "kind": {"enum": [kind for kind in branch["properties"]["kind"].get("enum", []) if kind != "record"]}}}
                      if "enum" in branch["properties"]["kind"] else branch
                      for branch in reference["oneOf"]],
                ]
        action = {"anyOf": [{"$ref": "#/$defs/investigation_action"}, {"type": "null"}]}
        issue["properties"]["next_action"] = action
        issue["required"].append("next_action")
        followup = schema["properties"]["investigation_followups"]["items"]
        followup["properties"]["next_action"] = {"$ref": "#/$defs/investigation_action"}
        followup["required"].append("next_action")
        limits = context_budgets(context_settings())
        output = self.model_context.get("max_output_tokens", limits["max_output_tokens"])
        input_limit = self.token_budget
        messages = chat_messages(load_prompt("alert_review").partition("--- RETRY ---")[0] + "\nResponse schema: " + canonical(schema), body)
        count = self.message_counter(messages) if self.message_counter else self.count(canonical(messages))
        return {"purpose": "alert_review", "messages": messages, "body": body, "decision_schema": schema,
                "serialized_token_count": count, "token_budget": input_limit, "max_output_tokens": output}

    def alert_review_retry(self, context, feedback):
        """将已有输出校验错误反馈给复核模型，不改动原提案和证据包。"""
        retry = load_prompt("alert_review").partition("--- RETRY ---")[2].replace("{{error}}", feedback)
        messages = [*context["messages"], {"role": "user", "content": retry}]
        count = self.message_counter(messages) if self.message_counter else self.count(canonical(messages))
        return {**context, "messages": messages, "serialized_token_count": count}

    @property
    def compaction_input_limit(self):
        """返回包含提示词与消息包装的摘要输入上限。"""
        return self.compaction["max_input_tokens"]

    def compaction_retry(self, context, error, response=None, *, target=None):
        """长度错误重压上次摘要，格式错误保留原批次并附上纠正提示。"""
        _, _, retry = load_prompt("history_compaction").partition("--- RETRY ---")
        body = context["body"]
        if error.startswith("LENGTH_LIMIT:") and isinstance(response, dict) and isinstance(response.get("summary"), str):
            body = {"scope": body["scope"], "previous_summary": response["summary"]}
        return self.compaction_input(body, retry.replace("{{error}}", error).strip(), target=target)

    def compaction_input(self, body, feedback=None, *, target=None):
        """使用同一分词计数器和生成预算格式化摘要请求。"""
        system, _, _ = load_prompt("history_compaction").partition("--- RETRY ---")
        default_target = summary_target_tokens(self.compaction)
        target = default_target if target is None else min(target, default_target)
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


def detector_discovery(memory, observation):
    """按当前整窗、无限定实体的实际查询展示各来源最近一次交付进度。"""
    state = {row["detector_id"]: {**observation.get("detector_overview", {}).get(row["detector_id"], {}), "delivery": "unqueried"} for row in observation.get("catalog", []) if row.get("ready")}
    window = observation.get("window") or {}
    interval = {"start": window.get("window_start"), "end": window.get("window_end")}
    for query in reversed(memory.queries[memory.window_start_index:]):
        if query.get("visible_until_exclusive") != observation["visible_until_exclusive"] or query.get("tool") != "query_detector" or query.get("status") != "ok":
            continue
        args = (query.get("resolved_action") or {}).get("arguments", {})
        key = args.get("detector_id")
        if key not in state or state[key]["delivery"] != "unqueried" or args.get("time_range") != interval or args.get("node_uuids") or args.get("entity_types"):
            continue
        progress = query.get("selection_progress") or {}
        state[key].update(delivery="queried", call_id=query.get("call_id"))
        if "source_complete" in progress:
            state[key].update({k: progress[k] for k in ("source_page", "source_complete", "selection_complete") if k in progress})
        elif query.get("page"):
            state[key]["delivery_page"] = query["page"]
    return state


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


def history_view(memory, last, disabled, cache=None, *, keep_recent=None):
    """增量保存原始摘要单元，工作消息另行清理过期正文而不覆盖交付原文。"""
    if disabled:
        return {"history": [], "messages": [], "bytes": 0}
    summary = memory.summaries.get("history")
    covered = max(memory.window_start_index, summary["count"] if summary else 0)
    queries = memory.queries
    cache = {} if cache is None else cache
    # 原子预演会复制容器，但已交付前缀不变；运行、摘要边界或回退才使缓存失效。
    if cache.get("run_id") != memory.run_id or cache.get("covered") != covered or covered + len(cache.get("rows", ())) > max(covered, len(queries) - 1):
        cache.clear()
        cache.update(run_id=memory.run_id, covered=covered, rows=[], messages=[], bytes=0, row_bytes=[], cleared={}, parsed={})
    for index in range(covered + len(cache["rows"]), len(queries) - 1):
        item = history_entry(queries[index], index, len(queries))
        size = len(canonical(item["messages"]).encode("utf-8"))
        cache["rows"].append(item)
        cache["row_bytes"].append(size)
        cache["messages"].extend(item["messages"])
        cache["bytes"] += size
    rows = list(cache["rows"])
    tail = history_entry(queries[-1], len(queries) - 1, len(queries), last) if len(queries) > covered else None
    if tail:
        rows.append(tail)
    messages, size = cache["messages"], cache["bytes"]
    if keep_recent is not None:
        cutoff = len(queries) - max(1, keep_recent)
        messages, size = [], 0
        for offset, row in enumerate(cache["rows"]):
            index = covered + offset
            if index < cutoff:
                if index not in cache["cleared"]:
                    compact = clear_history_result(row)
                    cache["cleared"][index] = compact, len(canonical(compact).encode("utf-8"))
                projected, length = cache["cleared"][index]
            else:
                projected, length = row["messages"], cache["row_bytes"][offset]
            messages.extend(projected)
            size += length
    result = {"history": rows, "messages": messages,
              "bytes": size + (len(canonical(tail["messages"]).encode("utf-8")) if tail else 0)}
    if summary:
        result["history_summary"] = [{"scope": row["scope"], "summary": row["text"]} for row in summary["segments"]]
    return result


def clear_history_result(query):
    """把已消费成功查询改为可回读目录，保留原生消息配对和原始范围。"""
    if query.get("status") != "ok" or query.get("tool") not in {
        "query_detector", "query_entity_events", "read_audit_events", "read_detail", "search_observed_entities",
    }:
        return query["messages"]
    messages = []
    for message in query["messages"]:
        if message.get("role") not in {"tool", "user"}:
            messages.append(message)
            continue
        body = json.loads(message["content"])
        observed = body.get("observation")
        if not isinstance(observed, dict):
            messages.append(message)
            continue
        payload = observed.get("payload", {})
        records = payload.get("records", [])
        if not isinstance(records, list):
            # 未完整交付的分片仍保留原有冻结入口，不把其存在误写为已读正文。
            messages.append(message)
            continue
        locators = []
        for record in records:
            key = record.get("record_id")
            if key is None:
                continue
            locators.append({"record_id": key, "kind": record.get("kind"),
                             "shown_nodes": len(record.get("node_uuids", [])), "shown_events": len(record.get("edge_ids", [])),
                             "page": record.get("page", {}),
                             "read": {"tool_name": "read_detail", "arguments": {"ref": {"kind": "record", "id": key}}}})
        projected = {key: value for key, value in payload.items() if key not in {"records", "events", "entities", "neighbors", "scores", "node_uuids", "edge_ids"}}
        projected.update(records=locators, history_body="cleared_after_delivery")
        fragment = projected.get("fragment")
        if isinstance(fragment, dict) and "json_text" in fragment:
            projected["fragment"] = {key: value for key, value in fragment.items() if key != "json_text"}
            projected["fragment"]["shown_characters"] = len(fragment["json_text"])
        for key in ("events", "entities", "neighbors", "scores", "node_uuids", "edge_ids"):
            if key in payload:
                projected[key + "_count"] = len(payload[key])
        body = {**body, "observation": {**observed, "payload": projected}}
        messages.append({**message, "content": canonical(body)})
    return messages


def deduplicate_history_results(messages, latest, cache):
    """只精确去重观察正文，保留每次调用、状态、分页以及正式状态增量。"""
    records = latest.get("observation", {}).get("payload", {}).get("records", [])
    records = list(records) if isinstance(records, list) else []
    materials = latest.get("investigation", {}).get("materials", [])
    if isinstance(materials, list):
        records.extend(row["record"] for row in materials if isinstance(row, dict) and isinstance(row.get("record"), dict))
    latest_call = latest.get("observation", {}).get("call_id")
    seen = {}
    for row in records:
        signature = evidence_body_signature(row)
        if signature is not None:
            seen[signature] = latest_call
    result = []
    for message in reversed(messages):
        if message.get("role") not in {"tool", "user"}:
            result.append(message)
            continue
        identity = id(message)
        if identity not in cache:
            body = json.loads(message["content"])
            observed = body.get("observation", {})
            rows = observed.get("payload", {}).get("records", [])
            signatures = [(evidence_body_signature(row), row.get("record_id") if isinstance(row, dict) else None) for row in rows] if isinstance(rows, list) else []
            cache[identity] = message, body, signatures
        _, body, signatures = cache[identity]
        if not signatures:
            result.append(message)
            continue
        observed = body["observation"]
        rows = observed["payload"]["records"]
        updated = []
        changed = False
        for row, (signature, record_id) in zip(rows, signatures):
            if signature is not None and record_id and signature in seen:
                changed = True
                updated.append({"record_id": record_id, "same_content_as": {"call_id": seen[signature]},
                                "read": {"tool_name": "read_detail", "arguments": {"ref": {"kind": "record", "id": record_id}}}})
            else:
                if signature is not None:
                    seen[signature] = observed.get("call_id")
                updated.append(row)
        if changed:
            projected = {**body, "observation": {**observed, "payload": {**observed["payload"], "records": updated}}}
            result.append({**message, "content": canonical(projected)})
        else:
            result.append(message)
    return list(reversed(result))


def evidence_body_signature(record):
    """只对有正文的原始记录取精确摘要，不把笔记或纯定位视为证据正文。"""
    if not isinstance(record, dict) or len(record) <= 1:
        return None
    key = record.get("record_id")
    return digest(record) if isinstance(key, str) and key.startswith(("EV-", "ANOM-")) else None


def history_entry(query, index, total, last=None):
    """把原生调用与当时真实交付的反馈作为同一摘要单元。"""
    item = {
        k: copy.deepcopy(query[k])
        for k in ("case_id", "tool", "arguments", "status", "error", "feedback", "raw_read", "selection_progress", "page", "visible_until_exclusive", "memory_changes")
        if query.get(k) is not None
    }
    item["decision_id"] = query["decision_id"]
    item["card_refs"] = list(query.get("displayed_record_ids", []))
    message = query.get("model_message")
    item["messages"] = [message, *query.get("public_messages", [])] if message else list(query.get("public_messages", []))
    if index == total - 1 and last:
        item["page"] = copy.deepcopy(last.get("page", {}))
    elif query.get("display_page"):
        item["page"] = copy.deepcopy(query["display_page"])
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
            signature = digest(item)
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
