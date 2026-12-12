"""上下文视图：组合检索记录、保护必要依据并控制输入预算。"""

from __future__ import annotations

import copy
import json
from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, model_validator

from apt_detection_agent.agent.interface import Formatter
from apt_detection_agent.agent.memory.records import model_view
from apt_detection_agent.agent.memory.retrieval import Scheduler, current_task, fragment_read, fragment_text, freeze_fragment
from apt_detection_agent.agent.reviewer_agent import ReviewerAgentConfig
from apt_detection_agent.environment.tools.interface import fragment_coverage_key, detail_arguments, describe_page, model_schema, parse_page_token
from apt_detection_agent.environment.tools.registry import MEMORY_TOOLS, model_tools
from apt_detection_agent.models.messages import chat_messages, conversation_messages, load_prompt, tool_definitions
from apt_detection_agent.utils.configuration import ablation_settings, agent_defaults, context_budgets, context_settings, summary_target_tokens
from apt_detection_agent.utils.storage import canonical, digest


STATE_RECORD_KEYS = {"notes": "note_id", "alerts": "alert_id", "related_cases": "case_id", "open_questions": "task_id", "nodes": "node_uuid", "obligations": "obligation_id"}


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
                for k in ("focus_case", "current_task", "notes", "alerts", "related_cases", "open_questions", "materials", "obligations", "detector_queries")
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
                        if value == old and not (group == "scope" and key == "loop_control" and value):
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
    records = state.get("records", [])
    records, detector_meta = compact_anomaly_records(records)
    result.setdefault("payload", {})["records"] = records
    if detector_meta:
        result["payload"]["detector_meta"] = detector_meta
    investigation = {
        k: state.get(k, None if k in {"focus_case", "current_task"} else [])
        for k in ("focus_case", "current_task", "notes", "alerts", "related_cases", "open_questions", "materials", "obligations", "detector_queries")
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




def compact_anomaly_records(records):
    """提取同批异常卡的公共检测器元数据，消除逐卡重复样板字段。"""
    if not isinstance(records, list) or len(records) <= 1 or not all(isinstance(r, dict) and r.get("kind") == "anomaly" for r in records):
        return records, None
    shared_fields = ("detector_id", "granularity", "anomaly_view", "visible_until_exclusive", "is_anomalous", "threshold", "observation", "known_limits")
    meta = {}
    for field in shared_fields:
        values = [r[field] for r in records if field in r]
        if len(values) == len(records) and all(v == values[0] for v in values):
            meta[field] = values[0]
    if not meta:
        return records, None
    compacted = [{k: v for k, v in r.items() if k not in meta} for r in records]
    return compacted, meta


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


def citable_evidence_view(node_uuid, records):
    """从本次交付的证据成员生成指定节点的引用与精确回读入口。"""
    members = {}
    for record in records:
        if record.get("kind") != "evidence" or node_uuid not in record.get("node_uuids", ()):
            continue
        body = record["observation"]
        neighbor = next((row for row in body.get("neighbors", ()) if row["entity"]["node_uuid"] == node_uuid), None)
        if neighbor:
            selectors = [{"neighbor_uuid": node_uuid}]
        else:
            selectors = [{"event_id": row["event_id"]} for row in body.get("events", ()) if node_uuid in (row["src_uuid"], row["dst_uuid"])]
            if not selectors and any(row["node_uuid"] == node_uuid for row in body.get("entities", ())):
                selectors = [{"node_uuid": node_uuid}]
        record_id = record["record_id"]
        for selector in selectors:
            members[(record_id, *selector.items())] = {
                "tool_name": "read_detail", "arguments": {"ref": {"kind": "member", "id": record_id, "member": selector}},
            }
    return {"node_uuid": node_uuid, "members": list(members.values())}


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
        self.context_capacity = self.model_context.get("context_window", token_budget + 1) - self.model_context.get("safety_margin_tokens", 0)
        self.input_fill_ratio = self.model_context.get("input_fill_ratio", limits["input_fill_ratio"])
        if not 0 < self.input_fill_ratio <= 1:
            raise ValueError("context.input_fill_ratio must be in (0, 1]")
        self.estimate_bytes_per_token = self.model_context.get("estimate_bytes_per_token", limits["estimate_bytes_per_token"])
        if type(self.estimate_bytes_per_token) not in (int, float) or not isfinite(self.estimate_bytes_per_token) or self.estimate_bytes_per_token <= 0:
            raise ValueError("estimate_bytes_per_token must be finite and positive")
        self._history_cache = {}
        self._tool_cache = None
        self.reviewer_agent_enabled = ReviewerAgentConfig().enabled and not self.ablations["no_reviewer_agent"]
        self.message_counter = message_counter
        self.count = token_counter or (lambda text: len(text.encode("utf-8")))

    @property
    def hard_input_limit(self):
        """计算仍能为模型输出保留至少一个 token 的输入上限。"""
        return self.context_capacity - 1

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
            if last.get("status") == "ok" and last.get("page"):
                describe_page(last["page"], last.get("tool_name") or (latest_query or {}).get("tool"))
            for key in ("artifact_refs", "state_version_before", "state_version_after", "usage", "evidence_card_ids", "anomaly_card_ids"):
                last.pop(key, None)
            if record_rows:
                last["payload"] = {k: v for k, v in last.get("payload", {}).items() if k != "records"}
            action = (latest_query or {}).get("resolved_action") or {}
            arguments = action.get("arguments", {})
            if action.get("tool_name") == "read_memory" and arguments.get("operation") == "evidence" and last["status"] == "ok":
                last["payload"]["citable_evidence"] = citable_evidence_view(arguments["node_uuid"], record_rows)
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
                "detector_discovery": ({} if self.ablations["no_detector"] else detector_discovery(memory, observation, registry)),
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
        delta = not _prepared.get("snapshot_only") and bool(memory.public_state) and memory.initial_message is not None and not self.ablations["no_action_history"]
        public = json.loads(self.formatter.format(body, system, previous_state=memory.public_state if delta else None)[-1]["content"])
        if memory.initial_message is None and latest_query and latest_query.get("tool") == "advance_time":
            public["observation"].update(model_view({"status": latest_query["status"], "feedback": latest_query["feedback"], "window_transition": {"status": "opened", "previous": {"visible_until_exclusive": latest_query["visible_until_exclusive"]}, "current": {"visible_until_exclusive": now}}}))
        current = json.dumps(public, ensure_ascii=False, separators=(",", ":"))
        previous = _prepared["history"]
        declared_tools = _prepared["declared_tools"]
        generation_options = {"thinking": False} if ((latest_query or {}).get("requested_decision") or {}).get("retry_without_thinking") else {}

        def render(content, history):
            """复用当前状态、原生调用配对和完整输入计数。"""
            prefix = history["messages"]
            if not self.ablations["no_context_deduplication"]:
                prefix = deduplicate_history_results(prefix, public, self._history_cache.setdefault("parsed", {}))
            formatted, delivered = conversation_messages(
                system, None if self.ablations["no_action_history"] else memory.initial_message, prefix,
                None if self.ablations["no_action_history"] else (latest_query or {}).get("model_message"),
                content, history.get("history_summary", []),
            )
            tokens = self.message_counter(formatted, tools=declared_tools, **generation_options) if self.message_counter else self.count(canonical({"messages": formatted, "tools": declared_tools}))
            return formatted, delivered, tokens

        messages, delivery, actual = render(current, previous)
        target = int(self.token_budget * min(self.input_fill_ratio, self.compaction["trigger_ratio"]))
        protected = max(1, self.compaction["keep_recent_decisions_after_compact"])
        if (
            actual > target and len(previous.get("history", ())) > protected
            and protected < self.compaction["keep_recent_decisions"] and not self.ablations["no_history_compaction"]
        ):
            lean = history_view(memory, None, False, self._history_cache, keep_recent=protected)
            if lean["bytes"] < previous["bytes"]:
                fitted_messages, fitted_delivery, fitted_tokens = render(current, lean)
                if fitted_tokens < actual:
                    previous = lean
                    messages, delivery, actual = fitted_messages, fitted_delivery, fitted_tokens
        # 只在分页已缩至最小且输出受挤压时重新构造完整状态，保留最新调用与反馈。
        if page_limit == 1 and actual > self.token_budget and previous["messages"] and not _prepared.get("snapshot_only"):
            reduced = {**previous, "messages": [], "bytes": 0}
            prepared = {**_prepared, "history": reduced, "snapshot_only": True}
            return self._finish_candidate({**candidate, "prepared": prepared})
        before_fragment_tokens = actual
        fragment_args = ((latest_query or {}).get("resolved_action") or {}).get("arguments", (latest_query or {}).get("arguments") or {})
        reading = (latest_query or {}).get("tool") == "read_detail" and "fragment" in (last or {}).get("payload", {}) and (last or {}).get("status") == "ok"
        fragment_limit = self.token_budget if _prepared.get("accept_below_hard") else target
        if (last or {}).get("status") == "ok" and (record_rows or last.get("payload", {}).get("scores")):
            fragment_limit = min(fragment_limit, int(self.token_budget * self.compaction["trigger_ratio"]))
        evidence_only = not reading and _prepared.get("accept_below_hard") and actual <= self.token_budget
        if reading or (page_limit == 1 and actual > fragment_limit and "read_detail" in registry.specs):
            public = json.loads(messages[-1]["content"])
            observed = public["observation"]
            payload = observed["payload"]

            def measure():
                """重新序列化实际消息并计入工具模板。"""
                nonlocal messages, delivery
                content = json.dumps(public, ensure_ascii=False, separators=(",", ":"))
                messages, delivery, tokens = render(content, previous)
                return tokens

            if reading:
                text, saved = fragment_text(preview, fragment_args)
                ref = fragment_args["fragment_ref"]
                path = fragment_args.get("path", [])
                start = fragment_args.get("offset", 0)

                def show(end):
                    """展示半开区间，并实测包含续读参数的请求大小。"""
                    payload["fragment"] = {"fragment_ref": ref, "path": path, "start": start, "end_exclusive": end,
                                           "total": len(text), "json_text": text[start:end],
                                           **({"next_read": fragment_read(ref, path, end)} if end < len(text) else {"page_status": "last_page"})}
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
                    if key in {"payload", "fragment", "citable_evidence"}:
                        continue
                    if group is observed and key in {"page", "feedback", "status"}:
                        if key == "page":
                            for field in ("displayed_ranges", "undisplayed_ranges", "read_focus_records", "excluded_intervals"):
                                if field in value:
                                    slot(value, field)
                        continue
                    if group is public["scope"] and key == "loop_control":
                        continue
                    if evidence_only and (group is not payload or key not in {"records", "scores"}):
                        continue
                    if key in {"current_task", "focus_case", "action"} and isinstance(value, dict):
                        for field in value:
                            slot(value, field)
                    else:
                        slot(group, key)
            for size, parent, key in sorted(slots, key=lambda item: -item[0]):
                if actual <= target:
                    break
                if key not in parent:
                    continue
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
                    payload.pop("citable_evidence", None)
                    record_rows, cards = [], {}
                if parent is payload and key in {"records", "scores", "distribution"}:
                    page = observed.get("page")
                    if page:
                        for field in ("read_focus_records", "newly_displayed_members", "displayed_ranges", "undisplayed_ranges"):
                            page.pop(field, None)
                        page["records_deferred"] = True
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
            if reading and actual <= self.hard_input_limit:
                limit = target if actual < target else max(actual, self.token_budget)
                low, high, best = start + 1, len(text), start + 1
                while low <= high:
                    end = (low + high) // 2
                    if show(end) <= limit:
                        best, low = end, end + 1
                    else:
                        high = end - 1
                actual = show(best)
                # 只有区间完整覆盖卡片后才登记其原始成员。
                interval_key = fragment_coverage_key(ref, path)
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
        if actual > self.token_budget and page_limit == 1 and previous.get("history_summary"):
            # 最后才把可回读的交接摘要移出当前请求。
            reduced = {**previous, "history_summary": []}
            compact_messages, compact_delivery, compact_count = render(messages[-1]["content"], reduced)
            if compact_count < actual:
                messages, delivery, actual = compact_messages, compact_delivery, compact_count
        if actual > self.hard_input_limit:
            sections = json.loads(messages[-1]["content"])
            counts = {k: self.count(canonical(v)) for k, v in sections.items()}
            counts.update(system=self.count(system), tools=self.count(canonical(declared_tools)), retained_prefix=self.count(canonical(messages[1:-1])))
            raise ContextBudgetExceeded(f"Required input {actual} leaves no room for output within {self.context_capacity} tokens; section token counts excluding template overhead: {counts}", actual)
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
            **generation_options,
            "available_tool_names": sorted(t["name"] for t in tools),
            "current_detector_query_required": needs_detector,
            "decision_schema": model_schema(tools),
            "memory_decision_schema": model_schema([t for t in all_tools if t["name"] in MEMORY_TOOLS]),
            "memory_version": memory.version,
            "visible_until_exclusive": now,
            "window": copy.deepcopy(window),
            "focus_case_id": focus,
            "included_record_ids": sorted(included),
            "body": body,
            "messages": messages,
            "tools": declared_tools,
            "serialized_token_count": actual,
            "token_budget": self.hard_input_limit,
            "before_fragment_tokens": before_fragment_tokens,
        }
        preferred_output = self.model_context.get("max_output_tokens")
        if preferred_output is not None and actual + preferred_output > self.context_capacity:
            context["max_output_tokens"] = self.context_capacity - actual
        delivered = json.loads(messages[-1]["content"])
        observed_result = delivered.get("observation", {})
        projected = observed_result.get("payload") or {}
        overview = projected.get("overview") or {}
        directory = overview.get("flow_distribution") or {}
        if directory.get("result_ref") and isinstance(projected.get("distribution"), list) and len(projected["distribution"]) == min(directory["groups"], observation["tool_limits"]["read_detail"]["record_members_per_page"]):
            pending_pages["overview:" + directory["result_ref"]] = [[1, 1]]
        page = (last or {}).get("page", {})
        nav = observed_result.get("page") or {}
        if (last or {}).get("status") == "ok" and (nav.get("page_status") or nav.get("next_read")) and (not nav.get("reused") or "total" in page):
            cursor = page.get("next_page_token") or ((latest_query or {}).get("resolved_action") or {}).get("arguments", {}).get("page_token")
            identity = parse_page_token(cursor)[0] if cursor else page.get("query_id")
            if identity:
                environment_receipt["page_navigation"] = (identity, {k: nav[k] for k in ("start", "end", "total", "page_status", "next_read", "records_deferred") if k in nav})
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
        if payload.get("selection", {}).get("selected_ref"):
            limits = observation.get("tool_limits") or agent_defaults()["tool_limits"]
            high = min(high, limits["read_detail"]["record_members_per_page"])
        estimate = self.build(observation, memory, registry, result_presenter=result_presenter, page_limit=high, _prepared=prepared, _estimate=True)
        target = int(self.token_budget * min(self.input_fill_ratio, self.compaction["trigger_ratio"]))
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
        rules += "\n" + load_prompt("review_enabled" if self.reviewer_agent_enabled else "review_disabled").strip()
        collections = ", ".join(f"{field} by {key}" for field, key in STATE_RECORD_KEYS.items() if field != "nodes")
        protocol = load_prompt("state_protocol").replace("{{collections}}", collections)
        return load_prompt("system").replace("{{component_rules}}", rules).replace("{{state_protocol}}", protocol)

    def build_compaction(self, observation, memory, registry, *, result_presenter=None, window_boundary=False, allow_summary_only=False, retry_context=None, target=None, shrink_output_retry=False):
        """合并累计摘要、可回读动作和本批涉及的正式调查状态。"""
        covered = memory.summaries.get("history", {}).get("count", 0)
        summaries = memory.summaries.get("history", {}).get("segments", [])
        end = len(memory.queries) - (1 if window_boundary else max(1, self.compaction["keep_recent_decisions_after_compact"]))
        recent_start = len(memory.queries) - self.compaction["keep_recent_decisions"]
        feedback = None
        if retry_context is not None:
            actions = retry_context["body"]["actions"]
            end = covered + len(actions)
            feedback = retry_context["messages"][-1]["content"]
            if shrink_output_retry and len(actions) > 1:
                end = covered + max(1, len(actions) // self.compaction["batch_shrink_factor"])
            elif shrink_output_retry and len(actions) == 1:
                action = actions[0]
                text = action.get("action_json_text")
                if text is None:
                    text = canonical(model_view(action))
                start, total = action.get("start", 0), action.get("total", len(text))
                if len(text) > 1:
                    clipped = text[:max(1, len(text) // self.compaction["batch_shrink_factor"])]
                    fitted = self._fit_action_fragment(retry_context["body"], action["decision_id"], clipped, start, total, feedback, target)
                    if fitted is not None:
                        return fitted, covered, covered
                    return None
            if len(actions) == 1 and "action_json_text" in actions[0]:
                fragment = actions[0]
                fitted = self._fit_action_fragment(
                    retry_context["body"], fragment["decision_id"], fragment["action_json_text"],
                    fragment["start"], fragment["total"], feedback, target,
                )
                if fitted is None:
                    return None
                return fitted, covered if fitted["body"]["scope"]["next_action_offset"] else end, covered
        if end <= covered and (not allow_summary_only or not any(row["text"] for row in summaries)):
            return None
        end = max(covered, end)
        previous_scope = summaries[-1]["scope"] if summaries else {}
        keep_continuation_evidence = previous_scope.get("next_action_keeps_evidence", False)
        continuing = bool(previous_scope.get("next_action_offset"))
        actions = [
            summary_action(
                history_entry(query, index, len(memory.queries)), query,
                keep_continuation_evidence if continuing and index == covered else index >= recent_start,
                not self.ablations["no_memory_retrieval"] and query.get("call_id") in memory._query_receipts,
            )
            for index, query in enumerate(memory.queries[covered:end], start=covered)
        ]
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
                    elif name == "notes":
                        row = memory.ledger.note_view(row, memory)
                    elif name == "alerts":
                        row = {k: row[k] for k in ("alert_id", "case_id", "status", "summary") if k in row}
                    referenced.append((key, name, row))
            bounds = []
            for key in refs.intersection(memory.evidence) | refs.intersection(memory.anomalies):
                card = memory.evidence.get(key) or memory.anomalies[key]
                if card.get("event_time_min") is not None:
                    bounds.append(card)
            bounds.extend(row["scope"] for row in summaries if row["scope"].get("event_time_min") is not None)
            coverage_end = covered + count
            coverage_start = max(memory.window_start_index, coverage_end - self.compaction["keep_recent_decisions"])
            coverage = memory.ledger.handoff_coverage(memory.queries[coverage_start:coverage_end])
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
                        "detector_discovery": ({} if self.ablations["no_detector"] else detector_discovery(memory, observation)),
                        "query_coverage": compact_query_coverage(coverage),
                    },
                    "retained_memory": retained,
                    "relevant_summaries": [{"scope": row["scope"], "summary": row["text"]} for row in summaries],
                    "actions": batch,
                }, feedback, target=target,
            )
            body = context["body"]
            start = summaries[-1]["scope"].get("next_action_offset", 0) if summaries else 0
            if start and count > 1:
                count = 1
                continue
            if count == 1 and (start or context["serialized_token_count"] > self.compaction_input_limit):
                text = canonical(model_view(batch[0]))
                context = self._fit_action_fragment(body, batch[0]["decision_id"], text[start:], start, len(text), feedback, target)
                if context is None:
                    return None
                if context["body"]["scope"]["next_action_offset"]:
                    return context, covered, covered
            if context["serialized_token_count"] <= self.compaction_input_limit:
                # 当前状态逐项按完整请求实测装入，原记录可独立回读。
                for key, name, row in sorted(referenced):
                    enriched = copy.deepcopy(context["body"])
                    enriched["retained_memory"].setdefault(name, []).append(row)
                    candidate = self.compaction_input(enriched, feedback, target=target)
                    if candidate["serialized_token_count"] <= self.compaction_input_limit:
                        context = candidate
                return context, covered + count, covered
            if not count:
                return None
            count //= self.compaction["batch_shrink_factor"]
        return None

    def _fit_action_fragment(self, body, decision_id, text, start, total, feedback, target):
        """按完整请求预算截取动作前缀，并记录相对原动作的续接位置。"""
        low, high, fitting = 1, len(text), None
        keep_evidence = body["scope"].get("next_action_keeps_evidence", False) or "delivered_evidence" in body["actions"][0]
        while low <= high:
            length = (low + high) // 2
            stop = start + length
            fragment = {"decision_id": decision_id, "start": start, "end_exclusive": stop,
                        "total": total, "action_json_text": text[:length]}
            scope = {**body["scope"], "next_action_offset": stop if stop < total else 0}
            if stop < total and keep_evidence:
                scope["next_action_keeps_evidence"] = True
            else:
                scope.pop("next_action_keeps_evidence", None)
            candidate = self.compaction_input({**body, "actions": [fragment], "scope": scope}, feedback, target=target)
            if candidate["serialized_token_count"] <= self.compaction_input_limit:
                fitting, low = candidate, length + 1
            else:
                high = length - 1
        return fitting

    @property
    def compaction_input_limit(self):
        """返回包含提示词与消息包装的摘要输入上限。"""
        return min(self.compaction["max_input_tokens"], self.hard_input_limit)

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
        keep = self.compaction["keep_recent_decisions"]
        scope = recent_scope(body["scope"], keep)
        if "previous_summary" in body:
            scope = {k: v for k, v in scope.items() if k not in ("query_coverage", "coverage_view")}
        visible = {**body, "scope": scope}
        if body.get("relevant_summaries"):
            seen = {canonical({k: v for k, v in row.items() if k != "repeated_query_refs"}) for row in scope.get("query_coverage", [])}
            summaries = []
            for summary in body["relevant_summaries"]:
                prior = recent_scope(summary["scope"], keep)
                summary = {**summary, "scope": prior}
                if prior.get("coverage_window") == scope.get("coverage_window") and prior.get("query_coverage"):
                    coverage = []
                    for row in prior["query_coverage"]:
                        key = canonical({k: v for k, v in row.items() if k != "repeated_query_refs"})
                        if key not in seen:
                            coverage.append(row)
                            seen.add(key)
                    summary = {**summary, "scope": {**prior, "query_coverage": coverage}}
                summaries.append(summary)
            visible = {**visible, "relevant_summaries": summaries}
        if body.get("actions") and not self.ablations["no_context_deduplication"]:
            visible = {**visible, "actions": compact_summary_actions(body["actions"])}
        messages = self.formatter.format(visible, system.strip())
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
            "max_output_tokens": min(self.compaction["max_output_tokens"], max(1, self.context_capacity - actual)),
        }
        return context


def recent_scope(scope, keep):
    """仅投影最近查询的最新页回执，原始交付范围仍由账本维护。"""
    if not scope.get("query_coverage") or keep is None:
        return scope
    rows = scope["query_coverage"]
    if not keep:
        return {**scope, "query_coverage": []}
    latest = {}
    for index, row in enumerate(rows[-keep:]):
        page = row.get("page") or {}
        action = row.get("action") or {}
        cursor = action.get("arguments", {}).get("page_token") or page.get("next_page_token")
        # 没有分页游标的历史回执可能只含引用，不能凭引用合并不同交付范围。
        key = (action.get("tool_name"), cursor.partition(":")[0], page.get("unit")) if isinstance(cursor, str) else index
        latest.pop(key, None)
        latest[key] = row
    if len(latest) == len(rows) and "action" not in rows[0]:
        return scope
    return {**scope, "query_coverage": list(latest.values()), "coverage_view": "Recent page receipts only. Deferred records are not displayed evidence."}


def compact_query_coverage(rows):
    """归并同范围和同展示状态的查询，保留原调用引用。"""
    unique = {}
    for row in rows:
        key = canonical({k: v for k, v in row.items() if k != "query_ref"})
        if key in unique:
            unique[key].setdefault("repeated_query_refs", []).append(row["query_ref"])
        else:
            unique[key] = dict(row)
    return list(unique.values())


def summary_action(action, query, keep_evidence, has_receipt):
    """沿用实际交付回执，把摘要动作中的聊天副本换成定位及少量近期证据。"""
    projected = {key: value for key, value in action.items() if key != "messages"}
    if has_receipt:
        projected["query_ref"] = query["call_id"]
    if not keep_evidence or query.get("status") != "ok":
        return projected
    for message in query.get("public_messages", ()):
        if message.get("role") not in {"tool", "user"}:
            continue
        observation = json.loads(message["content"]).get("observation", {})
        records = observation.get("payload", {}).get("records", [])
        if isinstance(records, list):
            evidence = [record for record in records if record.get("kind") == "evidence"]
            if evidence:
                projected["delivered_evidence"] = evidence
    return projected


def compact_summary_actions(actions):
    """在摘要视图内折叠连续重复拒绝，以及完全相同的证据正文。"""
    grouped = []
    previous_failure = None
    for action in actions:
        feedback = action.get("feedback") or {}
        failure = None
        if action.get("status") in {"invalid", "not_ready"}:
            failure = canonical([action.get(key) for key in ("case_id", "tool", "arguments", "status", "visible_until_exclusive")]
                                + [feedback.get(key) for key in ("code", "field", "message")])
        if failure is not None and failure == previous_failure:
            grouped[-1] = {**action, "repeat_count": grouped[-1].get("repeat_count", 1) + 1}
        else:
            grouped.append(action)
        previous_failure = failure
    seen_evidence = set()
    for index, action in enumerate(grouped):
        if "delivered_evidence" not in action:
            continue
        retained = []
        for card in action["delivered_evidence"]:
            signature = evidence_body_signature(card, body_only=True)
            if signature is None or signature not in seen_evidence:
                retained.append(card)
            if signature is not None:
                seen_evidence.add(signature)
        grouped[index] = {**action, "delivered_evidence": retained}
    return grouped


def detector_discovery(memory, observation, registry=None):
    """按当前整窗、无限定实体的实际查询展示各来源交付进度及跨检测器重合实体。"""
    overview = observation.get("detector_overview", {})
    spec = registry.specs.get("query_detector") if registry else None
    discovery_fields = spec.input_schema["oneOf"][0]["properties"] if spec else {}
    state = {}
    for detector in observation.get("catalog", []):
        if not detector.get("ready"):
            continue
        detector_id = detector["detector_id"]
        entry = {**overview.get(detector_id, {}), "delivery": "unqueried"}
        first = entry.get("first_candidate")
        if first:
            preview = {key: first[key] for key in ("score", "first_node_uuid") if key in first}
            if spec:
                arguments = {"detector_id": detector_id, "time": "current"}
                if "information_need" in discovery_fields:
                    arguments["information_need"] = "Retrieve the highest-ranked anomaly in this window for inspection."
                preview["inspect"] = {"tool_name": "query_detector", "arguments": arguments}
            entry["first_candidate"] = preview
        state[detector_id] = entry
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
    overlaps = overview.get("cross_detector_overlaps", [])
    if overlaps:
        limit = (observation.get("tool_limits") or agent_defaults()["tool_limits"])["read_detail"]["record_members_per_page"]
        state["cross_detector_overlaps"] = overlaps[:limit]
        if len(overlaps) > limit:
            state["cross_detector_overlap_total"] = len(overlaps)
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
        if not arguments.get("page_token") and arguments.get("time_range") == interval:
            return True
    return False


def history_view(memory, last, disabled, cache=None, *, keep_recent=None):
    """增量保存原始摘要单元，工作消息另行清理过期正文而不覆盖交付原文。"""
    if disabled:
        return {"history": [], "messages": [], "bytes": 0}
    summary = memory.summaries.get("history")
    covered = summary["count"] if summary else 0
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
        result["history_summary"] = [{"scope": recent_scope(row["scope"], keep_recent), "summary": row["text"]} for row in summary["segments"]]
    return result


def clear_history_result(query):
    """把已消费成功查询改为可回读目录，保留原生消息配对和原始范围。"""
    if query.get("status") != "ok" or query.get("tool") not in {
        "query_detector", "query_entity_events", "read_audit_events", "read_detail", "search_observed_entities", "read_memory",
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
        cleared_fields = {"records", "events", "entities", "neighbors", "scores", "node_uuids", "edge_ids", "overview", "lineage", "peers", "distribution", "detector_queries", "detector_meta", "citable_evidence"}
        projected = {key: value for key, value in payload.items() if key not in cleared_fields}
        projected.update(records=locators, history_body="cleared_after_delivery")
        fragment = projected.get("fragment")
        if isinstance(fragment, dict) and "json_text" in fragment:
            projected["fragment"] = {key: value for key, value in fragment.items() if key != "json_text"}
            projected["fragment"]["shown_characters"] = len(fragment["json_text"])
        for key in ("events", "entities", "neighbors", "scores", "node_uuids", "edge_ids", "distribution"):
            if key in payload and isinstance(payload[key], list):
                projected[key + "_count"] = len(payload[key])
        body = {**body, "observation": {**observed, "payload": projected}}
        messages.append({**message, "content": canonical(body)})
    return messages


def deduplicate_history_results(messages, latest, cache, *, body_only=False):
    """只精确去重观察正文，保留每次调用、状态、分页以及正式状态增量。"""
    records = latest.get("observation", {}).get("payload", {}).get("records", [])
    records = list(records) if isinstance(records, list) else []
    materials = latest.get("investigation", {}).get("materials", [])
    if isinstance(materials, list):
        records.extend(row["record"] for row in materials if isinstance(row, dict) and isinstance(row.get("record"), dict))
    latest_call = latest.get("observation", {}).get("call_id")
    seen = {}
    for row in records:
        signature = evidence_body_signature(row, body_only=body_only)
        if signature is not None:
            seen[signature] = latest_call
    result = []
    for message in reversed(messages):
        if message.get("role") not in {"tool", "user"}:
            result.append(message)
            continue
        identity = id(message)
        if identity not in cache:
            try:
                body = json.loads(message["content"])
            except (TypeError, ValueError):
                body = {}
            if not isinstance(body, dict):
                body = {}
            observed = body.get("observation", {})
            rows = observed.get("payload", {}).get("records", [])
            signatures = [(evidence_body_signature(row, body_only=body_only), row.get("record_id") if isinstance(row, dict) else None) for row in rows] if isinstance(rows, list) else []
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
                updated.append({"record_id": record_id, **({k: row[k] for k in ("page", "coverage") if k in row} if body_only else {}),
                                "same_content_as": {"call_id": seen[signature]},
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


def evidence_body_signature(record, *, body_only=False):
    """只对有正文的原始记录取精确摘要，不把笔记或纯定位视为证据正文。"""
    if not isinstance(record, dict) or len(record) <= 1:
        return None
    key = record.get("record_id")
    if not isinstance(key, str) or not key.startswith(("EV-", "ANOM-")):
        return None
    if body_only:
        return digest([key, record["observation"]]) if "observation" in record else None
    return digest(record)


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
