"""按工具操作调度临时filter-agent，投影原文并维护可恢复材料定位。"""

from collections import Counter
from copy import deepcopy
import json
import logging
from pathlib import Path
import time

from apt_detection_agent.models.messages import chat_messages, load_prompt
from apt_detection_agent.agent.logging import attach_file_handler, detach_file_handler
from apt_detection_agent.agent.memory.records import model_view
from apt_detection_agent.environment.event_store import EventRecorder
from apt_detection_agent.environment.windows import Visibility
from apt_detection_agent.environment.tools.feedback import PublicValidationError, generation_error, action_feedback
from apt_detection_agent.environment.tools.interface import detail_arguments
from apt_detection_agent.utils.configuration import MethodPaths
from apt_detection_agent.utils.storage import atomic_json, canonical, digest


INFORMATION_NEED = {
    "type": "string",
    "minLength": 1,
    "pattern": r"\S",
    "description": "State the full evidence question: observed entity/relationship, unresolved distinction and relevant supporting or contrary observations. Do not presume maliciousness or require old-case indicators. Guides selection within the hard scope, not classification. Required initially; omit for exact reads and page_token-only continuation.",
}
COMPLETED = {
    "type": "object",
    "properties": {"status": {"const": "completed"}, "selected_indices": {"type": "array", "items": {"type": "integer", "minimum": 0}, "uniqueItems": True}},
    "required": ["status", "selected_indices"],
    "additionalProperties": False,
}
ISSUE_PARTS = ("Requirement excerpt: ", "; Current material: ", "; Specific obstacle: ")
CLARIFICATION = {
    "type": "object",
    "properties": {"status": {"const": "needs_clarification"}, "issue": {"type": "string", "minLength": 1}},
    "required": ["status", "issue"],
    "additionalProperties": False,
}


def valid_issue(issue, need):
    """核对英文澄清字段及原样需求摘录，不改变筛选索引语义。"""
    if not isinstance(issue, str) or not issue.startswith(ISSUE_PARTS[0]):
        return False
    quote, separator, remainder = issue[len(ISSUE_PARTS[0]):].partition(ISSUE_PARTS[1])
    material, obstacle_separator, obstacle = remainder.partition(ISSUE_PARTS[2])
    return bool(separator and obstacle_separator and quote.strip() and quote.strip() in need and material.strip() and obstacle.strip())


logger = logging.getLogger("apt_detection_agent.filter-agent")


def uses_selection(name, arguments):
    """按已确认操作区分需求筛选与精确原文读取。"""
    return (
        name == "query_detector" and not arguments.get("node_uuids")
        or name == "read_audit_events"
        or name == "search_observed_entities"
        or name == "read_memory" and arguments.get("operation") == "evidence" and "information_need" in arguments
    )


def route_specs(specs):
    """从唯一基础合同派生启用路由的schema，不复制工具定义。"""
    result = []
    for spec in specs:
        schema = deepcopy(spec.input_schema)
        branches = schema.get("oneOf", [])
        if spec.name in {"query_detector", "read_audit_events", "search_observed_entities"}:
            initial = branches[0]
            routed = deepcopy(initial)
            routed["properties"]["information_need"] = INFORMATION_NEED
            routed["required"] = [*routed.get("required", []), "information_need"]
            direct = deepcopy(initial)
            if spec.name == "query_detector":
                key = "node_uuids"
                direct["required"] = [*direct.get("required", []), key]
                routed["not"] = {"required": [key]}
            else:
                direct = None
            schema["oneOf"] = [routed, *([direct] if direct else []), *branches[1:]]
        if spec.name == "read_memory":
            for branch in branches[0]["oneOf"]:
                fields = branch.get("properties", {})
                if fields.get("operation", {}).get("const") == "evidence":
                    fields["information_need"] = {**INFORMATION_NEED, "description": "Optional evidence question. Omit for exact retrieval; supply it to select relevant saved members within the same node, time and relation scope."}
        output = deepcopy(spec.output_schema)
        if spec.name == "read_memory":
            output["properties"]["selection"] = {"type": "object"}
        if spec.name in {"query_detector", "read_audit_events", "search_observed_entities", "read_detail"}:
            for branch in output.get("oneOf", [output]):
                branch.setdefault("properties", {})["selection"] = {"type": "object"}
                if spec.name == "read_detail":
                    branch["properties"]["processing"] = {"type": "object"}
        description = spec.description
        if spec.name == "read_memory":
            description += ' For operation="evidence", supply information_need to filter saved members. Omit it for exact retrieval. Filtered results preserve original EV IDs. Copy resume_selection to finish screening this page, source_continuation to read the next source page, or raw_read to inspect the unfiltered page. Use only the arguments in the returned action.'
        if spec.name in {"query_detector", "read_audit_events", "search_observed_entities"}:
            description += " Semantic-selection source pages are filled against the filter-agent input token budget. Configured counts are backend read chunks, not a cap on the semantic candidate page; exact-ID reads retain their configured page sizes. "
            description += " Semantic-selection branches require information_need; information_need states the complete evidence question, including relevant context and counterevidence, without presuming the answer or replacing it with an abbreviation. Returned records preserve source facts; selection does not prove maliciousness or complete investigation. A partial selection preserves accepted earlier batches. Use source_page, selected_count and reading_progress to decide what remains unresolved. For resume_selection (this page), source_continuation (next source page) or raw_read (unfiltered page), call the indicated tool with only the fields inside its arguments. These are distinct actions; do not treat partial or empty delivery as complete coverage."
            description += " Repeating a completed selection returns a reuse receipt without repeating original members or advancing its cursor. Copy selection.source_continuation exactly to read new source members; raw_read only reopens the already produced page. excluded_event_counts counts omitted candidates by relation on a fully processed page, not absent source events."
        if spec.name == "query_entity_events":
            description += ' All operations bypass semantic selection and return deterministic inventories or bounded chronological pages. For a timeline continuation, submit only {"page_token":"<returned cursor>"}.'
        result.append(spec.model_copy(update={"input_schema": schema, "output_schema": output, "description": description}))
    return result


def candidates(payload, event_counts=None):
    """按来源的完整语义单位建立本页索引，不重新扫描底层事件。"""
    items = []
    for index, record in enumerate(payload.get("records", [])):
        if record.get("kind") != "evidence":
            items.append({"record_index": index, "unit": "record", "index": 0, "content": record})
            continue
        body = record["observation"]
        unit = "neighbors" if "neighbors" in body else "events" if body.get("events") else "entities"
        nodes = {n["node_uuid"]: n for n in body.get("entities", [])}
        events = {event["event_id"]: event for event in body.get("events", [])}
        for member_index, member in enumerate(body.get(unit, [])):
            content = {"record_id": record["record_id"], unit: member}
            if unit == "events":
                if event_counts is not None:
                    event_counts[member["relation"]] += 1
                content["entities"] = [nodes[n] for n in dict.fromkeys((member["src_uuid"], member["dst_uuid"])) if n in nodes]
            elif unit == "neighbors":
                content["events"] = [events[key] for key in member.get("event_ids", []) if key in events]
            items.append({"record_index": index, "unit": unit, "index": member_index, "content": content})
    return items


def project(payload, items, *, selection_view=True):
    """按选择映射复制原对象，补齐事件端点并声明非连续成员展示。"""
    grouped = {}
    for item in items:
        grouped.setdefault(item["record_index"], []).append(item)
    result = {k: deepcopy(v) for k, v in payload.items() if k != "records"}
    records = []
    for index, chosen in grouped.items():
        record = deepcopy(payload["records"][index])
        unit = chosen[0]["unit"]
        if unit != "record":
            body = record["observation"]
            body[unit] = [body[unit][item["index"]] for item in chosen]
            if unit == "neighbors":
                ids = {event for neighbor in body[unit] for event in neighbor.get("event_ids", [])}
                body["events"] = [e for e in body.get("events", []) if e["event_id"] in ids]
            if unit in {"events", "neighbors"}:
                endpoints = {n for e in body.get("events", []) for n in (e["src_uuid"], e["dst_uuid"])}
                if unit == "neighbors":
                    endpoints.update(n["entity"]["node_uuid"] for n in body[unit])
                body["entities"] = [n for n in body.get("entities", []) if n["node_uuid"] in endpoints]
            record["node_uuids"] = [n["node_uuid"] for n in body.get("entities", [])]
            record["edge_ids"] = [e["event_id"] for e in body.get("events", [])]
            for key in ("node_uuids", "edge_ids"):
                if key in body:
                    body[key] = record[key]
            record["page"] = {"unit": unit, "shown_count": len(chosen), "selection_view": selection_view}
            record.pop("coverage", None)
        records.append(record)
    result["records"] = records
    return result


class FilterAgent:
    """复用现有模型客户端处理候选页，并保存稳定原文和子调用产物。"""

    def __init__(self, policy, builder, output, config, *, shared=False):
        """绑定独立容量计数器和模型，材料位置只从实验根派生。"""
        self.policy, self.builder, self.config = policy, builder, config
        self.shared = shared
        self.paths = MethodPaths(Path(output), "filter-agent")
        self.sources = {}
        self.selection_progress = {}
        self.sequence = 0
        self.recorder = None
        self.handler = None
        self.resources = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "unknown_output_requests": 0, "policy_seconds": 0.0}
        self.system = load_prompt("filter_agent").strip()

    def collect_candidate_page(self, env, call, call_id, executor, raw):
        """按完整请求token容量合并底层读取块，超出容量的下一块留给查询续页。"""
        payload, page, evidence, anomalies = raw
        cap = env.task.tool_limits["read_detail"]["record_members_per_page"]
        while page.get("next_page_token"):
            context = self.request(call.arguments["information_need"], candidates(payload), scope={"source_page": page, "query": call.arguments, "visible_until_exclusive": env.page_queries[page["query_id"]]["visible_until"], "candidate_start": 0}, max_selected=cap)
            if context["serialized_token_count"] > self.builder.token_budget:
                break
            next_call = call.model_copy(update={"arguments": {**call.arguments, "page_token": page["next_page_token"]}})
            more, next_page, more_evidence, more_anomalies = env.execute_query(next_call, call_id, executor)
            combined = {**payload, "records": [*payload.get("records", []), *more.get("records", [])]}
            combined_page = {**next_page, "start": page["start"]}
            context = self.request(call.arguments["information_need"], candidates(combined), scope={"source_page": combined_page, "query": call.arguments, "visible_until_exclusive": env.page_queries[page["query_id"]]["visible_until"], "candidate_start": 0}, max_selected=cap)
            if context["serialized_token_count"] > self.builder.token_budget:
                break
            payload, page = combined, combined_page
            evidence = [*evidence, *more_evidence]
            anomalies = [*anomalies, *more_anomalies]
        return payload, page, evidence, anomalies

    def start(self, task):
        """初始化本次筛选的来源、进度和调用记录，不读取恢复状态。"""
        self.sources = {}
        self.selection_progress = {}
        self.sequence = 0
        self.handler = attach_file_handler(self.paths.logs / "debug.log", logger_name="apt_detection_agent.filter-agent")
        self.recorder = EventRecorder(self.paths.traces, task.run_id, {}, model_name=self.config["model_name"], model_context=self.builder.model_context)
        if not self.shared:
            self.policy.reset(task)

    def invoke(self, env, call, call_id, executor):
        """读取原候选页后按需求筛选，精确回读保持无模型的直接路径。"""
        if call.tool_name == "read_detail" and call.arguments.get("result_ref"):
            if call.arguments["result_ref"] in env.overview_groups:
                handler = executor
                return env.execute_query(call, call_id, handler)
            return env.execute_query(call, call_id, self.read_query)
        if not uses_selection(call.tool_name, call.arguments):
            return env.execute_query(call, call_id, executor)
        offset = env._page_token(call.arguments, tool_name=call.tool_name)
        if call.arguments.get("page_token"):
            identity = call.arguments["page_token"].rsplit(":", 1)[0]
            boundary = env.page_queries[identity]["visible_until"]
        else:
            boundary = env.visible_until
        key = digest([self.config, call.tool_name, {k: v for k, v in call.arguments.items() if k != "page_token"}, offset, boundary])
        if call.tool_name == "read_detail":
            key = digest([key, env._page_token(call.arguments, offset, call.tool_name)])
        cached = self.selection_progress.get(key)
        if cached and cached["complete"]:
            return self.reuse_selection(call, cached)
        if cached:
            previous = self.source(cached["source_ref"])
            payload, page, evidence, anomalies = deepcopy(previous["payload"]), deepcopy(previous["page"]), [], []
        else:
            raw = env.execute_query(call, call_id, executor)
            payload, page, evidence, anomalies = self.collect_candidate_page(env, call, call_id, executor, raw)
        ref = call_id
        path = self.paths.runtime / "materials" / f"{ref}.json"
        source = {"payload": payload, "page": page, "action": call.model_dump(), "visible_until_exclusive": boundary}
        atomic_json(path, source)
        self.sources[ref] = str(path.resolve())
        excluded = Counter()
        items = candidates(payload, excluded)
        selected_indices = list(cached["indices"]) if cached else []
        start = cached["processed"] if cached else 0
        start, feedback = self.select_batches(env, call, call_id, items, page, boundary, start, selected_indices, call.model_dump())
        complete = start == len(items)
        self.selection_progress[key] = {"indices": selected_indices, "processed": start, "source_ref": ref, "complete": complete}
        continuing = cached and call.arguments.get("page_token") and cached["processed"] < len(items)
        prior = len(cached["indices"]) if continuing else 0
        selected = []
        for position, index in enumerate(selected_indices):
            item = items[index]
            if complete and item["unit"] == "events":
                excluded[item["content"]["events"]["relation"]] -= 1
            if position >= prior:
                selected.append(item)
        shown = project(payload, selected)
        shown["selection"] = {
            "information_need": call.arguments["information_need"],
            "source_ref": ref,
            "source_scope": {k: v for k, v in call.arguments.items() if k not in {"page_token", "information_need"}},
            "source_page": deepcopy(page),
            "source_complete": not bool(page.get("next_page_token")),
            "reading_progress": {"processed": start, "candidate_count": len(items)},
            "selection_complete": complete,
            **({"excluded_event_counts": dict(+excluded)} if complete and +excluded else {}),
            "selected_count": len(selected),
            "reused_from": cached["source_ref"] if cached else None,
            "raw_read": {"tool_name": "read_detail", "arguments": detail_arguments({"result_ref": ref})},
            "source_continuation": {"tool_name": call.tool_name, "arguments": {"page_token": page["next_page_token"]}} if page.get("next_page_token") else None,
        }
        if not complete:
            offset = env._page_token(call.arguments)
            token = env._page_token(call.arguments, offset, call.tool_name)
            shown["selection"]["feedback"] = feedback
            shown["selection"]["resume_selection"] = {"tool_name": call.tool_name, "arguments": {"page_token": token}}
        selected_ref = ref + "-selected"
        selected_path = self.paths.runtime / "materials" / f"{selected_ref}.json"
        shown["selection"]["selected_ref"] = selected_ref
        atomic_json(selected_path, {**source, "payload": shown})
        self.sources[selected_ref] = str(selected_path.resolve())
        atomic_json(self.paths.predictions / "selection.json", {"sources": self.sources})
        delivery = {"next_page_token": page.get("next_page_token") if complete else token, "truncated": not complete or bool(page.get("next_page_token")), "unit": "candidate_page", "returned_members": len(selected), "continuation_tool": call.tool_name}
        return shown, delivery, evidence, anomalies

    def reuse_selection(self, call, cached):
        """同参同页只返回原结果定位与准确续页动作，不重新交付正文或推进游标。"""
        source = self.source(cached["source_ref"] + "-selected")
        shown = {k: deepcopy(v) for k, v in source["payload"].items() if k != "records"}
        shown["records"] = []
        selection = shown["selection"]
        selection.update(selected_count=0, reused_from=cached["source_ref"])
        continuation = selection["source_continuation"]
        message = "This identical frozen source page was already produced. No new source members were read and no original members are repeated. "
        message += (
            "To read the next source page, submit exactly " + canonical(continuation) + ". Replace the whole arguments object with the returned page_token-only arguments; do not resend operation, node_uuid, time or information_need. raw_read only reopens the already produced page."
            if continuation else "There is no next source page. Use raw_read for the original members or a directed query to investigate another question; this receipt does not establish benignness."
        )
        selection["feedback"] = {"code": "RESULT_REUSED", "message": message}
        page = {"next_page_token": source["page"].get("next_page_token"), "truncated": bool(continuation),
                "unit": "candidate_page", "returned_members": 0, "continuation_tool": call.tool_name}
        return shown, page, [], []


    def select_batches(self, env, call, call_id, items, page, boundary, start, selected_indices, requested_action):
        """按实际请求容量筛选完整成员，保留成功批次的全局位置。"""
        feedback = None
        cap = env.task.tool_limits["read_detail"]["record_members_per_page"]
        while start < len(items):
            end = len(items)
            while end > start:
                context = self.request(call.arguments["information_need"], items[start:end], scope={"source_page": page, "query": call.arguments, "visible_until_exclusive": boundary, "candidate_start": start}, max_selected=cap)
                if context["serialized_token_count"] <= self.builder.token_budget:
                    break
                end = start + (end - start) // 2
            try:
                if end == start:
                    empty = self.request(call.arguments["information_need"], [], scope={"source_page": page, "query": call.arguments, "visible_until_exclusive": boundary, "candidate_start": start}, max_selected=cap)
                    if empty["serialized_token_count"] > self.builder.token_budget:
                        raise PublicValidationError("LENGTH_LIMIT: requirement and query scope alone exceed filter-agent input capacity. Shorten information_need or narrow the query; raw_read remains available.")
                    raise PublicValidationError(f"LENGTH_LIMIT: the complete source candidate at zero-based offset {start} exceeds filter-agent input capacity. Use raw_read to inspect it, following fragment next_read when present.")
                decision = self.select(env, context, call_id, start)
                if decision["status"] == "needs_clarification":
                    feedback = decision
                    self.recorder.append("selection_interrupted", {"origin": "filter_agent", "feedback": feedback, "processed": start, "candidate_count": len(items), "parent_call_id": call_id})
                    break
                indices = decision["selected_indices"]
            except PublicValidationError as exc:
                feedback = action_feedback(exc, requested_action, boundary, tool_executed=True)
                self.recorder.append("selection_interrupted", {"origin": "tool_feedback", "feedback": feedback, "processed": start, "candidate_count": len(items), "parent_call_id": call_id})
                break
            selected_indices.extend(start + index for index in indices)
            start = end
        return start, feedback

    def request(self, need, items, feedback=None, scope=None, *, max_selected=None):
        """用filter-agent自己的模板计完整输入，去重批次实体并约束单批最大选出数。"""
        entity_catalog = {}
        compact_candidates = []
        for index, item in enumerate(items):
            content = item["content"]
            if isinstance(content, dict) and isinstance(content.get("entities"), list):
                entity_ids = []
                for entity in content["entities"]:
                    if isinstance(entity, dict) and isinstance(entity.get("node_uuid"), str):
                        entity_catalog.setdefault(entity["node_uuid"], entity)
                        entity_ids.append(entity["node_uuid"])
                if entity_ids:
                    content = {**content, "entities": entity_ids}
            compact_candidates.append({"candidate_index": index, "content": content})
        limit = min(max_selected, len(items)) if max_selected is not None else len(items)
        selection = {
            "candidate_count": len(items),
            "max_selected": limit,
            "valid_indices": list(range(len(items))),
            "index_rule": load_prompt("selection_index"),
        }
        payload = {"information_need": need, "selection_contract": selection, "scope": scope or {}}
        if entity_catalog:
            payload["entity_catalog"] = entity_catalog
        payload["candidates"] = compact_candidates
        body = model_view(payload)
        messages = chat_messages(self.system, body)
        if feedback:
            messages.append({"role": "user", "content": feedback})
        count = self.builder.message_counter(messages, thinking=False) if self.builder.message_counter else self.builder.count(canonical(messages))
        schema = deepcopy(COMPLETED)
        schema["properties"]["selected_indices"]["items"]["maximum"] = max(0, len(items) - 1)
        schema["properties"]["selected_indices"]["maxItems"] = limit
        return {"purpose": "material_selection", "thinking": False, "messages": messages, "decision_schema": {"oneOf": [schema, CLARIFICATION]}, "information_need": need, "max_output_tokens": self.builder.model_context["max_output_tokens"], "serialized_token_count": count, "candidate_count": len(items), "max_selected": limit}

    def select(self, env, context, parent, start):
        """记录有界格式纠正与真实用量，失败不会伪装为空选择。"""
        self.recorder.set_window(env.replay.sequence, env.manifest)
        for attempt in range(self.config["format_retry_limit"] + 1):
            if context["serialized_token_count"] > self.builder.token_budget:
                raise PublicValidationError("LENGTH_LIMIT: filter-agent correction exceeds input capacity; Narrow the source page.")
            ref = self.recorder.append("decision_start", {"context": context, "parent_call_id": parent, "candidate_start": start, "step_index": self.sequence})
            self.sequence += 1
            self.resources["requests"] += 1
            started = time.perf_counter()
            try:
                output = self.policy.act(context)
            except Exception as exc:
                self.resources["policy_seconds"] += time.perf_counter() - started
                self.recorder.append("execution_error", {"error": str(exc), "raw_response": getattr(self.policy, "last_raw_response", None), "policy_seconds": time.perf_counter() - started}, ref)
                self.recorder.append("decision_end", {"selection_accepted": False, "parent_call_id": parent}, ref)
                raise PublicValidationError("RUNTIME_ERROR: filter-agent model request failed: " + str(exc) + ". Review the service error before retrying this selection or use the supplied raw_read entry.") from exc
            charged = output.usage.get("input_tokens")
            self.resources["input_tokens"] += context["serialized_token_count"] if charged is None else charged
            self.resources["output_tokens"] += output.usage.get("output_tokens") or 0
            self.resources["unknown_output_requests"] += int(output.usage.get("output_tokens") is None)
            self.resources["policy_seconds"] += time.perf_counter() - started
            value = output.decision
            indices = value.get("selected_indices") if isinstance(value, dict) else None
            valid = isinstance(value, dict) and set(value) == {"status", "selected_indices"} and value["status"] == "completed" and isinstance(indices, list)
            valid = valid and len(indices) <= context.get("max_selected", context["candidate_count"]) and all(type(index) is int and 0 <= index < context["candidate_count"] for index in indices) and len(set(indices)) == len(indices)
            clarification = (isinstance(value, dict) and set(value) == {"status", "issue"}
                             and value["status"] == "needs_clarification" and valid_issue(value["issue"], context["information_need"]))
            reason = output.provider_metadata.get("finish_reason")
            valid = (valid or clarification) and reason != "length"
            self.recorder.append("llm", {"decision": value, "raw_response": output.raw_response, "usage": output.usage, "provider_metadata": output.provider_metadata, "accepted": valid, "policy_seconds": time.perf_counter() - started}, ref)
            self.recorder.append("decision_end", {"selection_accepted": valid, "parent_call_id": parent}, ref)
            logger.info("窗口%s｜filter-agent筛选｜父调用=%s｜输入/输出token=%s/%s｜通过=%s", env.replay.sequence, parent, charged, output.usage.get("output_tokens"), valid)
            if valid:
                return value if clarification else {"status": "completed", "selected_indices": sorted(indices)}
            feedback = generation_error(value) or load_prompt("selection_retry").replace("{{maximum_index}}", str(context["candidate_count"] - 1))
            if reason == "length":
                feedback = load_prompt("selection_length_retry")
            if feedback.startswith("RUNTIME_ERROR:"):
                raise PublicValidationError(feedback)
            context = {**context, "messages": [*context["messages"][:2], {"role": "user", "content": feedback}]}
            context["serialized_token_count"] = self.builder.message_counter(context["messages"], thinking=False) if self.builder.message_counter else self.builder.count(canonical(context["messages"]))
            if context["serialized_token_count"] > self.builder.token_budget:
                # 额外反馈装不下时保留完整原批次，格式合同仍在系统消息中。
                context["messages"] = context["messages"][:2]
                context["serialized_token_count"] = self.builder.message_counter(context["messages"], thinking=False) if self.builder.message_counter else self.builder.count(canonical(context["messages"]))
        raise PublicValidationError(feedback + " Allowed filter-agent attempts are exhausted; retry with a narrower source page.")

    def source(self, ref):
        """只读取本运行已登记的来源文件，不接受任意路径。"""
        if ref not in self.sources:
            if isinstance(ref, str) and ref.startswith("Q") and ":" in ref:
                raise PublicValidationError("INVALID_REFERENCE: a page cursor was used as a result reference; Continue the page using \"read_detail\" with " + json.dumps(detail_arguments({"page_token": ref})) + ".")
            raise PublicValidationError("INVALID_REFERENCE: the frozen result reference is unknown; Copy the returned \"raw_read\" action containing a structured group reference.")
        return json.loads(Path(self.sources[ref]).read_text())

    def read(self, env, arguments):
        """按原记录分页回读候选页，始终绕过filter-agent。"""
        source = self.source(arguments["result_ref"])
        items = candidates(source["payload"])
        offset = env._page_token(arguments)
        limit = env.task.tool_limits["read_detail"]["record_members_per_page"]
        end = min(offset + limit, len(items))
        page = {"start": offset + 1 if end > offset else 0, "end": end, "total": len(items), "unit": "source_members", "next_page_token": env._page_token(arguments, end) if end < len(items) else None, "truncated": end < len(items)}
        if page["next_page_token"]:
            page["next_read"] = {"tool_name": "read_detail", "arguments": detail_arguments({"page_token": page["next_page_token"]})}
        page["query_id"] = "raw:" + arguments["result_ref"]
        shown = project(source["payload"], items[offset:end], selection_view="selection" in source["payload"])
        if "selection" not in shown:
            shown["selection"] = {"view": "raw", "source_ref": arguments["result_ref"], "source_page": source["page"], "source_scope": source["action"]["arguments"]}
        return shown, page, [], []

    def read_query(self, env, call, call_id):
        """在原环境查询边界内绑定read_detail游标，避免继承父工具名称。"""
        return self.read(env, call.arguments)

    def present(self, env, result, limit, action=None):
        """只缩小已选原文的交付页，不重新调用filter-agent或丢失续读入口。"""
        shown = deepcopy(result)
        payload = shown["payload"]
        items = candidates(payload)
        if len(items) <= limit:
            return shown
        selection = payload["selection"]
        selected_ref = selection.get("selected_ref") or selection["source_ref"]
        offset = env._page_token(action["arguments"]) if action and action["arguments"].get("result_ref") else 0
        shown["payload"] = project(payload, items[:limit])
        shown["payload"]["selection"]["delivery_complete"] = False
        shown["page"] = {"start": offset + 1, "end": offset + limit, "total": selection.get("selected_count", shown.get("page", {}).get("total", len(items))), "unit": "selected_members", "next_page_token": env._page_token({"result_ref": selected_ref}, offset + limit, "read_detail"), "continuation_tool": "read_detail", "truncated": True}
        shown["page"]["next_read"] = {"tool_name": "read_detail", "arguments": detail_arguments({"page_token": shown["page"]["next_page_token"]})}
        return shown

    def close(self):
        """关闭子记录与独立服务，不关闭共享的主模型服务。"""
        try:
            if self.recorder:
                self.recorder.close()
                self.recorder = None
                atomic_json(self.paths.runtime / "run.json", {"model_name": self.config["model_name"], "status": "closed", "calls": self.sequence})
        finally:
            if self.handler is not None:
                detach_file_handler(self.handler)
                self.handler = None
            if not self.shared:
                self.policy.close()
