"""按工具操作调度临时mini-agent，投影原文并维护可恢复材料定位。"""

from copy import deepcopy
import json
import logging
from pathlib import Path
import time

from apt_detection_agent.agent.model_adapter import chat_messages
from apt_detection_agent.agent.logging import attach_file_handler, detach_file_handler
from apt_detection_agent.agent.memory.records import model_view
from apt_detection_agent.environment.event_store import EventRecorder
from apt_detection_agent.environment.tools.feedback import PublicValidationError, generation_error
from apt_detection_agent.utils.configuration import MethodPaths, resource_root
from apt_detection_agent.utils.storage import atomic_json, canonical, digest


INFORMATION_NEED = {
    "type": "string",
    "minLength": 1,
    "pattern": r"\S",
    "description": "The investigation information needed from these candidate results. State the behaviors, relationships, context and counterexamples to retain. Guides relevance selection only; does not expand the hard query scope or establish maliciousness. Required for an initial semantic-selection request; omit for exact ID reads and page_token-only continuation.",
}
SELECTION_SCHEMA = {
    "type": "object",
    "properties": {"selected_indices": {"type": "array", "items": {"type": "integer", "minimum": 0}, "uniqueItems": True}},
    "required": ["selected_indices"],
    "additionalProperties": False,
}
logger = logging.getLogger("apt_detection_agent.mini-agent")


def uses_selection(name, arguments):
    """按已确认操作区分需求筛选与精确原文读取。"""
    return (
        name == "query_detector" and not arguments.get("node_uuids")
        or name == "read_audit_events" and not arguments.get("event_ids")
        or name == "query_entity_events" and arguments.get("operation") in {"events", "neighbors"}
        or name == "search_observed_entities"
    )


def route_specs(specs):
    """从唯一基础合同派生启用路由的schema，不复制工具定义。"""
    result = []
    for spec in specs:
        schema = deepcopy(spec.input_schema)
        branches = schema.get("oneOf", [])
        if spec.name in {"query_detector", "read_audit_events", "query_entity_events", "search_observed_entities"}:
            initial = branches[0]
            routed = deepcopy(initial)
            routed["properties"]["information_need"] = INFORMATION_NEED
            routed["required"] = [*routed.get("required", []), "information_need"]
            direct = deepcopy(initial)
            if spec.name in {"query_detector", "read_audit_events"}:
                key = "node_uuids" if spec.name == "query_detector" else "event_ids"
                direct["required"] = [*direct.get("required", []), key]
                routed["not"] = {"required": [key]}
            elif spec.name == "query_entity_events":
                direct["properties"]["operation"] = {"const": "entities"}
                routed["properties"]["operation"] = {"enum": ["events", "neighbors"]}
            else:
                direct = None
            schema["oneOf"] = [routed, *([direct] if direct else []), *branches[1:]]
        if spec.name == "read_records":
            schema["oneOf"].insert(1, {
                "type": "object",
                "properties": {"result_ref": {"type": "string", "minLength": 1, "description": "Copy the original-result locator returned by a tool. Reads the unfiltered candidate page without mini-agent selection."}},
                "required": ["result_ref"],
                "additionalProperties": False,
            })
        output = deepcopy(spec.output_schema)
        if spec.name in {"query_detector", "read_audit_events", "query_entity_events", "search_observed_entities", "read_records"}:
            for branch in output.get("oneOf", [output]):
                branch.setdefault("properties", {})["selection"] = {"type": "object"}
                if spec.name == "read_records":
                    branch["properties"]["processing"] = {"type": "object"}
        description = spec.description
        if spec.name in {"query_detector", "read_audit_events", "query_entity_events", "search_observed_entities"}:
            description += " Semantic-selection branches require information_need. Returned records preserve source facts; selection does not prove maliciousness or complete investigation. Use supplied raw_read arguments to inspect unselected source content."
        if spec.name == "read_records":
            description += " Alternatively, result_ref reads an original unfiltered candidate result; copy raw_read arguments from a prior tool result."
        result.append(spec.model_copy(update={"input_schema": schema, "output_schema": output, "description": description}))
    return result


def candidates(payload):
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


class ToolRoute:
    """复用现有模型客户端处理候选页，并保存稳定原文和子调用产物。"""

    def __init__(self, policy, builder, output, config, *, shared=False):
        """绑定独立容量计数器和模型，材料位置只从实验根派生。"""
        self.policy, self.builder, self.config = policy, builder, config
        self.shared = shared
        self.paths = MethodPaths(Path(output), "mini-agent")
        self.sources = {}
        self.completed = {}
        self.sequence = 0
        self.recorder = None
        self.handler = None
        self.resources = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "unknown_output_requests": 0, "policy_seconds": 0.0}
        self.system = (resource_root() / "apt_detection_agent/prompts/mini_agent.text").read_text().strip()

    def start(self, task, state=None):
        """恢复与父检查点一致的来源索引、调用序号及模型状态。"""
        state = state or {}
        self.sources = deepcopy(state.get("sources", {}))
        self.completed = deepcopy(state.get("completed", {}))
        self.sequence = state.get("sequence", 0)
        self.resources.update(state.get("resources", {}))
        self.handler = attach_file_handler(self.paths.logs / "debug.log", logger_name="apt_detection_agent.mini-agent")
        self.recorder = EventRecorder(self.paths.traces, task.run_id, {}, state.get("trace_sequence"), model_name=self.config["model_name"], model_context=self.builder.model_context)
        if not self.shared:
            self.policy.reset(task)
        if state.get("policy_state") is not None and not self.shared:
            self.policy.restore(state["policy_state"], self.recorder.read())

    def invoke(self, env, call, call_id, executor):
        """读取原候选页后按需求筛选，精确回读保持无模型的直接路径。"""
        if call.tool_name == "read_records" and call.arguments.get("result_ref"):
            return env.execute_query(call, call_id, self.read_query)
        raw = env.execute_query(call, call_id, executor)
        if not uses_selection(call.tool_name, call.arguments):
            return raw
        payload, page, evidence, anomalies = raw
        ref = call_id
        path = self.paths.runtime / "materials" / f"{ref}.json"
        boundary = env.page_queries.get(page.get("query_id"), {}).get("visible_until", env.visible_until)
        source = {"payload": payload, "page": page, "action": call.model_dump(), "visible_until_exclusive": boundary}
        atomic_json(path, source)
        self.sources[ref] = str(path.resolve())
        items = candidates(payload)
        key = digest([self.config, call.tool_name, {k: v for k, v in call.arguments.items() if k != "page_token"}, page, boundary])
        cached = self.completed.get(key)
        selected_indices = list(cached["indices"]) if cached else []
        start = len(items) if cached else 0
        while start < len(items):
            end = len(items)
            while end > start:
                context = self.request(call.arguments["information_need"], items[start:end], scope={"source_page": page, "query": call.arguments, "visible_until_exclusive": boundary, "candidate_start": start})
                if context["serialized_token_count"] <= self.builder.token_budget:
                    break
                end = start + (end - start) // 2
            if end == start:
                raise PublicValidationError("LENGTH_LIMIT: one candidate exceeds mini-agent input capacity, narrow the query or source member page.")
            indices = self.select(env, context, call_id, start)
            selected_indices.extend(start + index for index in indices)
            start = end
        self.completed[key] = {"indices": selected_indices, "source_ref": ref}
        selected = [items[index] for index in selected_indices]
        shown = project(payload, selected)
        shown["selection"] = {
            "information_need": call.arguments["information_need"],
            "source_ref": ref,
            "source_scope": {k: v for k, v in call.arguments.items() if k not in {"page_token", "information_need"}},
            "source_page": deepcopy(page),
            "source_complete": not bool(page.get("next_page_token")),
            "reading_progress": {"processed": len(items), "candidate_count": len(items)},
            "selection_complete": True,
            "selected_count": len(selected),
            "reused_from": cached["source_ref"] if cached else None,
            "raw_read": {"tool_name": "read_records", "arguments": {"result_ref": ref}},
            "source_continuation": {"tool_name": call.tool_name, "arguments": {"page_token": page["next_page_token"]}} if page.get("next_page_token") else None,
        }
        selected_ref = ref + "-selected"
        selected_path = self.paths.runtime / "materials" / f"{selected_ref}.json"
        shown["selection"]["selected_ref"] = selected_ref
        atomic_json(selected_path, {**source, "payload": shown})
        self.sources[selected_ref] = str(selected_path.resolve())
        atomic_json(self.paths.predictions / "selection.json", {"sources": self.sources})
        delivery = {"next_page_token": page.get("next_page_token"), "truncated": bool(page.get("next_page_token")), "unit": "candidate_page", "returned_members": len(selected)}
        return shown, delivery, evidence, anomalies

    def request(self, need, items, feedback=None, scope=None):
        """用mini-agent自己的模板计完整输入，正常输出比例与主配置共用。"""
        body = model_view({"information_need": need, "scope": scope or {}, "candidates": [item["content"] for item in items]})
        messages = chat_messages(self.system, body)
        if feedback:
            messages.append({"role": "user", "content": feedback})
        count = self.builder.message_counter(messages, thinking=False) if self.builder.message_counter else self.builder.count(canonical(messages))
        return {"purpose": "material_selection", "thinking": False, "messages": messages, "decision_schema": SELECTION_SCHEMA, "max_output_tokens": self.builder.model_context["max_output_tokens"], "serialized_token_count": count, "candidate_count": len(items)}

    def select(self, env, context, parent, start):
        """记录有界格式纠正与真实用量，失败不会伪装为空选择。"""
        self.recorder.set_window(env.replay.sequence, env.manifest)
        for attempt in range(self.builder.compaction["retry_limit"] + 1):
            if context["serialized_token_count"] > self.builder.token_budget:
                raise PublicValidationError("LENGTH_LIMIT: mini-agent correction exceeds input capacity, narrow the source page.")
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
                raise
            charged = output.usage.get("input_tokens")
            self.resources["input_tokens"] += context["serialized_token_count"] if charged is None else charged
            self.resources["output_tokens"] += output.usage.get("output_tokens") or 0
            self.resources["unknown_output_requests"] += int(output.usage.get("output_tokens") is None)
            self.resources["policy_seconds"] += time.perf_counter() - started
            budget_ok = env.record_input_tokens(context["serialized_token_count"] if charged is None else charged)
            value = output.decision
            indices = value.get("selected_indices") if isinstance(value, dict) else None
            valid = isinstance(value, dict) and set(value) == {"selected_indices"} and isinstance(indices, list)
            valid = valid and all(type(index) is int and 0 <= index < context["candidate_count"] for index in indices) and len(set(indices)) == len(indices)
            self.recorder.append("llm", {"decision": value, "raw_response": output.raw_response, "usage": output.usage, "provider_metadata": output.provider_metadata, "accepted": valid, "policy_seconds": time.perf_counter() - started}, ref)
            self.recorder.append("decision_end", {"selection_accepted": valid, "parent_call_id": parent}, ref)
            logger.info("窗口%s｜mini-agent筛选｜父调用=%s｜输入/输出token=%s/%s｜通过=%s", env.replay.sequence, parent, charged, output.usage.get("output_tokens"), valid)
            if not budget_ok:
                raise PublicValidationError("LENGTH_LIMIT: experiment input-token budget is exhausted, no further mini-agent calls are available.")
            if valid:
                return sorted(indices)
            feedback = generation_error(value) or f"FORMAT_ERROR: 'selected_indices' must contain unique integer positions in [0, {context['candidate_count']}), return one complete JSON object."
            context = {**context, "messages": [*context["messages"][:2], {"role": "user", "content": feedback}]}
            context["serialized_token_count"] = self.builder.message_counter(context["messages"], thinking=False) if self.builder.message_counter else self.builder.count(canonical(context["messages"]))
        raise PublicValidationError(feedback + " Allowed mini-agent attempts are exhausted; retry with a narrower source page.")

    def source(self, ref):
        """只读取本运行已登记的来源文件，不接受任意路径。"""
        if ref not in self.sources:
            raise PublicValidationError("INVALID_REFERENCE: 'result_ref' is unknown, copy a source_ref returned in this experiment.")
        return json.loads(Path(self.sources[ref]).read_text())

    def read(self, env, arguments):
        """按原记录分页回读候选页，始终绕过mini-agent。"""
        source = self.source(arguments["result_ref"])
        items = candidates(source["payload"])
        offset = env._page_token(arguments)
        limit = env.task.tool_limits["read_records"]["record_members_per_page"]
        end = min(offset + limit, len(items))
        page = {"start": offset + 1 if end > offset else 0, "end": end, "total": len(items), "unit": "source_members", "next_page_token": env._page_token(arguments, end) if end < len(items) else None, "truncated": end < len(items)}
        shown = project(source["payload"], items[offset:end], selection_view="selection" in source["payload"])
        if "selection" not in shown:
            shown["selection"] = {"view": "raw", "source_ref": arguments["result_ref"], "source_page": source["page"], "source_scope": source["action"]["arguments"]}
        return shown, page, [], []

    def read_query(self, env, call, call_id):
        """在原环境查询边界内绑定read_records游标，避免继承父工具名称。"""
        return self.read(env, call.arguments)

    def present(self, env, result, limit, action=None):
        """只缩小已选原文的交付页，不重新调用mini-agent或丢失续读入口。"""
        shown = deepcopy(result)
        payload = shown["payload"]
        items = candidates(payload)
        if len(items) <= limit:
            return shown
        selection = payload["selection"]
        selected_ref = selection["selected_ref"]
        offset = env._page_token(action["arguments"]) if action and action["tool_name"] == "read_records" else 0
        shown["payload"] = project(payload, items[:limit])
        shown["payload"]["selection"]["delivery_complete"] = False
        shown["page"] = {"start": offset + 1, "end": offset + limit, "total": selection["selected_count"], "unit": "selected_members", "next_page_token": env._page_token({"result_ref": selected_ref}, offset + limit, "read_records"), "continuation_tool": "read_records", "truncated": True}
        return shown

    def snapshot(self):
        """让父检查点拥有唯一恢复位置，角色检查点仅为同次快照副本。"""
        state = {"sources": self.sources, "completed": self.completed, "sequence": self.sequence, "trace_sequence": self.recorder.sequence, "policy_state": None if self.shared else self.policy.snapshot(), "resources": self.resources}
        atomic_json(self.paths.runtime / "checkpoint.json", state)
        return state

    def close(self):
        """关闭子记录与独立服务，不关闭共享的主模型服务。"""
        try:
            if self.recorder:
                self.recorder.close()
                self.recorder = None
                atomic_json(self.paths.results / "resources.json", {"model_context": self.builder.model_context, **self.resources})
                atomic_json(self.paths.runtime / "run.json", {"model_name": self.config["model_name"], "status": "closed", "calls": self.sequence})
        finally:
            if self.handler is not None:
                detach_file_handler(self.handler)
                self.handler = None
            if not self.shared:
                self.policy.close()
