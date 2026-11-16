"""上下文视图：组合检索记录、保护必要依据并控制输入预算。"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from datetime import datetime, timezone
import json
import os
import urllib.request


from apt_agent.interfaces import Formatter, Retriever
from apt_agent.memory.retrieval import CaseRetriever, Scheduler
from env.schemas import model_schema
from env.tools.registry import model_tools
from env.event_store import hydrate
from storage import agent_defaults, canonical, digest, resource_root


def model_view(value):
    """只投影模型所需语义字段；原记录与执行审计不改写。"""
    if isinstance(value, list):
        return [model_view(item) for item in value]
    if not isinstance(value, dict):
        return value
    hidden = {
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
    names = {
        "evidence_id": "record_id",
        "anomaly_id": "record_id",
        "payload": "data",
        "cards": "records",
        "anomalies": "records",
        "evidence": "records",
    }
    result = {
        names.get(key, key): model_view(item)
        for key, item in value.items()
        if key not in hidden and item is not None
    }
    if "edges" in value and "node_uuids" in value:
        result["events"] = result.pop("edges")
    if "nodes" in value and "node_uuids" in value:
        result["entities"] = result.pop("nodes")
    if "edge_id" in value and "event_ns" in value:
        result["event_id"] = result.pop("edge_id")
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
    if isinstance(result.get("records"), dict):
        result["records"] = list(result["records"].values())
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
            ("node_uuids", "nodes", "node_uuid"),
            ("edge_ids", "edges", "edge_id"),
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
    if "evidence_id" in value:
        result["kind"] = "evidence"
    elif "anomaly_id" in value:
        result["kind"] = "anomaly"
        result.pop("template_id", None)
        if not result.get("events"):
            result.pop("edge_ids", None)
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


class JSONFormatter:

    def format(self, context, tools, system):
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": canonical(
                    {"context": share_entity_attributes(model_view(context)), "tools": tools}
                ),
            },
        ]


def share_entity_attributes(view):
    """模型页内共享完全相同的实体属性；身份、完整属性和原始页均保留。"""
    if not isinstance(view, dict) or "shared_entity_attributes" in view:
        return view
    projected = copy.deepcopy(view)
    groups = {}

    def visit(value):
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if (
                isinstance(value.get("node_uuid"), str)
                and isinstance(value.get("node_type"), str)
                and isinstance(value.get("attributes"), dict)
                and "attributes_ref" not in value
            ):
                groups.setdefault(canonical(value["attributes"]), []).append(value)
            for item in value.values():
                visit(item)

    visit(projected)
    shared = {}
    for entities in groups.values():
        if len(entities) < 2:
            continue
        key = f"EA-{len(shared) + 1}"
        shared[key] = entities[0]["attributes"]
        for entity in entities:
            entity.pop("attributes")
            entity["attributes_ref"] = key
    if not shared:
        return view
    projected["shared_entity_attributes"] = shared
    projected["entity_attribute_reference_rule"] = (
        "An entity's attributes_ref names its complete attributes dictionary in "
        "shared_entity_attributes. Entity UUIDs, types and record membership are unchanged."
    )
    return projected if len(canonical(projected)) < len(canonical(view)) else view


def load_prompt(name):
    """从版本控制的文本模板读取提示词，安装后也不依赖当前目录。"""
    return (resource_root() / "prompts" / f"{name}.txt").read_text().rstrip("\n")


class ContextBudgetExceeded(ValueError):
    """必需上下文超过预算；与实现错误分开处理。"""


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


class ContextBuilder:
    def __init__(
        self,
        token_budget=None,
        token_counter=None,
        message_counter=None,
        model_context=None,
        retriever: Retriever | None = None,
        scheduler=None,
        formatter: Formatter | None = None,
        disable_memory=False,
    ):
        self.disable_memory = disable_memory
        if token_budget is None:
            token_budget = agent_defaults()["context"]["max_output_tokens"]
        self.retriever = retriever or CaseRetriever()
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

    def build(self, observation, memory, registry):
        persisted_memory = memory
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
        registry.model_tools = tools
        case = memory.cases.get(focus)
        selected = self.retriever.retrieve(observation, memory, case)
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
                or n.get("task_id") == task["task_id"]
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
                "knowledge_card_ids",
            ):
                last.pop(key, None)
            if selected.cards:
                last["payload"] = {
                    k: v
                    for k, v in last.get("payload", {}).items()
                    if k not in {"cards", "anomalies", "evidence"}
                }
        body = {
            "L0": {
                "time_standard": "UTC; ranges are [start,end), end excluded",
                "history_start_ns": observation.get("history_start_ns"),
                "schema": observation.get("schema", {}),
                "detector_catalog": observation.get("catalog", []),
                "detector_processing": observation.get("detector_processing", {}),
            },
            "L1": {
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
                        )
                        if k in case
                    }
                    if case
                    else None
                ),
                "notes": notes,
                "current_task": copy.deepcopy(task),
                "cards": selected.cards,
            },
        }
        # 仅给当前页提供关系导航，不创建需要模型维护的分组状态。
        groups = []
        for key, card in selected.cards.items():
            members = set(card.get("node_uuids", [])) | set(card.get("edge_ids", []))
            matches = [g for g in groups if g["members"] & members]
            merged = {"record_ids": [key], "members": members}
            for group in matches:
                merged["record_ids"].extend(group["record_ids"])
                merged["members"].update(group["members"])
                groups.remove(group)
            groups.append(merged)
        if len(selected.cards) > 1:
            body["L1"]["lead_groups"] = [g["record_ids"] for g in groups]
        alerts = [
            a
            for a in memory.alerts.values()
            if a["case_id"] == focus and a["status"] == "active"
        ]
        if alerts:
            body["L1"]["alerts"] = [
                {k: a[k] for k in ("alert_id", "summary", "nodes") if k in a}
                for a in alerts
            ]
        # 旧结果不再伪装成新卡；按真实动作顺序恢复历史，并复用原工具产物。
        summary = memory.summaries.get("history")
        covered = summary["count"] if summary else 0
        if summary and digest(memory.queries[:covered]) != summary["source_hash"]:
            raise ValueError("history summary source mismatch")
        history = []
        for index, query in enumerate(memory.queries[covered:], covered):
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
            if query.get("result_ref") and index < len(memory.queries) - 1:
                result = hydrate(self.artifact_root, {"$artifact": query["result_ref"]})
                item["result"] = result["payload"]
            else:
                item["result_location"] = (
                    "latest observation"
                    if index == len(memory.queries) - 1
                    else "saved record IDs"
                )
            history.append(item)
        body["L1"]["history"] = history
        if summary:
            body["L1"]["history_summary"] = {
                k: summary[k] for k in ("text", "first_decision_id", "last_decision_id")
            }
        body["L1"]["open_questions"] = [
            {
                k: copy.deepcopy(t[k])
                for k in (
                    "task_id",
                    "case_id",
                    "question",
                    "state",
                    "next_step",
                    "wake",
                )
                if k in t
            }
            for t in memory.tasks.values()
            if t["state"] not in {"done", "cancelled"}
            and (not task or t["task_id"] != task["task_id"])
        ]
        body["L1"]["cases"] = [
            {
                k: copy.deepcopy(c[k])
                for k in ("case_id", "question", "status", "priority")
            }
            for c in memory.cases.values()
            if not c["status"].startswith("closed_") and c["case_id"] != focus
        ]
        members = {n for c in selected.cards.values() for n in c.get("node_uuids", [])}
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
            body["L1"]["related_cases"] = related
        if control.get("submission_required"):
            involved = {
                q.get("case_id")
                for q in memory.queries
                if q["visible_until_exclusive"] == now
            }
            body["L1"]["notes"] = [
                copy.deepcopy(n)
                for n in memory.notes.values()
                if n["case_id"] in involved or n["case_id"] == focus
            ]
            body["L1"]["alerts"] = [
                copy.deepcopy(a)
                for a in memory.alerts.values()
                if a["status"] == "active"
                and (a["case_id"] in involved or a["case_id"] == focus)
            ]
        # 相同记录正文只展示一次；顺序、状态和引用保留。
        shown = {digest(card) for card in selected.cards.values()}
        for item in reversed(history):
            result = item.get("result", {})
            for field in ("cards", "evidence", "anomalies"):
                if field in result:
                    unique = []
                    for card in result[field]:
                        key = digest(card)
                        if key not in shown:
                            unique.append(card)
                            shown.add(key)
                    result[field] = unique
        system = (
            load_prompt("agent")
            + "\nDecision schema: "
            + canonical(compact_schema(model_schema(tools, prompt_view=True)))
        )

        def messages():
            return self.formatter.format(body, tools, system)

        def count():
            return (
                self.message_counter(messages())
                if self.message_counter
                else self.count(canonical(messages()))
            )

        # 完整候选先计数。只移出旧正文，动作和反馈状态不可静默删除。
        for item in history:
            if count() <= self.token_budget:
                break
            if "result" in item:
                item.pop("result")
                item["result_location"] = "older body omitted; use saved record IDs"
        actual = count()
        if actual > self.token_budget:
            raise ContextBudgetExceeded(
                "current investigation state and complete result page exceed input budget; reduce configured tool page size"
            )
        included = set(selected.cards)
        for card in selected.cards.values():
            if card:
                included.update(card.get("node_uuids", []))
                included.update(card.get("edge_ids", []))
        if focus:
            included.add(focus)
        # 展示覆盖累积保存，后续裁剪不使已读取记录失去引用资格。
        persisted_memory.presented_records.update(set(selected.cards))
        for key, card in selected.cards.items():
            coverage = persisted_memory.presented_members.setdefault(
                key, {"node_uuids": [], "edge_ids": []}
            )
            for field in coverage:
                coverage[field] = sorted(
                    set(coverage[field]) | set(card.get(field, []))
                )
        context = {
            "available_tool_names": sorted(registry.specs),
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
            "focus_case_id": focus,
            "included_record_ids": sorted(included),
            "addressable_record_ids": sorted(
                memory.evidence.keys() | memory.anomalies.keys() | memory.cases.keys()
            ),
            "body": body,
            "messages": messages(),
            "serialized_token_count": actual,
            "token_budget": self.token_budget,
            "model_context": self.model_context,
            "omitted_record_counts": {"cards": 0},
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
        context["context_id"] = "CTX-" + context["context_hash"][7:27]
        return context


def resolve_context(config, policy_config, tokenizer=None, model=None, **components):
    """解析模型元数据与实验覆盖值，返回 builder 和实际输出上限。

    API /models 不保证提供容量字段；缺失时要求配置 model_info，绝不猜容量。
    本地按实际 chat template 计数；API 可使用独立 tokenizer 并记录计数方式。
    """
    if config.keys() & {"context_budget", "context_limits"}:
        raise ValueError("use context.max_input_tokens, not top-level context aliases")
    options = dict(config.get("context", {}))
    defaults = agent_defaults()["context"]
    allowed = {
        "max_input_tokens",
        "max_output_tokens",
        "model_info",
        "tokenizer",
        "safety_margin_tokens",
        "model_info_timeout_seconds",
        "estimated_message_overhead_tokens",
        "estimated_reply_overhead_tokens",
    }
    if set(options) - allowed:
        raise ValueError("unknown context configuration fields")
    model_info_timeout = options.get(
        "model_info_timeout_seconds", defaults["model_info_timeout_seconds"]
    )
    if type(model_info_timeout) not in (
        int,
        float,
    ) or not 0 < model_info_timeout < float("inf"):
        raise ValueError("model_info_timeout_seconds must be finite and positive")
    message_overhead = options.get(
        "estimated_message_overhead_tokens",
        defaults["estimated_message_overhead_tokens"],
    )
    reply_overhead = options.get(
        "estimated_reply_overhead_tokens", defaults["estimated_reply_overhead_tokens"]
    )
    if any(type(v) is not int or v < 0 for v in (message_overhead, reply_overhead)):
        raise ValueError("estimated token overheads must be nonnegative integers")
    info = dict(options.get("model_info") or {})
    source = "config.model_info"
    if not info:
        if model is not None:
            model_config = model.config
            text_config = getattr(model_config, "text_config", model_config)
            info = {
                "context_window": getattr(text_config, "max_position_embeddings", None)
            }
            source = "model.config"
        else:
            url = policy_config["base_url"].rstrip("/") + "/models"
            request = urllib.request.Request(
                url,
                headers={
                    "Authorization": "Bearer "
                    + os.environ[policy_config["api_key_env"]]
                },
            )
            with urllib.request.urlopen(
                request, timeout=model_info_timeout
            ) as response:
                records = json.load(response)["data"]
            name = (
                policy_config.get("wire_model")
                or policy_config.get("snapshot")
                or policy_config["model"]
            )
            info = next((row for row in records if row["id"] == name), {})
            source = url
    capacity = info.get("context_window")
    output = options.get("max_output_tokens")
    if output is None:
        output = policy_config.get("max_tokens", policy_config.get("max_new_tokens"))
    if output is None:
        output = info.get("max_output_tokens")
    margin = options.get("safety_margin_tokens", defaults["safety_margin_tokens"])
    if type(capacity) is not int or capacity <= 0:
        raise ValueError(
            "model context window unavailable; configure context.model_info.context_window"
        )
    if type(output) is not int or output <= 0:
        raise ValueError(
            "model output limit unavailable; configure context.max_output_tokens"
        )
    if type(margin) is not int or margin < 0:
        raise ValueError("safety_margin_tokens must be nonnegative")
    if info.get("max_output_tokens") and output > info["max_output_tokens"]:
        raise ValueError("output override exceeds model limit")
    available = capacity - output - margin
    input_limit = options.get("max_input_tokens")
    if input_limit is None:
        input_limit = available
    if type(input_limit) is not int or not 0 < input_limit <= available:
        raise ValueError("input + output + safety margin exceeds model context window")
    token_options = dict(options.get("tokenizer") or {})
    backend = token_options.get("backend", "huggingface")
    if set(token_options) - {"backend", "name", "revision", "chat_template_kwargs"}:
        raise ValueError("unknown tokenizer configuration fields")
    if model is not None and (
        backend != "huggingface"
        or (
            token_options.get("name")
            and token_options["name"] != getattr(tokenizer, "name_or_path", None)
        )
    ):
        raise ValueError("local context must use the actual policy/training tokenizer")
    if backend == "huggingface":
        if tokenizer is None or (model is None and token_options.get("name")):
            from transformers import AutoTokenizer

            name = token_options.get("name") or policy_config.get("model_path")
            if not name:
                raise ValueError("API context requires an explicit tokenizer.name")
            tokenizer = AutoTokenizer.from_pretrained(
                name,
                revision=token_options.get("revision"),
                trust_remote_code=False,
            )
        name = getattr(tokenizer, "name_or_path", token_options.get("name", "local"))
        kwargs = token_options.get("chat_template_kwargs", {"enable_thinking": False})
        if model is not None and (
            set(kwargs) != {"enable_thinking"}
            or type(kwargs["enable_thinking"]) is not bool
        ):
            raise ValueError("local context template requires boolean enable_thinking")
        if getattr(tokenizer, "chat_template", None):

            def counter(messages):
                encoded = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    **kwargs,
                )
                # 新版分词器可能返回 BatchEncoding；计数输入 token，不能计数字段数。
                return len(
                    encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
                )

            method = "huggingface_chat_template"
        else:
            if model is not None:
                raise ValueError("local tokenizer has no chat template")

            def counter(messages):
                return (
                    sum(
                        len(tokenizer.encode(m["content"], add_special_tokens=False))
                        + message_overhead
                        for m in messages
                    )
                    + reply_overhead
                )

            method = "huggingface_content_estimate"
    elif backend == "tiktoken":
        import tiktoken

        name = token_options.get("name")
        if not name:
            raise ValueError("tiktoken requires an explicit encoding name")
        encoder = tiktoken.get_encoding(name)

        def counter(messages):
            return (
                sum(
                    len(encoder.encode(m["content"], disallowed_special=()))
                    + message_overhead
                    for m in messages
                )
                + reply_overhead
            )

        method = "tiktoken_content_estimate"
    else:
        raise ValueError("tokenizer backend must be huggingface or tiktoken")
    resolved = {
        "context_window": capacity,
        "max_input_tokens": input_limit,
        "max_output_tokens": output,
        "safety_margin_tokens": margin,
        "metadata_source": source,
        "model_info_timeout_seconds": model_info_timeout,
        "estimated_message_overhead_tokens": message_overhead,
        "estimated_reply_overhead_tokens": reply_overhead,
        "tokenizer": name,
        "tokenizer_revision": token_options.get("revision"),
        "count_method": method,
        "chat_template_kwargs": token_options.get(
            "chat_template_kwargs",
            {"enable_thinking": False},
        ),
    }
    return (
        ContextBuilder(
            input_limit,
            message_counter=counter,
            model_context=resolved,
            **components,
        ),
        output,
    )
