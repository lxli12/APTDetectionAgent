"""上下文视图：组合检索记录、保护必要依据并控制输入预算。"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import json
import os
import urllib.request

import yaml

from apt_agent.interfaces import Formatter, Retriever
from apt_agent.memory.retrieval import CaseRetriever, Scheduler
from env.schemas import model_schema
from env.tools.registry import TOOL_GROUPS, model_tools
from storage import agent_defaults, canonical, digest, resource_root


def model_view(value):
    """只投影模型所需语义字段；原记录与执行审计不改写。"""
    if isinstance(value, list):
        return [model_view(item) for item in value]
    if not isinstance(value, dict):
        return value
    hidden = {
        "raw_refs",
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
        "nodes": "entities",
        "edges": "events",
        "edge_id": "event_id",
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
    if isinstance(result.get("records"), dict):
        result["records"] = list(result["records"].values())
    if result.get("entities"):
        result.pop("node_uuids", None)
    if result.get("events"):
        result.pop("edge_ids", None)
    if "evidence_id" in value:
        result["kind"] = "evidence"
    elif "anomaly_id" in value:
        result["kind"] = "anomaly"
    if "page" in result:
        result["page"] = {
            k: v
            for k, v in result["page"].items()
            if k not in {"offset", "limit", "next_offset"}
        }
    return result


class JSONFormatter:

    def format(self, context, tools, system):
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": canonical({"context": model_view(context), "tools": tools}),
            },
        ]


def load_policy_prompt():
    """从版本控制的文本模板读取提示词，安装后也不依赖当前目录。"""
    return (resource_root() / "prompts/agent.txt").read_text().rstrip("\n")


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
        tool_exposure=None,
    ):
        self.disable_memory = disable_memory
        if token_budget is None:
            token_budget = agent_defaults()["context"]["max_output_tokens"]
        configured = yaml.safe_load(
            (resource_root() / "configs/agent.yaml").read_text()
        )
        self.tool_exposure = (
            tool_exposure or configured["defaults"]["context"]["tool_exposure"]
        )
        if set(self.tool_exposure) != {"monitor", "focused"} or any(
            not names or set(names) - set(TOOL_GROUPS)
            for names in self.tool_exposure.values()
        ):
            raise ValueError("tool_exposure must declare legal monitor/focused tools")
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
        focus = self.scheduler.select(
            memory,
            now,
            excluded=observation.get("loop_control", {}).get("yielded_case_ids", ()),
        )
        monitor_due = not any(
            q["visible_until_exclusive"] == now
            and q["tool"] in {"query_detector", "read_audit_events"}
            and q["status"] == "ok"
            for q in memory.queries
        )
        if monitor_due:
            focus = None
        tools = model_tools(registry, self.tool_exposure, focus)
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
            for k in ("window", "visible_until_exclusive", "done", "last_result")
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
        if focus:
            pending = [
                t
                for t in memory.tasks.values()
                if t["case_id"] == focus
                and t["state"] not in {"done", "cancelled"}
                and (not task or t["task_id"] != task["task_id"])
            ]
            if pending:
                body["L1"]["other_questions"] = [
                    {k: t[k] for k in ("task_id", "question", "state")} for t in pending
                ]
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
        summary = memory.summaries.get(focus)
        if summary:
            originals = [
                memory.notes[k] for k in summary["note_ids"] if k in memory.notes
            ]
            if digest(originals) == summary["source_hash"]:
                body["L1"]["notes"] = [
                    n
                    for n in body["L1"]["notes"]
                    if n["note_id"] not in summary["note_ids"]
                ]
                body["L1"]["history_summary"] = {
                    "text": summary["text"],
                    "sources": summary["sources"],
                }
        system = (
            load_policy_prompt()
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

        # 加入前按完整候选输入计数；仅压缩历史解释，绝不截断本次返回页。
        if count() > self.token_budget:
            # 历史笔记按问题与原始来源保留；移除重复引用正文而不改判断状态。
            unique = {}
            for note in body["L1"]["notes"]:
                unique[note["note_id"]] = note
            body["L1"]["notes"] = list(unique.values())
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
    allowed = {
        "max_input_tokens",
        "max_output_tokens",
        "model_info",
        "tokenizer",
        "safety_margin_tokens",
        "tool_exposure",
    }
    if set(options) - allowed:
        raise ValueError("unknown context configuration fields")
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
            with urllib.request.urlopen(request, timeout=30) as response:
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
    margin = options.get(
        "safety_margin_tokens", agent_defaults()["context"]["safety_margin_tokens"]
    )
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
            raise ValueError(
                "local context template requires boolean enable_thinking"
            )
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
                        + 4
                        for m in messages
                    )
                    + 3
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
                    len(encoder.encode(m["content"], disallowed_special=())) + 4
                    for m in messages
                )
                + 3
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
            tool_exposure=options.get("tool_exposure"),
            message_counter=counter,
            model_context=resolved,
            **components,
        ),
        output,
    )
