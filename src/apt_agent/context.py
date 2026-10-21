"""上下文视图：组合检索记录、保护必要依据并控制输入预算。"""

from __future__ import annotations

from apt_agent.retrieval import CaseRetriever
from apt_agent.scheduling import Scheduler
from apt_agent.formatting import JSONFormatter
from apt_agent.interfaces import Retriever, Formatter

import copy

import json

import os

import urllib.request

from env.schemas import OP_ARGS, DecisionEnvelope, card_view

from config import resource_root

from storage import canonical, digest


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
        token_budget=16384,
        token_counter=None,
        limits=None,
        message_counter=None,
        model_context=None,
        retriever: Retriever | None = None,
        scheduler=None,
        formatter: Formatter | None = None,
    ):
        self.retriever = retriever or CaseRetriever()
        self.scheduler = scheduler or Scheduler()
        self.formatter = formatter or JSONFormatter()
        self.limits = {
            "cases": 20,
            "cards": 30,
            "entities": 40,
            "alerts": 20,
            "candidates": 20,
            "hypotheses": 4,
            "recent_actions": 12,
            "card_page_size": 20,
        }
        supplied = limits or {}
        if set(supplied) - self.limits.keys() or any(
            type(v) is not int or v <= 0 for v in supplied.values()
        ):
            raise ValueError("context limits must be known positive integers")
        if type(token_budget) is not int or token_budget <= 0:
            raise ValueError("context token budget must be a positive integer")
        self.limits.update(supplied)
        self.token_budget = token_budget
        self.model_context = model_context or {
            "count_method": "utf8_bytes_fixture_only"
        }
        self.message_counter = message_counter
        self.count = token_counter or (lambda text: len(text.encode("utf-8")))

    # ── 构建入口：记忆视图 → 卡片选择 → 消息组装 → 预算裁剪 → 身份封装 ──
    def build(self, observation, memory, registry):
        memory = self._memory_view(observation, memory)
        focus = self.scheduler.select(memory, observation["visible_until_exclusive"])
        case = copy.deepcopy(memory.cases.get(focus))
        cards, refs, fresh_refs, case_refs, required_refs = self.retriever.retrieve(
            observation, memory, case, self.limits
        )
        fetched = {
            c.get("evidence_id", c.get("anomaly_id", c.get("knowledge_id"))): c
            for c in (observation.get("last_result") or {})
            .get("payload", {})
            .get("cards", [])
        }
        cards = {
            key: (
                copy.deepcopy(fetched[key])
                if key in fetched and "page" in fetched[key]
                else (
                    card_view(value, limit=self.limits["card_page_size"])
                    if value
                    else value
                )
            )
            for key, value in cards.items()
        }
        body, hypotheses, gaps = self._assemble_body(
            observation, memory, focus, case, cards, fresh_refs
        )
        actual, messages = self._fit_budget(
            body, registry, fresh_refs, case_refs, required_refs
        )
        return self._package_context(
            observation, memory, focus, body, refs, hypotheses, gaps, actual, messages
        )

    def _memory_view(self, observation, memory):
        if getattr(self, "disable_memory", False):
            memory = copy.deepcopy(memory)
            start = (observation.get("window") or {}).get(
                "window_start",
                observation["visible_until_exclusive"],
            )
            memory.cases = {
                k: c for k, c in memory.cases.items() if c["last_review"] > start
            }
            memory.focus = memory.focus if memory.focus in memory.cases else None
            memory.hypotheses = {
                k: h
                for k, h in memory.hypotheses.items()
                if h["case_id"] in memory.cases
            }
            memory.gaps = {
                k: g for k, g in memory.gaps.items() if g["case_id"] in memory.cases
            }
            memory.alerts = {
                k: a for k, a in memory.alerts.items() if a["case_id"] in memory.cases
            }
            memory.queries = []
        return memory

    def _assemble_body(self, observation, memory, focus, case, cards, fresh_refs):
        hypotheses = [
            copy.deepcopy(h)
            for h in memory.hypotheses.values()
            if h["case_id"] == focus
        ]
        for h in hypotheses:
            h.pop("supersedes", None)
        gaps = [
            copy.deepcopy(g)
            for g in memory.gaps.values()
            if g["case_id"] == focus and g["status"] == "open"
        ]
        index = {
            "cases": [
                {k: c[k] for k in ("case_id", "status", "priority", "temperature")}
                for c in sorted(
                    memory.cases.values(),
                    key=lambda c: (c["last_review"], c["case_id"]),
                    reverse=True,
                )
                if c["case_id"] != focus
            ][: self.limits["cases"]],
            "knowledge_ids": list(memory.knowledge)[-self.limits["cards"] :],
            "evidence_ids": list(memory.evidence)[-self.limits["cards"] :],
            "anomaly_ids": list(memory.anomalies)[-self.limits["cards"] :],
            "entity_ids": list(memory.entities)[-self.limits["entities"] :],
            "alert_ids": list(memory.alerts)[-self.limits["alerts"] :],
            "candidate_ids": list(memory.candidates)[-self.limits["candidates"] :],
        }
        if getattr(self, "disable_memory", False):
            index = {key: [] for key in index}
        working = {
            "observation": copy.deepcopy(observation),
            "focus_case": case,
            "hypotheses": hypotheses[: self.limits["hypotheses"]],
            "gaps": gaps,
            "cards": cards,
            "active_alerts": memory.active_alerts(),
            "recent_actions": memory.queries[-self.limits["recent_actions"] :],
            "query_summary": memory.query_summary(
                focus,
                observation["visible_until_exclusive"],
                self.limits["recent_actions"],
            ),
        }
        for key in (
            "schema",
            "catalog",
            "detector_processing",
            "knowledge_manifest_hash",
            "tool_limits",
            "short_horizon_ns",
        ):
            working["observation"].pop(key, None)
        last = working["observation"].get("last_result")
        if last and fresh_refs:
            last["payload"] = {"retrievable_by_id": True}
        body = {
            "L0": {
                "memory_operations": sorted(OP_ARGS),
                "memory_capabilities": memory.capabilities(),
                "short_horizon_ns": observation.get("short_horizon_ns"),
                "schema": observation.get("schema", {}),
                "detector_catalog": observation.get("catalog", []),
                "detector_processing": observation.get("detector_processing", {}),
                "knowledge_manifest_hash": observation.get("knowledge_manifest_hash"),
                "tool_limits": observation.get("tool_limits", {}),
            },
            "L1": working,
            "L2": index,
        }
        return body, hypotheses, gaps

    def _fit_budget(
        self, body, registry, fresh_refs, case_refs, required_retrieval_refs
    ):
        working, index = body["L1"], body["L2"]
        cards, case = working["cards"], working["focus_case"]
        system = (
            load_policy_prompt()
            + "\nDecision schema: "
            + canonical(compact_schema(DecisionEnvelope.model_json_schema()))
        )

        tools = [
            {
                **compact_schema(spec.descriptor()),
                "allowed_phases": spec.allowed_phases,
                "target_levels": spec.target_levels,
                "temporal_scopes": spec.temporal_scopes,
            }
            for spec in registry.specs.values()
        ]

        def messages():
            return self.formatter.format(body, tools, system)

        def count():
            return (
                self.message_counter(messages())
                if self.message_counter
                else self.count(canonical(messages()))
            )

        while count() > self.token_budget and len(working["recent_actions"]) > 1:
            working["recent_actions"].pop(0)
        if count() > self.token_budget:
            for key, card in cards.items():
                if count() <= self.token_budget:
                    break
                if key in fresh_refs:
                    continue
                if card and "knowledge_id" in card:
                    card["description"] = "retrievable_by_id"
                if card and isinstance(card.get("observation"), dict):
                    card["observation"] = {"retrievable_by_id": True}
            if working["observation"].get("last_result"):
                working["observation"]["last_result"]["payload"] = {
                    "retrievable_by_id": True
                }
            if case:
                case["storyline"] = [
                    {k: v for k, v in edge.items() if k not in ("summary", "claim")}
                    for edge in case["storyline"]
                ]
        optional_cards = [
            key
            for key in cards
            if key not in case_refs and key not in required_retrieval_refs
        ]
        while count() > self.token_budget and optional_cards:
            cards.pop(optional_cards.pop(0))
        while count() > self.token_budget and any(index.values()):
            key = max(index, key=lambda k: len(index[k]))
            if index[key]:
                index[key].pop(-1 if key == "cases" else 0)
        actual = count()
        if actual > self.token_budget:
            raise ContextBudgetExceeded(
                "context structural minimum exceeds token budget"
            )
        return actual, messages()

    def _package_context(
        self, observation, memory, focus, body, refs, hypotheses, gaps, actual, messages
    ):
        working, index = body["L1"], body["L2"]
        cards, case = working["cards"], working["focus_case"]
        included = set(cards)
        if case:
            included.add(case["case_id"])
            included.update(case["frontier"])
        included.update(
            h["hypothesis_id"] for h in hypotheses[: self.limits["hypotheses"]]
        )
        included.update(g["gap_id"] for g in gaps)
        addressable = set(included)
        for key, items in index.items():
            if key == "cases":
                included.update(c["case_id"] for c in items)
            else:
                addressable.update(items)
        included.update(a["alert_id"] for a in working["active_alerts"])
        for card in cards.values():
            if card:
                included.update(card.get("node_uuids", []))
                included.update(card.get("edge_ids", []))
        context = {
            "memory_version": memory.version,
            "visible_until_exclusive": observation["visible_until_exclusive"],
            "focus_case_id": focus,
            "included_record_ids": sorted(included),
            "addressable_record_ids": sorted(addressable | included),
            "omitted_record_counts": {
                "cards": len(refs) - len(cards),
                "knowledge": len(memory.knowledge) - len(index["knowledge_ids"]),
                "hypotheses": max(0, len(hypotheses) - self.limits["hypotheses"]),
                "evidence": len(memory.evidence) - len(index["evidence_ids"]),
                "anomalies": len(memory.anomalies) - len(index["anomaly_ids"]),
            },
            "model_context": self.model_context,
            "token_budget": self.token_budget,
            "selection_limits": self.limits,
            "serialized_token_count": actual,
            "body": body,
            "messages": messages,
        }
        context["context_hash"] = digest(context)
        context["context_id"] = "CTX-" + context["context_hash"][7:27]
        return context


def resolve_context(config, policy_config, tokenizer=None, model=None):
    """解析模型元数据与实验覆盖值，返回 builder 和实际输出上限。

    API /models 不保证提供容量字段；缺失时要求配置 model_info，绝不猜容量。
    本地按实际 chat template 计数；API 可使用独立 tokenizer 并记录计数方式。
    """
    options = dict(config.get("context", {}))
    allowed = {
        "max_input_tokens",
        "max_output_tokens",
        "model_info",
        "tokenizer",
        "safety_margin_tokens",
        "limits",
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
    margin = options.get("safety_margin_tokens", 256)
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
        input_limit = config.get("context_budget", available)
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
        if model is not None and kwargs != {"enable_thinking": False}:
            raise ValueError(
                "local context template must match LocalPolicy/SFT enable_thinking=False"
            )
        if getattr(tokenizer, "chat_template", None):

            def counter(messages):
                return len(
                    tokenizer.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        **kwargs,
                    )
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
            limits=options.get("limits", config.get("context_limits")),
            message_counter=counter,
            model_context=resolved,
        ),
        output,
    )
