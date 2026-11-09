"""上下文视图：组合检索记录、保护必要依据并控制输入预算。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated
import copy
import json
import os
import urllib.request

from pydantic import BaseModel, ConfigDict, Field
import yaml

from apt_agent.interfaces import Formatter, Retriever
from apt_agent.memory.retrieval import CaseRetriever, Scheduler
from env.schemas import (
    OP_ARGS,
    PHASE_REQUIREMENTS,
    TEMPORAL_SCOPE_RULES,
    card_view,
    model_schema,
)
from env.tools.registry import TOOL_GROUPS, model_tools
from storage import agent_defaults, canonical, digest, resource_root

PositiveLimit = Annotated[int, Field(strict=True, gt=0)]


class ContextLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cases: PositiveLimit
    cards: PositiveLimit
    entities: PositiveLimit
    alerts: PositiveLimit
    candidates: PositiveLimit
    hypotheses: PositiveLimit
    recent_actions: PositiveLimit
    card_page_size: PositiveLimit


def resolve_limits(overrides=None):
    path = resource_root() / "configs/agent.yaml"
    defaults = yaml.safe_load(path.read_text())["defaults"]["context"]["limits"]
    return ContextLimits.model_validate({**defaults, **(overrides or {})}).model_dump()


class JSONFormatter:

    def format(self, context, tools, system):
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": canonical({"context": context, "tools": tools}),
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
        limits=None,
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
        self.limits = resolve_limits(limits)
        if type(token_budget) is not int or token_budget <= 0:
            raise ValueError("context token budget must be a positive integer")
        self.token_budget = token_budget
        self.model_context = model_context or {
            "count_method": "utf8_bytes_fixture_only"
        }
        self.message_counter = message_counter
        self.count = token_counter or (lambda text: len(text.encode("utf-8")))

    # ── 构建入口：记忆视图 → 卡片选择 → 消息组装 → 预算裁剪 → 身份封装 ──
    def build(self, observation, memory, registry):
        registry = registry.filtered(observation.get("available_tools", registry.specs))
        memory = self._memory_view(observation, memory)
        focus = self.scheduler.select(
            memory,
            observation["visible_until_exclusive"],
            excluded=observation.get("loop_control", {}).get("yielded_cases", ()),
        )
        # 模型目录与响应 Schema 共用同一筛选结果，保留底层执行器身份。
        has_basis = bool(memory.evidence) or any(
            gap["case_id"] == focus and gap["status"] == "open"
            for gap in memory.gaps.values()
        )
        exposed = model_tools(
            registry,
            self.tool_exposure,
            focus,
            has_basis,
            {
                "query_entity_events": bool(memory.entities),
                "compare_baseline": bool(memory.entities),
                "search_observed_entities": bool(memory.entities),
                "read_records": bool(memory.evidence or memory.anomalies),
                "fetch_case_digest": bool(memory.cases),
            },
        )
        registry.model_tools = exposed
        case = copy.deepcopy(memory.cases.get(focus))
        selected = self.retriever.retrieve(observation, memory, case, self.limits)
        cards, refs = selected.cards, selected.refs
        fresh_refs, case_refs = selected.fresh_refs, selected.case_refs
        required_refs = selected.required_refs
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
            observation,
            memory,
            focus,
            body,
            refs,
            hypotheses,
            actual,
            messages,
            registry,
        )

    def _memory_view(self, observation, memory):
        if not self.disable_memory:
            return memory
        start = (observation.get("window") or {}).get(
            "window_start", observation["visible_until_exclusive"]
        )
        return memory.context_view(start)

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
        if self.disable_memory:
            index = {key: [] for key in index}
        working = {
            "observation": {
                key: copy.deepcopy(observation[key])
                for key in (
                    "visible_until_exclusive",
                    "window",
                    "remaining_budget",
                    "done",
                    "termination_reason",
                    "last_result",
                    "loop_control",
                )
                if key in observation
            },
            "focus_case": case,
            "hypotheses": hypotheses[: self.limits["hypotheses"]],
            "gaps": gaps,
            "cards": cards,
            "active_alerts": [
                {
                    k: v
                    for k, v in alert.items()
                    if k not in {"dataset", "affected_host"}
                }
                for alert in memory.active_alerts()
            ],
            "recent_actions": [
                {
                    **{
                        k: v
                        for k, v in query.items()
                        if k not in {"requested_decision", "resolved_action"}
                    },
                    "decision_summary": (query.get("requested_decision") or {}).get(
                        "decision_summary"
                    ),
                    "memory_ops": (query.get("requested_decision") or {}).get(
                        "memory_ops", []
                    ),
                }
                for query in memory.queries[-self.limits["recent_actions"] :]
            ],
            "query_summary": memory.query_summary(
                focus,
                observation["visible_until_exclusive"],
                self.limits["recent_actions"],
            ),
        }
        last = working["observation"].get("last_result")
        if (
            last
            and memory.queries
            and memory.queries[-1].get("call_id") == last["call_id"]
        ):
            query = memory.queries[-1]
            last["tool_name"] = query["tool"]
            if last.get("feedback"):
                last["feedback"]["requested_action"] = (
                    query.get("requested_decision") or {}
                ).get("next_action")
        if last:
            for key in (
                "artifact_refs",
                "state_version_before",
                "state_version_after",
            ):
                last.pop(key, None)
            if fresh_refs:
                last["payload"] = {"retrievable_by_id": True}
            else:
                payload = last["payload"]
                for key in ("cards", "anomalies", "knowledge_cards"):
                    if key in payload:
                        payload[key] = [
                            card_view(c, limit=self.limits["card_page_size"])
                            for c in payload[key]
                        ]
                payload.pop("profile_hash", None)
        body = {
            "L0": {
                "memory_operations": sorted(OP_ARGS),
                "phase_requirements": PHASE_REQUIREMENTS,
                "memory_capabilities": memory.capabilities(),
                "short_horizon_ns": observation.get("short_horizon_ns"),
                "temporal_scope_rules": TEMPORAL_SCOPE_RULES,
                "history_start_ns": observation.get("history_start_ns"),
                "schema": observation.get("schema", {}),
                "detector_catalog": observation.get("catalog", []),
                "detector_processing": observation.get("detector_processing", {}),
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
        tools = registry.model_tools
        system = (
            load_policy_prompt()
            + "\nDecision schema: "
            + canonical(compact_schema(model_schema(tools, prompt_view=True)))
            + "\nDetector capabilities: "
            + canonical(body["L0"]["detector_catalog"])
        )

        def messages():
            # Recompute after each trim so displayed references equal validator scope.
            included, _ = self._reference_scope(body)
            body["references"] = {"basis_refs": sorted(included)}
            # 仅使用本轮真实值提供格式示例，空状态不展示虚构实体或卡片占位符。
            examples = {
                "read_audit_events": {"time_scope": "current_window"},
                "advance_time": {},
            }
            catalog = body["L0"]["detector_catalog"]
            if catalog:
                examples["query_detector"] = {
                    "detector_id": catalog[0].get("detector_id")
                    or catalog[0]["template_id"],
                    "time_scope": "current_window",
                }
            index = body["L2"]
            for kind in ("evidence", "anomaly"):
                records = index.get(kind + "_ids", [])
                if records:
                    examples["read_records"] = {
                        "record_type": kind,
                        "record_ids": records[:1],
                    }
                    break
            entities = index.get("entity_ids", [])
            if entities:
                examples["query_entity_events"] = {
                    "view": "attributes",
                    "node_uuid": entities[0],
                    "time_scope": "current_window",
                }
            for tool in tools:
                tool.pop("example_arguments", None)
                if tool["name"] in examples:
                    tool["example_arguments"] = examples[tool["name"]]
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
        while count() > self.token_budget:
            pageable = {
                key: card
                for key, card in cards.items()
                if card
                and "page" in card
                and isinstance(card.get("observation"), dict)
                and len(card["observation"].get("edges", [])) > 1
            }
            if not pageable:
                break
            key = max(pageable, key=lambda key: len(canonical(pageable[key])))
            card = pageable[key]
            page = card["page"]
            limit = max(1, len(card["observation"]["edges"]) // 2)
            view = card_view(card, limit=limit)
            # 只缩小模型视图；续页仍定位原始保存证据，不能重置为局部页偏移。
            view["page"] = {
                **page,
                "limit": limit,
                "next_offset": page["offset"] + len(view["observation"]["edges"]),
            }
            cards[key] = view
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

    @staticmethod
    def _reference_scope(body):
        working, index = body["L1"], body["L2"]
        cards, case = working["cards"], working["focus_case"]
        included = set(cards)
        if case:
            included.add(case["case_id"])
            included.update(case["frontier"])
        included.update(h["hypothesis_id"] for h in working["hypotheses"])
        included.update(g["gap_id"] for g in working["gaps"])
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
        return included, addressable | included

    def _package_context(
        self,
        observation,
        memory,
        focus,
        body,
        refs,
        hypotheses,
        actual,
        messages,
        registry,
    ):
        included, addressable = self._reference_scope(body)
        cards, index = body["L1"]["cards"], body["L2"]
        context = {
            "available_tool_names": sorted(registry.specs),
            "decision_schema": model_schema(registry.model_tools),
            "memory_version": memory.version,
            "visible_until_exclusive": observation["visible_until_exclusive"],
            "focus_case_id": focus,
            "included_record_ids": sorted(included),
            "addressable_record_ids": sorted(addressable),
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


def resolve_context(config, policy_config, tokenizer=None, model=None, **components):
    """解析模型元数据与实验覆盖值，返回 builder 和实际输出上限。

    API /models 不保证提供容量字段；缺失时要求配置 model_info，绝不猜容量。
    本地按实际 chat template 计数；API 可使用独立 tokenizer 并记录计数方式。
    """
    if config.keys() & {"context_budget", "context_limits"}:
        raise ValueError(
            "use context.max_input_tokens and context.limits, not top-level context aliases"
        )
    options = dict(config.get("context", {}))
    allowed = {
        "max_input_tokens",
        "max_output_tokens",
        "model_info",
        "tokenizer",
        "safety_margin_tokens",
        "limits",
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
        if model is not None and kwargs != {"enable_thinking": False}:
            raise ValueError(
                "local context template must match LocalPolicy/SFT enable_thinking=False"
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
            limits=options.get("limits"),
            tool_exposure=options.get("tool_exposure"),
            message_counter=counter,
            model_context=resolved,
            **components,
        ),
        output,
    )
