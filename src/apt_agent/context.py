"""从当前证据与记忆构建策略上下文。"""

from __future__ import annotations

import copy

from env.schemas import PHASE_MEMORY_OPS
from storage import canonical, digest

# 上下文构建和案件调度共同决定本轮策略输入，集中在一个模块；案件状态仍由 memory 管理。
# 调度活跃案件并在上下文预算内组织策略输入。


def load_policy_prompt():
    """从版本控制的文本模板读取提示词，安装后也不依赖当前目录。"""
    from config import resource_root

    return (resource_root() / "prompts/agent.txt").read_text().rstrip("\n")


# 按照案件状态与调查优先级选择当前关注案件。
class Scheduler:
    # 从案件记忆中选择本轮需要处理的案件。
    def select(self, memory, now):
        cases = [
            c
            for c in memory.cases.values()
            if c["status"] not in ("closed_benign", "merged")
        ]

        # 计算案件排序依据以稳定选择调查焦点。
        def rank(c):
            gap = sum(
                g["case_id"] == c["case_id"]
                and g["status"] == "open"
                and (g["wait_until"] is None or now >= g["wait_until"])
                for g in memory.gaps.values()
            )
            return (
                -bool(c["wake_reasons"]),
                -("alert_activity" in c["wake_reasons"]),
                -gap,
                -c["priority"],
                c["last_review"],
                c["case_id"],
            )

        return min(cases, key=rank)["case_id"] if cases else None


# 将任务、观测和案件记忆整理为策略消息。
class ContextBudgetExceeded(ValueError):
    """必需上下文超过预算；与实现错误分开处理。"""


class ContextBuilder:
    def __init__(self, token_budget=16384, token_counter=None, limits=None):
        self.limits = {
            "cases": 20,
            "cards": 30,
            "entities": 40,
            "alerts": 20,
            "candidates": 20,
            "hypotheses": 4,
            "recent_actions": 3,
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
        # Byte length is a conservative bound until a serving tokenizer is supplied.
        self.count = token_counter or (lambda text: len(text.encode("utf-8")))

    # 在输入预算内构建包含工具和调查状态的消息。
    def build(self, observation, memory, registry):
        # 为禁用记忆的消融配置构造不依赖案件状态的上下文。
        if getattr(self, "disable_memory", False):
            memory = copy.deepcopy(memory)
            start = (observation.get("window") or {}).get(
                "window_start", observation["visible_until_exclusive"]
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
        focus = (
            Scheduler().select(memory, observation["visible_until_exclusive"])
            or memory.focus
        )
        case = copy.deepcopy(memory.cases.get(focus))
        fresh = observation.get("last_result") or {}
        # fetch 返回既有卡片，不生成新卡 ID；按实际返回的卡片恢复本轮可见内容。
        fetched_refs = [
            card[key]
            for card in fresh.get("payload", {}).get("cards", [])
            for key in ("anomaly_id", "evidence_id", "knowledge_id")
            if key in card
        ]
        required_retrieval_refs = {
            card[key]
            for card in fresh.get("payload", {}).get("cards", [])
            for key in ("evidence_id", "knowledge_id")
            if key in card
        }
        refs = set(
            fetched_refs
            + fresh.get("evidence_card_ids", [])
            + fresh.get("anomaly_card_ids", [])
            + fresh.get("knowledge_card_ids", [])
        )
        case_refs = set()
        if case:
            case_refs.update(
                case["supporting_evidence"]
                + case["refuting_evidence"]
                + case["conflicting_evidence"]
                + case["anomaly_refs"]
                + case["knowledge_refs"]
            )
        refs.update(case_refs)
        # 案件关联证据保留；新查询按返回顺序展开有限张卡，其余仍通过稳定 ID 检索。
        fresh_refs = list(
            dict.fromkeys(
                fetched_refs
                + fresh.get("anomaly_card_ids", [])
                + fresh.get("evidence_card_ids", [])
                + fresh.get("knowledge_card_ids", [])
            )
        )
        selected_refs = (
            sorted(case_refs)
            + [key for key in fresh_refs if key not in case_refs][
                : self.limits["cards"]
            ]
        )
        cards = {
            key: copy.deepcopy(
                memory.evidence.get(
                    key, memory.anomalies.get(key, memory.knowledge.get(key))
                )
            )
            for key in selected_refs
        }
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
        # Paginated indexes contain only a bounded newest slice. Older records stay
        # addressable through known stable IDs; they are never physically deleted.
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
        }
        body = {
            "L0": {
                "phase_memory_operations": {
                    k.lower(): sorted(v) for k, v in PHASE_MEMORY_OPS.items()
                },
                "short_horizon_ns": observation.get("short_horizon_ns"),
                "tool_target_levels": {
                    name: spec.target_levels for name, spec in registry.specs.items()
                },
                "tool_temporal_scopes": {
                    name: spec.temporal_scopes for name, spec in registry.specs.items()
                },
                "tool_phases": {
                    name: spec.allowed_phases for name, spec in registry.specs.items()
                },
                "schema": observation.get("schema", {}),
                "detector_catalog": observation.get("catalog", []),
                "detector_processing": observation.get("detector_processing", {}),
                "knowledge_manifest_hash": observation.get("knowledge_manifest_hash"),
                "tool_limits": observation.get("tool_limits", {}),
            },
            "L1": working,
            "L2": index,
        }
        from env.schemas import DecisionEnvelope

        system = (
            load_policy_prompt()
            + "\nDecision schema: "
            + canonical(DecisionEnvelope.model_json_schema())
        )

        # 将当前选中的上下文内容封装为对话消息。
        def messages():
            return [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": canonical(
                        {"context": body, "tools": registry.descriptors()}
                    ),
                },
            ]

        if self.count(canonical(messages())) > self.token_budget:
            working["recent_actions"] = []
            for key, card in cards.items():
                # 本轮主动取回/查询的正文必须可见；否则会陷入“取回后再取回”。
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
        # 新查询卡可按需重新取回，不能让批量返回挤掉案件关系、缺口和触发条件。
        optional_cards = [
            key
            for key in cards
            if key not in case_refs and key not in required_retrieval_refs
        ]
        while self.count(canonical(messages())) > self.token_budget and optional_cards:
            cards.pop(optional_cards.pop())
        # Remove index entries before any evidence relationship/gap/trigger.
        while self.count(canonical(messages())) > self.token_budget and any(
            index.values()
        ):
            key = max(index, key=lambda k: len(index[k]))
            if index[key]:
                index[key].pop(0)
        actual = self.count(canonical(messages()))
        if actual > self.token_budget:
            raise ContextBudgetExceeded(
                "context structural minimum exceeds token budget"
            )
        included = set(cards)
        if case:
            included.add(case["case_id"])
            included.update(case["frontier"])
        included.update(
            h["hypothesis_id"] for h in hypotheses[: self.limits["hypotheses"]]
        )
        included.update(g["gap_id"] for g in gaps)
        for key, items in index.items():
            if key == "cases":
                included.update(c["case_id"] for c in items)
            else:
                included.update(items)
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
            "omitted_record_counts": {
                "cards": len(refs) - len(cards),
                "knowledge": len(memory.knowledge) - len(index["knowledge_ids"]),
                "hypotheses": max(0, len(hypotheses) - self.limits["hypotheses"]),
                "evidence": len(memory.evidence) - len(index["evidence_ids"]),
                "anomalies": len(memory.anomalies) - len(index["anomaly_ids"]),
            },
            "token_budget": self.token_budget,
            "selection_limits": self.limits,
            "serialized_token_count": actual,
            "body": body,
            "messages": messages(),
        }
        context["context_hash"] = digest(context)
        context["context_id"] = "CTX-" + context["context_hash"][7:27]
        return context
