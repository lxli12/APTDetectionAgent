"""案件处置复核复用主模型、共享预算和只读工具合同。"""

from __future__ import annotations

import copy
import json
import logging
import time

import jsonschema
from pydantic import BaseModel, ConfigDict, Field, model_validator

from apt_detection_agent.environment.tools.feedback import PublicValidationError, generation_error, is_contract_error, public_validation_error
from apt_detection_agent.environment.tools.interface import fragment_coverage_key, model_schema, parse_page_token
from apt_detection_agent.models.messages import chat_messages, load_prompt
from apt_detection_agent.utils.configuration import ablation_settings, agent_defaults, context_budgets, context_settings
from apt_detection_agent.utils.storage import canonical

logger = logging.getLogger("apt_detection_agent.review")

REVIEW_TOOLS = frozenset({"query_detector", "query_entity_events", "read_detail", "read_memory", "search_observed_entities", "read_audit_events"})


class ReviewerAgentConfig(BaseModel):
    """冻结复核开关与生成重试次数，输入与输出预算复用主调查配置。"""

    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool = Field(default_factory=lambda: agent_defaults()["reviewer_agent"]["enabled"])
    retry_limit: int = Field(default_factory=lambda: agent_defaults()["reviewer_agent"]["retry_limit"], ge=0)

    @model_validator(mode="before")
    @classmethod
    def shared_budget(cls, value):
        """读取旧冻结配置时移除已撤销的复核比例，预算统一由主调查提供。"""
        if isinstance(value, dict) and "output_ratio" in value:
            return {k: v for k, v in value.items() if k != "output_ratio"}
        return value


class ReviewerAgent:
    """在良性结案与切窗交接前复核案件处置。"""

    def __init__(self, policy, builder, validator, env, config=None, ablations=None):
        """绑定共享策略、上下文计数、校验器与环境，派生处置复核开关。"""
        self.policy = policy
        self.builder = builder
        self.validator = validator
        self.env = env
        self.config = ReviewerAgentConfig.model_validate(config or {}).model_dump()
        flags = ablation_settings(ablations)
        self.reviewer_agent_enabled = self.config["enabled"] and not flags["no_reviewer_agent"]

    def review_disposition(self, run, decision, parent):
        """在真实提交前统一检查正式良性结案与本轮有非告警变化的未关闭案件交接。"""
        if not self.reviewer_agent_enabled:
            return
        memory = decision._prepared_memory or run.memory
        advancing = decision.action.tool_name == "advance_time"
        closing = {
            op.arguments.case_id for op in decision.memory_ops
            if op.op == "manage_case" and op.arguments.operation == "close" and op.arguments.data.get("outcome") == "benign"
        }
        case_ids = memory.ledger.candidates(memory, advancing, closing)
        blockers = memory.ledger.blockers(self.env.visible_until, None if advancing else closing) if advancing or closing else []
        if blockers:
            public = [{key: row[key] for key in ("obligation_id", "case_id", "question", "source_subject", "page_scope", "next_action", "raw_read") if key in row} for row in blockers]
            raise PublicValidationError(
                "STATE_CONFLICT: current released data has open action obligations "
                + json.dumps(public, ensure_ascii=False)
                + '; Execute the listed bounded actions, or explicitly close the owning case with "outcome":"inconclusive", a conclusion and sources after resolving or cancelling its tasks, then retry.'
            )
        if not case_ids:
            return
        contracts = self._query_contracts()
        context = self._build_case_disposition(memory, case_ids, run.observation["schema"], contracts)
        key = memory.ledger.review_key(context["body"]["proposals"], context["body"]["coverage"])
        cached = run.memory.ledger["reviews"].get(key)
        started = time.perf_counter()
        attempts, output, error = [], None, None
        base_context = sent_context = context
        review, expected = (cached["review"], cached["expected_actions"]) if cached else (None, None)
        if not cached:
            for attempt in range(self.config["retry_limit"] + 1):
                if context["serialized_token_count"] > context["token_budget"]:
                    error = "DISPOSITION_REVIEW_UNAVAILABLE: disposition review input exceeds the shared input budget; Explicitly close the case as inconclusive with sources or narrow pending case records before retrying."
                    break
                try:
                    sent_context, rejected = context, None
                    output = self.policy.act(context)
                    attempts.append({
                        "attempt": attempt + 1, "response": output.decision, "raw_response": output.raw_response,
                        "usage": output.usage, "provider_metadata": output.provider_metadata,
                    })
                    failure = generation_error(output.decision)
                    if failure:
                        raise PublicValidationError(str(failure))
                    normalized = self._normalize_continuations(output.decision, memory)
                    rejected = normalized if isinstance(normalized, dict) and isinstance(normalized.get("cases"), list) else None
                    jsonschema.Draft202012Validator(context["decision_schema"]).validate(normalized)
                    expected = self._disposition_actions(normalized, case_ids, memory, contracts, run.observation)
                    review = normalized
                    error = None
                    break
                except Exception as exc:
                    feedback = str(public_validation_error(exc)) if is_contract_error(exc) else type(exc).__name__ + ": " + str(exc)
                    attempts.append({"attempt": attempt + 1, "error": feedback})
                    error = "DISPOSITION_REVIEW_UNAVAILABLE: no valid independent disposition was produced; Retry after resolving the reported generation or service failure, or explicitly close as inconclusive. " + feedback
                    if attempt < self.config["retry_limit"]:
                        context = self._case_disposition_retry(base_context, feedback, rejected)
        accepted = review is not None and all(row["verdict"] == "allow" for row in review["cases"])
        if review is not None:
            memory.ledger.apply_review(review, expected, key, self.env.visible_until)
            entry = {"review": copy.deepcopy(review), "expected_actions": copy.deepcopy(expected)}
            memory.ledger["reviews"][key] = entry
            updated = copy.deepcopy(context["body"]["proposals"])
            for proposal in updated:
                proposal["obligations"] = [row for row in memory.ledger.visible_obligations() if row["case_id"] == proposal["case"]["case_id"]]
            updated_key = memory.ledger.review_key(updated, context["body"]["coverage"])
            memory.ledger["reviews"][updated_key] = entry
            if not accepted:
                memory.ledger.touch(case_ids)
            if memory is not run.memory and not accepted:
                run.memory.ledger["reviews"].update({key: entry, updated_key: entry})
                obligations = run.memory.ledger["obligations"]
                obligations.update({
                    oid: copy.deepcopy(row) for oid, row in memory.ledger["obligations"].items()
                    if row["status"] == "open" and row["origin"] == key
                })
                run.memory.ledger.touch(case_ids)
        elapsed = time.perf_counter() - started
        run.case_disposition_seconds += elapsed
        run.recorder.append("case_disposition", {
            "context": sent_context, "accepted": accepted, "reused_review": bool(cached),
            "response": review, "attempts": attempts, "policy_seconds": elapsed,
            "usage": output.usage if output else {}, "error": error,
        }, parent)
        logger.info("案件处置复核%s｜案件=%s｜复用=%s｜耗时=%.2f秒", "通过" if accepted else "未通过", len(case_ids), bool(cached), elapsed)
        if not accepted:
            if review is not None:
                error = (
                    "DISPOSITION_REVIEW: material investigation questions remain; "
                    + json.dumps(review, ensure_ascii=False, separators=(",", ":"))
                    + '; Execute the indicated actions or reassess the cited observations; alternatively explicitly close as "inconclusive" with conclusion and sources after resolving or cancelling unfinished tasks, preserving deferred obligations.'
                )
            raise PublicValidationError(error)

    def _query_contracts(self):
        """从当前工具注册表提取复核可用的只读查询合同。"""
        return {
            name: {"description": spec.description, "parameters": spec.input_schema}
            for name, spec in self.env.registry.specs.items()
            if name in REVIEW_TOOLS
        }

    def _count_messages(self, messages):
        """复用主上下文构建器的精确消息计数器。"""
        return self.builder.message_counter(messages) if self.builder.message_counter else self.builder.count(canonical(messages))

    def _max_output_tokens(self):
        """复用主调查输出预算，不维护独立复核比例。"""
        limits = context_budgets(context_settings())
        return self.builder.model_context.get("max_output_tokens", limits["max_output_tokens"])

    def _build_case_disposition(self, memory, case_ids, data_scope, query_contracts):
        """为结案及切窗构造增量证据视图，旧证据以定位符引用，超出预算时按最新优先装入。"""
        proposals, coverage, incremental_refs, cited_refs, source_queries = [], {}, set(), set(), set()
        for cid in case_ids:
            case = memory.cases[cid]
            notes = [copy.deepcopy(row) for row in memory.notes.values() if row["case_id"] == cid]
            tasks = [copy.deepcopy(row) for row in memory.tasks.values() if row["case_id"] == cid]
            obligations = [row for row in memory.ledger.visible_obligations() if row["case_id"] == cid]
            rows = memory.ledger.coverage(cid, unreviewed=True)
            incremental_refs.update(key for row in rows for key in row["record_ids"])
            incremental_refs.update(source["record_id"] for source in case.get("conclusion_sources", []) if "record_id" in source)
            for row in obligations:
                for source in row.get("basis_sources", []):
                    if "record_id" in source:
                        incremental_refs.add(source["record_id"])
                    elif "query_ref" in source:
                        source_queries.add(source["query_ref"])
            cited_refs.update(incremental_refs)
            cited_refs.update(memory.case_record_ids(cid))
            for row in [*notes, *tasks]:
                for source in row.get("sources", row.get("conclusion_sources", [])):
                    if "record_id" in source:
                        cited_refs.add(source["record_id"])
                    elif "query_ref" in source:
                        source_queries.add(source["query_ref"])
            proposals.append({
                "case": copy.deepcopy(case), "notes": notes, "tasks": tasks,
                "reviewed_delivery_count": memory.ledger["reviewed_delivery_counts"].get(cid, 0), "obligations": obligations,
            })
            coverage[cid] = rows
        record_ids = sorted(cited_refs & memory.presented_records)
        query_ids = sorted(({row["call_id"] for rows in coverage.values() for row in rows} | source_queries) & memory._query_receipts.keys())
        sources = []
        for name, ids in (("record_id", record_ids), ("query_ref", query_ids)):
            if ids:
                sources.append({"type": "object", "properties": {name: {"enum": ids}}, "required": [name], "additionalProperties": False})
        action_schema = model_schema([{"name": name, "parameters": copy.deepcopy(contract["parameters"])} for name, contract in query_contracts.items()])["properties"]["action"]
        obligation = {
            "type": "object",
            "properties": {
                "question": {"type": "string", "minLength": 1}, "decision_relevance": {"type": "string", "minLength": 1},
                "basis_sources": {"type": "array", "items": {"anyOf": sources}, "minItems": 1},
                "source_subject": {"type": "string", "description": "For a frozen member group/page, identify the source entity of the requested evidence."},
                "completion_kind": {"enum": ["action", "judgment"]},
                "next_action": {"anyOf": [{"$ref": "#/$defs/investigation_action"}, {"type": "null"}]},
            },
            "required": ["question", "decision_relevance", "basis_sources", "completion_kind", "next_action"], "additionalProperties": False,
        }
        new_obligations = {"type": "array", "items": obligation} if sources else {"type": "array", "maxItems": 0}
        result = {
            "type": "object",
            "properties": {"case_id": {"enum": case_ids}, "verdict": {"enum": ["allow", "needs_evidence"]}, "reason": {"type": "string", "minLength": 1}, "obligations": new_obligations},
            "required": ["case_id", "verdict", "reason", "obligations"], "additionalProperties": False,
        }
        schema = {
            "type": "object",
            "properties": {"cases": {"type": "array", "items": result, "minItems": len(case_ids), "maxItems": len(case_ids)}},
            "required": ["cases"], "additionalProperties": False, "$defs": {"investigation_action": action_schema},
        }
        system = load_prompt("case_disposition").partition("--- RETRY ---")[0] + "\nResponse schema: " + canonical(schema)
        deliveries = memory.evidence_deliveries(incremental_refs)
        historical_locators = sorted((cited_refs - incremental_refs) & memory.presented_records)
        body = {
            "proposals": proposals, "coverage": coverage, "evidence_deliveries": deliveries,
            **({"historical_record_locators": [{"record_id": rid, "read": {"tool_name": "read_detail", "arguments": {"ref": {"kind": "record", "id": rid}}}} for rid in historical_locators]} if historical_locators else {}),
            "data_scope": data_scope, "query_contracts": query_contracts,
        }
        messages = chat_messages(system, body)
        count = self._count_messages(messages)
        if count > self.builder.token_budget and deliveries:
            body, messages, count = self._pack_disposition_deliveries(system, body, deliveries)
        return {
            "purpose": "case_disposition", "messages": messages, "body": body, "decision_schema": schema,
            "serialized_token_count": count, "token_budget": self.builder.token_budget,
            "max_output_tokens": self._max_output_tokens(),
        }

    def _pack_disposition_deliveries(self, system, body, deliveries):
        """增量交付仍超共享输入预算时，按最新优先装入正文，其余降级为定位符并确保追加定位符后不超预算。"""
        kept, omitted = [], []
        base = {**body, "evidence_deliveries": []}
        existing_locators = list(base.get("historical_record_locators", []))

        def build_candidate(kept_items, omitted_ids):
            cand = {**base, "evidence_deliveries": list(kept_items)}
            if omitted_ids:
                locators = list(existing_locators)
                seen = {row["record_id"] for row in locators}
                for rid in dict.fromkeys(omitted_ids):
                    if rid not in seen:
                        locators.append({"record_id": rid, "read": {"tool_name": "read_detail", "arguments": {"ref": {"kind": "record", "id": rid}}}})
                        seen.add(rid)
                cand["historical_record_locators"] = locators
            msgs = chat_messages(system, cand)
            return cand, msgs, self._count_messages(msgs)

        def record_ids(item):
            return [rec["record_id"] for rec in item.get("records", []) if isinstance(rec, dict) and rec.get("record_id")]

        for item in reversed(deliveries):
            _, _, cand_count = build_candidate([item, *kept], omitted)
            if cand_count <= self.builder.token_budget:
                kept.insert(0, item)
            else:
                omitted.extend(record_ids(item))
        final_body, messages, count = build_candidate(kept, omitted)
        while kept and count > self.builder.token_budget:
            dropped = kept.pop(0)
            omitted.extend(record_ids(dropped))
            final_body, messages, count = build_candidate(kept, omitted)
        return final_body, messages, count

    def _case_disposition_retry(self, context, feedback, rejected):
        """让复核能局部修正上一份正文，并复用原有输入预算。"""
        retry = load_prompt("case_disposition").partition("--- RETRY ---")[2].replace("{{error}}", feedback)
        correction = {"role": "user", "content": retry}
        messages = [*context["messages"], {"role": "assistant", "content": canonical(rejected)}, correction] if rejected else [*context["messages"], correction]
        count = self._count_messages(messages)
        if rejected and count > context["token_budget"]:
            messages = [*context["messages"], correction]
            count = self._count_messages(messages)
        return {**context, "messages": messages, "serialized_token_count": count}

    def _disposition_actions(self, review, case_ids, memory, contracts, observation):
        """复用主调查合同解析复核动作，拒绝当前数据与工具无法执行的建议。"""
        rows = review["cases"]
        if sorted(row["case_id"] for row in rows) != case_ids:
            raise PublicValidationError('INVALID_REVIEW: cases are missing or repeated; Return every supplied "case_id" exactly once.')
        expected = {}
        schema = model_schema([{"name": name, "parameters": contract["parameters"]} for name, contract in contracts.items()])
        for case_index, row in enumerate(rows):
            if (row["verdict"] == "allow") != (not row["obligations"]):
                raise PublicValidationError('INVALID_REVIEW: verdict conflicts with obligations; Use "allow" with no obligations or "needs_evidence" with specific supported obligations.')
            if row["verdict"] == "allow" and any(
                item["case_id"] == row["case_id"] and item["status"] == "open" and item["completion_kind"] == "action"
                for item in memory.ledger["obligations"].values()
            ):
                raise PublicValidationError('INVALID_REVIEW: open action obligations remain; Return "needs_evidence" with the still-required bounded action.')
            actions = []
            for item_index, item in enumerate(row["obligations"]):
                action = item["next_action"]
                if (item["completion_kind"] == "action") != (action is not None):
                    raise PublicValidationError('INVALID_REVIEW: obligation kind conflicts with next_action; Supply an executable "next_action" for action obligations and null for judgment obligations.')
                if action is None:
                    actions.append(None)
                    continue
                try:
                    resolved = self.validator.resolve(
                        {"action": action},
                        {"decision_schema": schema, "available_tool_names": list(contracts), "focus_case_id": row["case_id"], "window": observation["window"]},
                        self.env, memory,
                    )
                    prepared = self.env.validate(resolved.action, action)
                except PublicValidationError as exc:
                    raise PublicValidationError(exc, field=f"cases[{case_index}].obligations[{item_index}].next_action") from exc
                act_args = prepared.action.arguments
                if (
                    prepared.action.tool_name == "query_entity_events"
                    and act_args.get("operation") == "timeline"
                    and action.get("arguments", {}).get("page_token")
                    and not act_args.get("relation_types")
                    and not act_args.get("peer_node_uuids")
                ):
                    raise PublicValidationError('INVALID_REVIEW: action obligation cannot require paging an unfiltered timeline; Use a bounded inventory ("process_overview", "file_lineage", "flow_peers") or a filtered timeline with "relation_types" or "peer_node_uuids".')
                if "fragment_ref" in act_args:
                    key = fragment_coverage_key(act_args["fragment_ref"], act_args.get("path", []))
                    intervals = memory.presented_pages.get(key, ())
                    if intervals:
                        end = memory.read_memory(act_args)["fragment"]["total"]
                        if any(lo <= act_args.get("offset", 0) and hi >= end for lo, hi in intervals):
                            raise PublicValidationError("INVALID_REVIEW: this fragment was fully displayed. Assess it or identify an unread source.")
                if act_args.get("node_uuid"):
                    if item.get("source_subject", act_args["node_uuid"]) != act_args["node_uuid"]:
                        raise PublicValidationError("INVALID_REVIEW: source_subject differs from the requested node_uuid. Select the evidence source for this question.")
                    item["source_subject"] = act_args["node_uuid"]
                group = self.env.overview_groups.get(act_args["result_ref"]) if "result_ref" in act_args else None
                if group is not None:
                    subject = group.get("source_subject", group["node_uuid"])
                    if item.get("source_subject") != subject:
                        raise PublicValidationError(f'INVALID_REVIEW: the requested frozen group belongs to {subject}. Select evidence for the intended subject or explicitly ask about this source.')
                    identity, offset = parse_page_token(act_args["page_token"]) if act_args.get("page_token") else (group.get("page_query_id"), 0)
                    total = len(group["members"])
                    first = offset + 1 if offset < total else 0
                    last = min(total, offset + self.env.task.tool_limits["read_detail"]["record_members_per_page"])
                    if not first or any(lo <= first and hi >= last for lo, hi in memory.presented_pages.get(identity, ())):
                        raise PublicValidationError("INVALID_REVIEW: no unread members remain on this page. Assess delivered evidence or identify a distinct material gap.")
                    item["page_scope"] = {"result_ref": act_args["result_ref"], "start": first, "end": last}
                actions.append(prepared.action.model_dump())
            expected[row["case_id"]] = actions
        return expected

    def _normalize_continuations(self, review, memory):
        """在复核结构校验前沿用主调查的已知游标归一规则，原始响应留在轨迹。"""
        if not isinstance(review, dict) or not isinstance(review.get("cases"), list):
            return review
        normalized = copy.deepcopy(review)
        for row in normalized["cases"]:
            if not isinstance(row, dict) or not isinstance(row.get("obligations"), list):
                continue
            for item in row["obligations"]:
                if isinstance(item, dict) and isinstance(item.get("next_action"), dict):
                    item["next_action"] = self.validator.normalize_continuation(item["next_action"], self.env, memory)
        return normalized
