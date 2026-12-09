"""独立复核代理：统一承担告警批量复核与案件处置复核，复用主模型与工具合同。"""

from __future__ import annotations

import copy
import json
import logging
import time

import jsonschema
from pydantic import BaseModel, ConfigDict, Field, model_validator

from apt_detection_agent.agent.memory.retrieval import freeze_fragment
from apt_detection_agent.environment.tools.feedback import PublicValidationError, generation_error, is_contract_error, public_validation_error
from apt_detection_agent.environment.tools.interface import model_schema
from apt_detection_agent.models.messages import chat_messages, load_prompt
from apt_detection_agent.utils.configuration import ablation_settings, agent_defaults, context_budgets, context_settings
from apt_detection_agent.utils.storage import canonical, digest

logger = logging.getLogger("apt_detection_agent.review")

REVIEW_TOOLS = frozenset({"query_detector", "query_entity_events", "read_detail", "read_memory", "search_observed_entities", "read_audit_events"})


class AlertReviewConfig(BaseModel):
    """冻结复核开关与生成重试次数，输入与输出预算复用主调查配置。"""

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


class ReviewAgent:
    """按独立消融开关分别执行告警复核与案件处置复核，不修改主模型推理历史。"""

    def __init__(self, policy, builder, validator, env, config=None, ablations=None):
        """绑定共享策略、上下文计数、校验器与环境，分别派生两类复核开关。"""
        self.policy = policy
        self.builder = builder
        self.validator = validator
        self.env = env
        self.config = AlertReviewConfig.model_validate(config or {}).model_dump()
        flags = ablation_settings(ablations)
        self.alert_review_enabled = self.config["enabled"] and not flags["no_alert_review"]
        self.disposition_review_enabled = self.config["enabled"] and not flags["no_disposition_review"]

    def review_alerts(self, run, decision, parent):
        """复核预演中实际会保存的新增及改判告警版本，避免同批中间版本绕过复核。"""
        if not self.alert_review_enabled or decision._prepared_memory is None:
            return None
        proposals = []
        changes = decision._prepared_memory.alert_history[len(run.memory.alert_history):]
        previous = dict(run.memory.alerts)
        for alert in changes:
            aid = alert["alert_id"]
            prior = previous.get(aid, {})
            previous[aid] = alert
            if alert["status"] != "active":
                continue
            existing = {node["node_uuid"]: node for node in prior.get("nodes", [])}
            changed = [
                node for node in alert["nodes"]
                if node["node_uuid"] not in existing or any(node[field] != existing[node["node_uuid"]][field] for field in ("reason", "sources"))
            ]
            if changed:
                proposals.append({
                    "case_id": alert["case_id"], "alert_id": aid, "alert_version": alert["version"],
                    "operation": "update" if prior else "publish", "summary": alert["summary"], "review_nodes": changed,
                })
        if not proposals:
            for alert in changes:
                approved = decision._prepared_memory.ledger["approved_alerts"].get(alert["alert_id"])
                if alert["status"] == "active" and approved and approved["version"] == alert["version"] - 1:
                    decision._prepared_memory.ledger.confirm_alerts([alert], approved["review_key"])
            return None
        query_contracts = self._query_contracts()
        context = self._build_alert_review(run.memory, proposals, run.observation["schema"], query_contracts)

        def proposal_key(items):
            """忽略本次自动生成的告警版本标识，严格比较提交内容和依据。"""
            return digest([{k: v for k, v in item.items() if k != "alert_version" and (k != "alert_id" or item["operation"] == "update")} for item in items])

        key = proposal_key(proposals)
        cached = run.memory.pending_alert_reviews.get(key)
        output, error, review = None, None, None
        accepted, requested = False, False
        attempts = []
        started = time.perf_counter()
        reuse = bool(cached and cached.get("status") in {"correction_ready", "awaiting_correction"} and (cached.get("review") or {}).get("verdict") == "allow")
        if reuse:
            review = cached["review"]
        else:
            for attempt in range(self.config["retry_limit"] + 1):
                try:
                    if context["serialized_token_count"] > context["token_budget"]:
                        error = "EVIDENCE_REVIEW_UNAVAILABLE: evidence exceeds the shared input budget; Retain the proposal and retrieve bounded exact evidence before retrying."
                        break
                    requested = True
                    output = self.policy.act(context)
                    failure = generation_error(output.decision)
                    attempts.append({
                        "attempt": attempt + 1, "response": output.decision, "raw_response": output.raw_response,
                        "usage": output.usage, "provider_metadata": output.provider_metadata, "generation_error": failure,
                    })
                    if failure:
                        error = "EVIDENCE_REVIEW_UNAVAILABLE: " + str(failure) + " The proposal remains pending review."
                        continue
                    errors = list(jsonschema.Draft202012Validator(context["decision_schema"]).iter_errors(output.decision))
                    if errors:
                        feedback = " ".join(dict.fromkeys(str(public_validation_error(exc, prefix=("review",))) for exc in errors))
                        error = "EVIDENCE_REVIEW_UNAVAILABLE: invalid reviewer result; " + feedback + " Retry the same proposal."
                        context = self._alert_review_retry(context, feedback)
                        continue
                    action_err = self._validate_alert_review_actions(output.decision, proposals, query_contracts, run.observation, run.memory)
                    if action_err:
                        error = "EVIDENCE_REVIEW_UNAVAILABLE: invalid reviewer result; " + action_err + " Retry the same proposal."
                        context = self._alert_review_retry(context, action_err)
                        continue
                    review = output.decision
                    error = None
                    break
                except Exception as exc:
                    error = "EVIDENCE_REVIEW_UNAVAILABLE: reviewer request failed; Retry the pending proposal after resolving the reported service failure."
                    attempts.append({"attempt": attempt + 1, "error_type": type(exc).__name__, "error": str(exc)})
        if review is not None:
            # verdict=="allow" 真正非阻断；corrections 作为非阻断措辞建议随结果返回主模型。
            accepted = review["verdict"] == "allow"
            if not accepted:
                error = (
                    "EVIDENCE_REVIEW: proposal requires evidence; "
                    + json.dumps(review, ensure_ascii=False, separators=(",", ":"))
                    + " Resolve participation gaps with cited observations and resubmit."
                )
        if accepted:
            run.memory.pending_alert_reviews.pop(key, None)
            for sibling in ("original_key", "corrected_key"):
                if cached and cached.get(sibling):
                    run.memory.pending_alert_reviews.pop(cached[sibling], None)
            decision._prepared_memory.pending_alert_reviews = copy.deepcopy(run.memory.pending_alert_reviews)
            decision._prepared_memory.ledger.confirm_alerts([decision._prepared_memory.alerts[proposal["alert_id"]] for proposal in proposals], key)
        else:
            pending = {
                "status": "needs_evidence" if review is not None else "unavailable",
                "proposals": proposals, "review": review,
                "retry": "Resubmit the complete proposal after following the review feedback.",
            }
            pending["read"] = freeze_fragment(run.memory, pending)["read"]
            run.memory.pending_alert_reviews[key] = pending
        elapsed = time.perf_counter() - started
        run.alert_review_seconds += elapsed
        run.recorder.append("alert_review", {
            "context": context, "proposals": proposals, "accepted": accepted, "model_requested": requested,
            "response": review if review is not None else output.decision if output is not None else None,
            "raw_response": output.raw_response if output is not None else getattr(self.policy, "last_raw_response", None) if requested else None,
            "usage": output.usage if output is not None else {},
            "provider_metadata": output.provider_metadata if output is not None else {},
            "error": error, "policy_seconds": elapsed, "attempts": attempts, "reused_review": reuse,
        }, parent)
        logger.info("告警批量复核%s｜告警提案=%s｜耗时=%.2f秒", "通过" if accepted else "未通过", len(proposals), elapsed)
        if not accepted:
            raise PublicValidationError(error)
        return review

    def review_disposition(self, run, decision, parent):
        """在真实提交前统一检查正式良性结案与本轮有非告警变化的未关闭案件交接。"""
        if not self.disposition_review_enabled:
            return
        memory = decision._prepared_memory or run.memory
        advancing = decision.action.tool_name == "advance_time"
        closing = {
            op.arguments.case_id for op in decision.memory_ops
            if op.op == "manage_case" and op.arguments.operation == "close" and op.arguments.data.get("outcome") == "benign"
        }
        reconsider = memory.ledger.reconsider_cases(memory) if advancing or closing else set()
        if not advancing:
            reconsider &= closing
        case_ids = sorted(set(memory.ledger.candidates(memory, advancing, decision.memory_ops)) | reconsider)
        blockers = memory.ledger.blockers(self.env.visible_until, None if advancing else closing) if advancing or closing else []
        blockers = [row for row in blockers if row["case_id"] not in reconsider]
        if blockers:
            public = [{key: row[key] for key in ("obligation_id", "case_id", "question", "next_action", "raw_read") if key in row} for row in blockers]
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
        review, expected = (cached["review"], cached["expected_actions"]) if cached else (None, None)
        if not cached:
            for attempt in range(self.config["retry_limit"] + 1):
                if context["serialized_token_count"] > context["token_budget"]:
                    error = "DISPOSITION_REVIEW_UNAVAILABLE: disposition review input exceeds the shared input budget; Explicitly close the case as inconclusive with sources or narrow pending case records before retrying."
                    break
                try:
                    output = self.policy.act(context)
                    attempts.append({
                        "attempt": attempt + 1, "response": output.decision, "raw_response": output.raw_response,
                        "usage": output.usage, "provider_metadata": output.provider_metadata,
                    })
                    failure = generation_error(output.decision)
                    if failure:
                        raise PublicValidationError(str(failure))
                    jsonschema.Draft202012Validator(context["decision_schema"]).validate(output.decision)
                    expected = self._disposition_actions(output.decision, case_ids, memory, contracts, run.observation)
                    review = output.decision
                    error = None
                    break
                except Exception as exc:
                    feedback = str(public_validation_error(exc)) if is_contract_error(exc) else type(exc).__name__ + ": " + str(exc)
                    attempts.append({"attempt": attempt + 1, "error": feedback})
                    error = "DISPOSITION_REVIEW_UNAVAILABLE: no valid independent disposition was produced; Retry after resolving the reported generation or service failure, or explicitly close as inconclusive. " + feedback
                    context = self._case_disposition_retry(context, feedback)
        accepted = review is not None and all(row["verdict"] == "allow" for row in review["cases"])
        if review is not None:
            memory.ledger.apply_review(review, expected, key, self.env.visible_until)
            for cid in reconsider:
                memory.ledger["obligation_alert_reviews"][cid] = memory.ledger.alert_profile(memory, cid)
            entry = {"review": copy.deepcopy(review), "expected_actions": copy.deepcopy(expected)}
            memory.ledger["reviews"][key] = entry
            updated = copy.deepcopy(context["body"]["proposals"])
            for proposal in updated:
                proposal["obligations"] = [row for row in memory.ledger.visible_obligations() if row["case_id"] == proposal["case"]["case_id"]]
            memory.ledger["reviews"][memory.ledger.review_key(updated, context["body"]["coverage"])] = entry
            if not accepted:
                memory.ledger.touch(case_ids)
            if memory is not run.memory:
                run.memory.ledger["reviews"].update(copy.deepcopy(memory.ledger["reviews"]))
                if not accepted:
                    run.memory.ledger["obligations"].update({oid: copy.deepcopy(row) for oid, row in memory.ledger["obligations"].items() if row["status"] == "open"})
                    for cid in reconsider:
                        if run.memory.ledger.alert_profile(run.memory, cid) == memory.ledger.alert_profile(memory, cid):
                            run.memory.ledger["obligation_alert_reviews"][cid] = memory.ledger.alert_profile(memory, cid)
                    run.memory.ledger.touch(case_ids)
        elapsed = time.perf_counter() - started
        run.case_disposition_seconds += elapsed
        run.recorder.append("case_disposition", {
            "context": context, "accepted": accepted, "reused_review": bool(cached),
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

    def _build_alert_review(self, memory, proposals, data_scope, query_contracts):
        """仅为告警级提案收集实际交付来源，不展开后台卡片或未读成员。"""
        wanted = {source["record_id"] for proposal in proposals for node in proposal["review_nodes"] for source in node["sources"]}
        prior_sources = {
            source["record_id"] for proposal in proposals
            for node in memory.alerts.get(proposal["alert_id"], {}).get("nodes", [])
            for source in node["sources"]
        }
        deliveries = memory.evidence_deliveries(wanted | prior_sources)
        body = {
            "query_contracts": query_contracts, "data_scope": data_scope, "proposals": proposals, "evidence_deliveries": deliveries,
            "authority": "Proposed reasons are unverified assessments. Only the supplied original deliveries establish observed facts. A missing body is not permission to reconstruct it from backend candidates.",
        }
        cases = {proposal["case_id"] for proposal in proposals}
        related = {}
        for index, query in enumerate(memory.queries):
            if query.get("case_id") in cases and query.get("status") == "ok":
                arguments = (query.get("resolved_action") or {}).get("arguments", query.get("arguments", {}))
                locator = {
                    "call_id": query.get("call_id"), "tool_name": query.get("tool"),
                    "scope": {k: arguments[k] for k in ("operation", "node_uuid", "time", "time_range", "direction", "relation_types") if k in arguments},
                }
                for record_id in query.get("displayed_record_ids", []):
                    related[record_id] = (index, locator)
        directory = {}
        for record_id, (index, locator) in related.items():
            group = directory.setdefault(index, {**locator, "submitted_record_ids": [], "record_reads": []})
            group["record_reads"].append({"tool_name": "read_detail", "arguments": {"ref": {"kind": "record", "id": record_id}}})
            if record_id in wanted:
                group["submitted_record_ids"].append(record_id)
        body["delivered_record_directory"] = list(directory.values())
        body["directory_scope"] = "Records actually displayed across released windows for the proposed cases, grouped by original query. record_reads contains exact read_detail actions for original IDs; submitted_record_ids marks those cited in this proposal. Choose relevant IDs to read. Directory entries are locators, not evidence bodies."
        nodes = sorted({node["node_uuid"] for proposal in proposals for node in proposal["review_nodes"]})
        issue = {
            "type": "object",
            "properties": {
                "node_uuid": {"enum": nodes}, "reason": {"type": "string", "minLength": 1},
                "issue_type": {"enum": ["participation", "claim_precision"]}, "next_step": {"type": "string", "minLength": 1},
                "gap_type": {"enum": ["queryable", "uncited_record", "unavailable"]}, "missing_evidence": {"type": "string", "minLength": 1},
            },
            "required": ["node_uuid", "reason", "issue_type", "gap_type", "missing_evidence", "next_step"],
            "additionalProperties": False,
        }
        schema = {
            "type": "object",
            "properties": {"verdict": {"enum": ["allow", "needs_evidence"]}, "reason": {"type": "string", "minLength": 1}, "issues": {"type": "array", "items": issue}},
            "required": ["verdict", "reason", "issues"], "additionalProperties": False,
            "oneOf": [{"properties": {"verdict": {"const": "allow"}, "issues": {"maxItems": 0}}}, {"properties": {"verdict": {"const": "needs_evidence"}, "issues": {"minItems": 1}}}],
        }
        schema["properties"]["investigation_followups"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "case_id": {"enum": sorted(cases)},
                    "basis_record_ids": {"type": "array", "items": {"enum": sorted(wanted | prior_sources | related.keys())}, "minItems": 1},
                    "question": {"type": "string", "minLength": 1}, "next_step": {"type": "string", "minLength": 1},
                },
                "required": ["case_id", "basis_record_ids", "question", "next_step"], "additionalProperties": False,
            },
        }
        schema["required"].append("investigation_followups")
        schema["properties"]["corrections"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"node_uuid": {"enum": nodes}, "reason": {"type": "string", "minLength": 1}, "replacement_reason": {"type": "string", "minLength": 1}},
                "required": ["node_uuid", "reason", "replacement_reason"], "additionalProperties": False,
            },
        }
        schema["required"].append("corrections")
        schema["properties"]["assessment"] = {
            "type": "object",
            "properties": {
                "observed_chain": {"type": "string", "minLength": 1},
                "attack_basis": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"basis_record_ids": {"type": "array", "items": {"enum": sorted(wanted | prior_sources)}, "minItems": 1}, "finding": {"type": "string", "minLength": 1}},
                        "required": ["basis_record_ids", "finding"], "additionalProperties": False,
                    },
                },
                "alternative_and_limits": {"type": "string", "minLength": 1},
            },
            "required": ["observed_chain", "attack_basis", "alternative_and_limits"], "additionalProperties": False,
        }
        schema["required"].append("assessment")
        schema["oneOf"][0]["properties"]["assessment"] = {"properties": {"attack_basis": {"minItems": 1}}}
        schema["$defs"] = {"investigation_action": model_schema([{"name": name, "parameters": copy.deepcopy(contract["parameters"])} for name, contract in query_contracts.items()])["properties"]["action"]}
        for tool in schema["$defs"]["investigation_action"]["oneOf"]:
            if tool["properties"]["tool_name"].get("const") == "read_detail":
                reference = tool["properties"]["arguments"]["properties"]["ref"]
                reference["oneOf"] = [
                    {"type": "object", "properties": {"kind": {"const": "record"}, "id": {"enum": sorted(wanted | prior_sources | related.keys())}}, "required": ["kind", "id"], "additionalProperties": False},
                    *[
                        {**branch, "properties": {**branch["properties"], "kind": {"enum": [kind for kind in branch["properties"]["kind"].get("enum", []) if kind != "record"]}}}
                        if "enum" in branch["properties"]["kind"] else branch
                        for branch in reference["oneOf"]
                    ],
                ]
        issue["properties"]["next_action"] = {"anyOf": [{"$ref": "#/$defs/investigation_action"}, {"type": "null"}]}
        issue["required"].append("next_action")
        followup = schema["properties"]["investigation_followups"]["items"]
        followup["properties"]["next_action"] = {"$ref": "#/$defs/investigation_action"}
        followup["required"].append("next_action")
        system = load_prompt("alert_review").partition("--- RETRY ---")[0] + "\nResponse schema: " + canonical(schema)
        messages = chat_messages(system, body)
        count = self._count_messages(messages)
        if count > self.builder.token_budget and deliveries:
            body, messages, count = self._pack_alert_deliveries(system, body, memory, wanted, prior_sources)
        return {
            "purpose": "alert_review", "messages": messages, "body": body, "decision_schema": schema,
            "serialized_token_count": count, "token_budget": self.builder.token_budget,
            "max_output_tokens": self._max_output_tokens(),
        }

    def _pack_alert_deliveries(self, system, body, memory, wanted, prior_sources):
        """告警复核证据超共享输入预算时，优先保留本轮提案引用证据，历史旧证据按需降级为定位符。"""
        wanted_deliveries = memory.evidence_deliveries(wanted)
        prior_only_deliveries = memory.evidence_deliveries(prior_sources - wanted)
        ordered = [*reversed(wanted_deliveries), *reversed(prior_only_deliveries)]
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

        # 先按优先级尝试装入，装不下则记入 omitted
        for item in ordered:
            _, _, cand_count = build_candidate([*kept, item], omitted)
            if cand_count <= self.builder.token_budget:
                kept.append(item)
            else:
                omitted.extend(record_ids(item))
        # 若追加 omitted 定位符后仍略超预算，按低优先级（kept 末尾）继续降级直至落入预算
        final_body, messages, count = build_candidate(kept, omitted)
        while kept and count > self.builder.token_budget:
            dropped = kept.pop()
            omitted.extend(record_ids(dropped))
            final_body, messages, count = build_candidate(kept, omitted)
        return final_body, messages, count

    def _alert_review_retry(self, context, feedback):
        """将已有输出校验错误反馈给复核模型，不改动原提案和证据包。"""
        retry = load_prompt("alert_review").partition("--- RETRY ---")[2].replace("{{error}}", feedback)
        messages = [*context["messages"], {"role": "user", "content": retry}]
        return {**context, "messages": messages, "serialized_token_count": self._count_messages(messages)}

    def _validate_alert_review_actions(self, review, proposals, contracts, observation, memory):
        """对告警复核产出的 next_action 做环境级预检（含实体类型校验），避免下发必然报错的动作。"""
        schema = model_schema([{"name": name, "parameters": copy.deepcopy(contract["parameters"])} for name, contract in contracts.items()])
        default_case = proposals[0]["case_id"] if proposals else None
        checks = [
            *((default_case, item.get("next_action")) for item in review.get("issues", [])),
            *((item.get("case_id", default_case), item.get("next_action")) for item in review.get("investigation_followups", [])),
        ]
        for case_id, action in checks:
            if action is None:
                continue
            try:
                resolved = self.validator.resolve(
                    {"action": action},
                    {"decision_schema": schema, "available_tool_names": list(contracts), "focus_case_id": case_id, "window": observation["window"]},
                    self.env, memory,
                )
                self.env.validate(resolved.action, action)
            except Exception as exc:
                return str(public_validation_error(exc)) if is_contract_error(exc) else f"{type(exc).__name__}: {exc}"
        return None

    def _build_case_disposition(self, memory, case_ids, data_scope, query_contracts):
        """为结案及切窗构造增量证据视图，旧证据以定位符引用，超出预算时按最新优先装入。"""
        proposals, coverage, incremental_refs, cited_refs, source_queries = [], {}, set(), set(), set()
        for cid in case_ids:
            case = memory.cases[cid]
            notes = [copy.deepcopy(row) for row in memory.notes.values() if row["case_id"] == cid]
            tasks = [copy.deepcopy(row) for row in memory.tasks.values() if row["case_id"] == cid]
            obligations = [row for row in memory.ledger.visible_obligations() if row["case_id"] == cid]
            rows = memory.ledger.coverage(cid, unreviewed=True)
            reviewed_alerts = memory.ledger.approved_alerts(memory, cid)
            incremental_refs.update(key for row in rows for key in row["record_ids"])
            incremental_refs.update(source["record_id"] for source in case.get("conclusion_sources", []) if "record_id" in source)
            incremental_refs.update(key for alert in reviewed_alerts for key in alert["evidence_refs"])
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
                "case": copy.deepcopy(case), "notes": notes, "tasks": tasks, "reviewed_alerts": reviewed_alerts,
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
                "completion_kind": {"enum": ["action", "judgment"]},
                "next_action": {"anyOf": [{"$ref": "#/$defs/investigation_action"}, {"type": "null"}]},
            },
            "required": ["question", "decision_relevance", "basis_sources", "completion_kind", "next_action"], "additionalProperties": False,
        }
        result = {
            "type": "object",
            "properties": {"case_id": {"enum": case_ids}, "verdict": {"enum": ["allow", "needs_evidence"]}, "reason": {"type": "string", "minLength": 1}, "obligations": {"type": "array", "items": obligation}},
            "required": ["case_id", "verdict", "reason", "obligations"], "additionalProperties": False,
        }
        obligation_ids = [row["obligation_id"] for row in memory.ledger.visible_obligations() if row["case_id"] in case_ids and row["status"] == "open"]
        releases = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"obligation_id": {"enum": obligation_ids}, "reason": {"type": "string", "minLength": 1}, "basis_sources": {"type": "array", "items": {"anyOf": sources}, "minItems": 1}},
                "required": ["obligation_id", "reason", "basis_sources"], "additionalProperties": False,
            },
        } if obligation_ids else {"type": "array", "maxItems": 0}
        result["properties"]["release_obligations"] = releases
        result["required"].append("release_obligations")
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

    def _case_disposition_retry(self, context, feedback):
        """只修正独立处置响应合同，不把失败生成当作证据裁决。"""
        retry = load_prompt("case_disposition").partition("--- RETRY ---")[2].replace("{{error}}", feedback)
        messages = [*context["messages"], {"role": "user", "content": retry}]
        return {**context, "messages": messages, "serialized_token_count": self._count_messages(messages)}

    def _disposition_actions(self, review, case_ids, memory, contracts, observation):
        """复用主调查合同解析复核动作，拒绝当前数据与工具无法执行的建议。"""
        rows = review["cases"]
        if sorted(row["case_id"] for row in rows) != case_ids:
            raise PublicValidationError('INVALID_REVIEW: cases are missing or repeated; Return every supplied "case_id" exactly once.')
        expected = {}
        schema = model_schema([{"name": name, "parameters": contract["parameters"]} for name, contract in contracts.items()])
        for row in rows:
            if (row["verdict"] == "allow") != (not row["obligations"]):
                raise PublicValidationError('INVALID_REVIEW: verdict conflicts with obligations; Use "allow" with no obligations or "needs_evidence" with specific supported obligations.')
            released = [item["obligation_id"] for item in row["release_obligations"]]
            owned = {oid for oid, item in memory.ledger["obligations"].items() if item["case_id"] == row["case_id"] and item["status"] == "open"}
            if len(released) != len(set(released)) or not set(released) <= owned or (released and row["case_id"] not in memory.ledger.reconsider_cases(memory)):
                raise PublicValidationError('INVALID_ARGUMENT: obligation release lacks a changed reviewed alert or names another case; Release only current-case open obligations after examining the supplied reviewed alert.')
            remaining = [item for oid, item in memory.ledger["obligations"].items() if oid in owned - set(released) and item["completion_kind"] == "action"]
            if row["verdict"] == "allow" and remaining:
                raise PublicValidationError('INVALID_ARGUMENT: open action obligations remain; Explicitly justify their release, or return "needs_evidence" with the still-required bounded action.')
            actions = []
            for item in row["obligations"]:
                action = item["next_action"]
                if (item["completion_kind"] == "action") != (action is not None):
                    raise PublicValidationError('INVALID_REVIEW: obligation kind conflicts with next_action; Supply an executable "next_action" for action obligations and null for judgment obligations.')
                if action is None:
                    actions.append(None)
                    continue
                resolved = self.validator.resolve(
                    {"action": action},
                    {"decision_schema": schema, "available_tool_names": list(contracts), "focus_case_id": row["case_id"], "window": observation["window"]},
                    self.env, memory,
                )
                prepared = self.env.validate(resolved.action, action)
                act_args = prepared.action.arguments
                if (
                    prepared.action.tool_name == "query_entity_events"
                    and act_args.get("operation") == "timeline"
                    and action.get("arguments", {}).get("page_token")
                    and not act_args.get("relation_types")
                    and not act_args.get("peer_node_uuids")
                ):
                    raise PublicValidationError('INVALID_REVIEW: action obligation cannot require paging an unfiltered timeline; Use a bounded inventory ("process_overview", "file_lineage", "flow_peers") or a filtered timeline with "relation_types" or "peer_node_uuids".')
                actions.append(prepared.action.model_dump())
            expected[row["case_id"]] = actions
        return expected