"""将高层语义操作编译为确定性领域事务；不生成模型未提出的判断。"""

import jsonschema
from env.schemas import (
    DecisionEnvelope,
    InternalDecisionEnvelope,
    decision_schema,
    REFERENCE_FIELDS,
)
from env.tools.feedback import PublicValidationError, public_validation_error
from storage import digest


def compile_decision(response, registry=None):
    proposed = DecisionEnvelope.model_validate(response).model_dump()
    try:
        jsonschema.Draft202012Validator(decision_schema(registry)).validate(proposed)
    except jsonschema.ValidationError as exc:
        raise PublicValidationError(public_validation_error(exc, prefix=())) from exc
    operations = []
    for op in proposed["memory_ops"]:
        args = op["arguments"]
        for trigger in args.get("wake_triggers", []):
            value = trigger.pop("value", None)
            trigger["value_hash"] = (
                digest(value) if trigger["type"] == "attribute_match" else None
            )
        if op["op"] == "update_case":
            for item in args["changes"]:
                change = dict(item)
                kind = change.pop("kind")
                refs = {
                    k: change.pop(k, [])
                    for k in ("evidence_refs", "anomaly_refs", "knowledge_refs")
                }
                if kind == "hypothesis":
                    action = change.pop("action")
                    change["kind"] = change.pop("hypothesis_kind")
                    name = (
                        "create_hypothesis"
                        if action == "create"
                        else "revise_hypothesis"
                    )
                else:
                    name = {
                        "evidence_assessment": "record_evidence_assessment",
                        "anomaly_assessment": "record_anomaly_assessment",
                        "provisional": "update_case_assessment",
                        "knowledge": "attach_knowledge",
                    }[kind]
                operations.append(
                    {
                        "op": name,
                        "arguments": {"case_id": args["case_id"], **change},
                        **refs,
                    }
                )
        elif op["op"] in ("add_or_resolve_gap", "defer_or_resume_case"):
            args = dict(args)
            action = args.pop("action")
            name = {
                "add": "add_causal_gap",
                "resolve": "resolve_causal_gap",
                "defer": "defer_case",
                "resume": "resume_case",
                "reopen": "reopen_case",
            }[action]
            if action == "resolve":
                args["status"] = "resolved"
            operations.append({**op, "op": name, "arguments": args})
        else:
            operations.append(op)
    return InternalDecisionEnvelope.model_validate(
        {**proposed, "schema_version": "3", "memory_ops": operations}
    )


def resolve_memory_operations(operations, context, decision_number):
    """补全已提出的记忆操作身份和唯一案件归属，不添加调查判断。"""
    new_cases = []
    for index, item in enumerate(operations):
        operation, values = item.pop("operation"), item["arguments"]
        item["op"] = operation
        if operation == "open_case":
            values.setdefault("case_id", f"CASE-{decision_number:06}-{index}")
            new_cases.append(values["case_id"])
        for field, prefix in (("gap_id", "GAP"), ("alert_id", "ALERT")):
            if (
                operation == "add_or_resolve_gap"
                and values.get("action") == "add"
                and field == "gap_id"
            ) or (operation == "emit_alert" and field == "alert_id"):
                values.setdefault(field, f"{prefix}-{decision_number:06}-{index}")
        for key in REFERENCE_FIELDS:
            if key in values and operation != "update_case":
                item[key] = values.pop(key)
    targets = {
        item["arguments"]["case_id"]
        for item in operations
        if item["arguments"].get("case_id")
    }
    focus = next(iter(targets)) if len(targets) == 1 else context.get("focus_case_id")
    if len(new_cases) == 1 and not targets - set(new_cases):
        focus = new_cases[0]
    for index, item in enumerate(operations):
        values = item["arguments"]
        if "case_id" not in values and focus:
            values["case_id"] = focus
        for change_index, change in enumerate(values.get("changes", [])):
            if change.get("kind") == "hypothesis" and change.get("action") == "create":
                change.setdefault(
                    "hypothesis_id", f"HYP-{decision_number:06}-{index}-{change_index}"
                )
