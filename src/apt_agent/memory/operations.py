"""将高层语义操作编译为确定性领域事务；不生成模型未提出的判断。"""

import jsonschema
from env.schemas import DecisionEnvelope, InternalDecisionEnvelope, decision_schema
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
