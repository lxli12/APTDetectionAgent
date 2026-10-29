"""One model-facing tool space; translate calls without inventing domain decisions.

The domain transaction envelope is private to the coordinator. All calls in one
response use the same presented evidence; at most one observation-producing call
is allowed, last, so its new evidence cannot support preceding memory writes.
"""

import copy
import json
import re

from env.schemas import DecisionEnvelope, OP_ARGS
from env.tools.feedback import PublicValidationError, public_validation_error

MEMORY_COMMIT = "memory_commit"
REF_FIELDS = ("evidence_refs", "anomaly_refs", "knowledge_refs")
MEMORY_HELP = {
    "open_case": "Open a case from observed seed_entities and presented evidence_refs/anomaly_refs or an available candidate_id.",
    "update_case": "Update a case with typed changes: hypothesis, evidence_assessment, anomaly_assessment, provisional, knowledge. References belong in each change.",
    "add_or_resolve_gap": "Add an observable investigation question or resolve it using presented evidence_refs.",
    "defer_or_resume_case": "Defer with concrete review conditions, resume, or reopen an existing case; give the reason.",
    "close_case": "Close as benign with supporting evidence, or inconclusive with an explicit evidence boundary.",
    "emit_alert": "Submit a supported alert with nonempty evidence_refs and predicted_malicious_nodes.",
    "update_alert": "Revise a supported alert with nonempty evidence_refs and predicted_malicious_nodes.",
    "retract_alert": "Retract an alert with presented evidence_refs and a reason in summary.",
}


def validation_feedback(error, response):
    """Report field paths in the submitted wire format, not private envelopes."""
    message = public_validation_error(error)
    if not isinstance(response, dict) or not response.get("tool_calls"):
        return message
    message = re.sub(
        r"memory_ops\.(\d+)\.arguments", r"tool_calls.\1.arguments", message
    )
    message = re.sub(
        r"memory_ops\.(\d+)\.(evidence_refs|anomaly_refs|knowledge_refs)",
        r"tool_calls.\1.arguments.\2",
        message,
    )
    message = re.sub(r"memory_ops\.(\d+)(?![\d.])", r"tool_calls.\1.arguments", message)
    return message.replace(
        "next_action", f"tool_calls.{len(response['tool_calls']) - 1}"
    )


def _flatten_arguments(schema):
    """Lift public memory arguments and references into a function's parameters."""
    if isinstance(schema, list):
        return [_flatten_arguments(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    result = {k: _flatten_arguments(v) for k, v in schema.items() if k != "title"}
    props = result.get("properties", {})
    if "arguments" in props:
        args = props.pop("arguments")
        props.pop("op", None)
        result["required"] = [
            x for x in result.get("required", []) if x not in {"op", "arguments"}
        ]
        # Argument unions are lifted below, before this transformation.
        for key, value in args.items():
            if key == "properties":
                props.update(value)
            elif key == "required":
                result["required"] += value
            elif key in {"oneOf", "anyOf", "allOf"}:
                result.setdefault(key, []).extend(value)
            else:
                result[key] = value
    return result


def _resolve_local_refs(value, definitions, stack=()):
    if isinstance(value, list):
        return [_resolve_local_refs(x, definitions, stack) for x in value]
    if not isinstance(value, dict):
        return value
    if "$ref" in value:
        name = value["$ref"].split("/")[-1]
        if name in stack:
            raise ValueError("recursive memory tool schema")
        return _resolve_local_refs(
            {**definitions[name], **{k: v for k, v in value.items() if k != "$ref"}},
            definitions,
            (*stack, name),
        )
    return {
        k: _resolve_local_refs(v, definitions, stack)
        for k, v in value.items()
        if k not in {"title", "$defs", "default", "discriminator"}
    }


def memory_tools():
    schema = DecisionEnvelope.model_json_schema()
    definitions = schema["$defs"]
    variants = schema["properties"]["memory_ops"]["items"]["oneOf"]
    tools = []
    for variant in variants:
        op = _resolve_local_refs(variant, definitions)
        name = op["properties"]["op"]["const"]
        # A union's alternatives each close their object; lift the reference
        # parameters into each alternative rather than accepting extra fields.
        args = op["properties"]["arguments"]
        union = next((k for k in ("oneOf", "anyOf") if k in args), None)
        if union:
            alternatives = []
            for branch in args[union]:
                item = copy.deepcopy(op)
                item["properties"]["arguments"] = branch
                alternatives.append(_flatten_arguments(item))
            parameters = {union: alternatives}
        else:
            parameters = _flatten_arguments(op)
        tools.append(
            {"name": name, "description": MEMORY_HELP[name], "parameters": parameters}
        )
    return tools


def model_tools(registry):
    """Present input contracts once; result schemas and routing stay private."""
    tools = memory_tools()
    for spec in registry.specs.values():
        parameters = copy.deepcopy(spec.input_schema)
        # For these tools the selected ID already identifies the target. Keep
        # target_refs for detector/search selection, where it adds information.
        if set(parameters["properties"]) & {
            "node_uuid",
            "seed_uuid",
            "case_id",
            "attack_id",
            "evidence_ids",
            "anomaly_ids",
            "knowledge_ids",
        }:
            parameters["properties"].pop("target_refs", None)
        if spec.category == "knowledge":
            # Desired abstraction is an investigation choice, not bookkeeping.
            parameters["properties"]["knowledge_level"] = {
                "type": "string",
                "enum": [
                    "tactic",
                    "technique",
                    "sub_technique",
                    "data_component",
                    "observable",
                ],
                "description": "Desired explanation level; choose from this enum.",
            }
            parameters["required"].append("knowledge_level")
        tools.append(
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": parameters,
            }
        )
    return tools


def response_schema(names=None):
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "decision_summary": {"type": "string"},
            "tool_calls": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {
                            "type": "string",
                            **({"enum": names} if names is not None else {}),
                        },
                        "arguments": {"type": "object"},
                        "basis_refs": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["name", "arguments"],
                },
            },
        },
        "required": ["decision_summary", "tool_calls"],
    }


def parse_model_output(text):
    """Normalize plain JSON and Qwen/Hermes tool-call tags; retain raw output."""
    if "<tool_call>" in text:
        calls = []
        for part in text.split("<tool_call>")[1:]:
            if "</tool_call>" not in part:
                raise ValueError("incomplete tool_call tag")
            calls.append(json.loads(part.split("</tool_call>", 1)[0]))
        return {
            "decision_summary": text.split("<tool_call>", 1)[0].strip(),
            "tool_calls": calls,
        }
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("response must be an object")
    if "name" in value and "arguments" in value:
        return {"decision_summary": "", "tool_calls": [value]}
    return value


def normalize_calls(response, context, registry):
    """Map the unified wire protocol onto validated domain transactions."""
    if not isinstance(response, dict) or "tool_calls" not in response:
        return (
            response,
            False,
        )  # Internal fixtures/review transactions use the domain envelope.
    if set(response) - {"decision_summary", "tool_calls"}:
        raise PublicValidationError(
            "Use decision_summary and tool_calls only; memory tools use the same name/arguments call format."
        )
    calls = response["tool_calls"]
    if not isinstance(calls, list) or not calls:
        raise PublicValidationError("tool_calls must contain at least one named call")
    operations, action = [], None
    available = set(context.get("available_tool_names", registry.specs))
    for call in calls:
        if not isinstance(call, dict) or set(call) - {
            "name",
            "arguments",
            "basis_refs",
        }:
            raise PublicValidationError(
                "Each tool call uses name, arguments, and optional basis_refs"
            )
        name, args = call.get("name"), call.get("arguments")
        if (
            not isinstance(name, str)
            or name not in available
            or not isinstance(args, dict)
        ):
            raise PublicValidationError(
                "Choose a tool name from the current tools and supply an arguments object"
            )
        if action is not None:
            raise PublicValidationError(
                "An observation-producing call must be last; use its result in the next decision"
            )
        if name in OP_ARGS:
            args = copy.deepcopy(args)
            refs = (
                {}
                if name == "update_case"
                else {k: args.pop(k, []) for k in REF_FIELDS}
            )
            if call.get("basis_refs"):
                raise PublicValidationError(
                    "For memory tools, put evidence_refs/anomaly_refs/knowledge_refs in arguments; references support each proposed change"
                )
            operations.append({"op": name, "arguments": args, **refs})
        else:
            args = copy.deepcopy(args)
            level = (
                args.pop("knowledge_level", None)
                if registry.specs[name].category == "knowledge"
                else None
            )
            action = {
                "tool_name": name,
                "arguments": args,
                "basis_refs": call.get("basis_refs", []),
            }
            if level is not None:
                action["knowledge_level"] = level
    memory_only = action is None
    return {
        "schema_version": "4",
        "decision_summary": response.get("decision_summary", ""),
        "memory_ops": operations,
        "next_action": action or {"tool_name": MEMORY_COMMIT, "arguments": {}},
    }, memory_only
