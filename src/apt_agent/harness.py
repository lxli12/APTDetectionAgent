"""模型接口：精简工具目录、确定性补全及公开提议到领域事务的转换。"""

from copy import deepcopy

import jsonschema

from env.schemas import decision_schema, INVESTIGATION_BASIS_TOOLS
from env.tools.feedback import PublicValidationError, public_validation_error

REFERENCES = ("evidence_refs", "anomaly_refs", "knowledge_refs")
TOOL_GROUPS = {
    "query_detector": ("query_detector",),
    "read_audit_events": ("sample_background",),
    "query_entity_events": (
        "inspect_entity",
        "get_entity_timeline",
        "trace_provenance",
    ),
    "compare_baseline": ("compare_baseline",),
    "search_observed_entities": ("search_observed_entities",),
    "read_records": ("fetch_evidence", "fetch_anomalies"),
    "query_attack_knowledge": (
        "search_attack_knowledge",
        "get_attack_object",
        "expand_attack_relations",
        "fetch_knowledge",
    ),
    "fetch_case_digest": ("fetch_case_digest",),
    "advance_time": ("advance_time",),
}
SELECTORS = {
    "query_entity_events": (
        "view",
        {
            "attributes": "inspect_entity",
            "timeline": "get_entity_timeline",
            "neighbors": "trace_provenance",
        },
    ),
    "read_records": (
        "record_type",
        {"evidence": "fetch_evidence", "anomaly": "fetch_anomalies"},
    ),
    "query_attack_knowledge": (
        "operation",
        {
            "search": "search_attack_knowledge",
            "get_object": "get_attack_object",
            "expand_relations": "expand_attack_relations",
            "read_saved": "fetch_knowledge",
        },
    ),
}
DESCRIPTIONS = {
    "read_audit_events": "Read a bounded chronological page of released audit events, optionally filtered by node type. Not random sampling or an anomaly ranking.",
    "query_entity_events": "Read an observed entity: attributes and adjacent events, an ordered timeline, or one-hop neighbors. Shared event IDs are the same facts, not independent evidence.",
    "read_records": "Read saved evidence or anomaly records by ID and declared record_type. An index is a retrieval target, not evidence already presented.",
    "query_attack_knowledge": "Search frozen ATT&CK knowledge, read an object, expand one-hop relations, or read saved knowledge cards. This does not retrieve incident events.",
}


def model_tools(registry, exposure, focus, has_basis, availability=None):
    """按配置阶段和真实前置条件选择入口，同时保留基础取证出口。"""
    stage = "focused" if focus else "monitor"
    allowed = set(exposure[stage])
    tools = []
    for name, backends in TOOL_GROUPS.items():
        if name not in allowed or (
            availability is not None and not availability.get(name, True)
        ):
            continue
        options = []
        selector = SELECTORS.get(name)
        for backend in backends:
            if backend not in registry.specs:
                continue
            spec = registry.specs[backend]
            if spec.category == "knowledge" and not (focus and has_basis):
                continue
            descriptor = spec.model_descriptor()
            parameters = deepcopy(descriptor["parameters"])
            parameters["properties"].pop("target_refs", None)
            for field in (
                "time_range",
                "top_k",
                "limit",
                "sample_size",
                "max_depth",
                "node_limit",
                "edge_limit",
                "depth",
            ):
                if field in parameters.get("required", []):
                    parameters["required"].remove(field)
            parameters["properties"]["basis_refs"] = {
                "type": "array",
                "items": {"type": "string"},
            }
            if backend in INVESTIGATION_BASIS_TOOLS:
                parameters["properties"]["basis_refs"]["minItems"] = 1
                parameters["required"].append("basis_refs")
            if spec.category == "knowledge":
                parameters["properties"]["knowledge_level"] = {
                    "enum": [
                        "tactic",
                        "technique",
                        "sub_technique",
                        "data_component",
                        "observable",
                    ]
                }
                parameters["required"].append("knowledge_level")
            if "time_range" in parameters["properties"]:
                parameters["properties"]["time_scope"] = {"enum": spec.temporal_scopes}
            if selector:
                field, choices = selector
                value = next(k for k, v in choices.items() if v == backend)
                parameters["properties"][field] = {"const": value}
                parameters["required"].append(field)
                if name == "read_records":
                    original = {
                        "evidence": "evidence_ids",
                        "anomaly": "anomaly_ids",
                        "knowledge": "knowledge_ids",
                    }[value]
                    parameters["properties"]["record_ids"] = parameters[
                        "properties"
                    ].pop(original)
                    parameters["required"] = [
                        "record_ids" if k == original else k
                        for k in parameters["required"]
                    ]
            options.append(parameters)
        if options:
            description = (
                DESCRIPTIONS[name]
                if name in DESCRIPTIONS
                else registry.specs[backends[0]].description
            )
            tools.append(
                {
                    "name": name,
                    "description": description,
                    "returns": {
                        backend: registry.specs[backend].output_schema
                        for backend in backends
                        if backend in registry.specs
                    },
                    "parameters": (
                        options[0] if len(options) == 1 else {"oneOf": options}
                    ),
                }
            )
    return tools


def model_schema(tools, *, prompt_view=False):
    """公开 schema 5；内部 schema 4/领域事务不作为模型输出格式。"""
    schema = deepcopy(decision_schema())
    definitions = schema["$defs"]
    for definition in definitions.values():
        if "hypothesis_id" in definition.get("required", []):
            definition["required"].remove("hypothesis_id")
            definition.setdefault("allOf", []).append(
                {
                    "if": {
                        "properties": {"action": {"const": "revise"}},
                        "required": ["action"],
                    },
                    "then": {"required": ["hypothesis_id"]},
                }
            )
    for name, definition in definitions.items():
        if not name.startswith("Public") or "op" not in definition.get(
            "properties", {}
        ):
            continue
        props = definition["properties"]
        operation = props.pop("op")
        refs = {key: props.pop(key) for key in REFERENCES if key in props}

        def arguments(value):
            value = deepcopy(value)
            if "$ref" in value:
                value = deepcopy(definitions[value["$ref"].split("/")[-1]])
            if "oneOf" in value:
                value["oneOf"] = [arguments(v) for v in value["oneOf"]]
            else:
                value.setdefault("properties", {}).update(refs)
                value["required"] = [
                    k
                    for k in value.get("required", [])
                    if k != "case_id"
                    and not (
                        k == "gap_id"
                        and value.get("properties", {}).get("action", {}).get("const")
                        == "add"
                    )
                    and not (k == "alert_id" and operation["const"] == "emit_alert")
                ]
            return value

        props["operation"] = operation
        props["arguments"] = arguments(props["arguments"])
        definition["required"] = ["operation", "arguments"]
        definition.pop("allOf", None)
        name_value = operation["const"]
        if name_value in {"emit_alert", "update_alert", "retract_alert"}:
            args = props["arguments"]
            args.setdefault("required", []).append("evidence_refs")
            args["properties"]["evidence_refs"]["minItems"] = 1
            if name_value != "retract_alert":
                args["required"].append("predicted_malicious_nodes")
                args["properties"]["predicted_malicious_nodes"]["minItems"] = 1
        if name_value == "add_or_resolve_gap":
            props["arguments"].setdefault("allOf", []).append(
                {
                    "if": {
                        "properties": {"action": {"const": "resolve"}},
                        "required": ["action"],
                    },
                    "then": {
                        "required": ["evidence_refs"],
                        "properties": {"evidence_refs": {"minItems": 1}},
                    },
                }
            )
        if name_value == "open_case":
            props["arguments"]["properties"]["seed_entities"]["minItems"] = 1
            props["arguments"].update(
                anyOf=[
                    {"required": [key], "properties": {key: {"minItems": 1}}}
                    for key in ("evidence_refs", "anomaly_refs")
                ]
                + [
                    {
                        "required": ["candidate_id"],
                        "properties": {"candidate_id": {"type": "string"}},
                    }
                ]
            )
    schema["properties"]["memory_ops"]["items"]["discriminator"][
        "propertyName"
    ] = "operation"
    schema["properties"]["schema_version"]["const"] = "5"
    schema["properties"]["schema_version"]["default"] = "5"
    for name in ("decision_id", "focus_case_id"):
        schema["properties"].pop(name, None)
    schema["properties"]["next_action"] = {
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "tool_name": {"const": tool["name"]},
                    "arguments": tool["parameters"],
                },
                "required": ["tool_name", "arguments"],
                "additionalProperties": False,
            }
            for tool in tools
        ]
    }
    # 只保留根合同实际引用的定义，避免发送已隐藏的路由和旧工具结构。
    needed = set()

    def references(value):
        if isinstance(value, dict):
            if "$ref" in value:
                name = value["$ref"].split("/")[-1]
                if name not in needed:
                    needed.add(name)
                    references(definitions[name])
            for key, item in value.items():
                if key != "$defs":
                    references(item)
        elif isinstance(value, list):
            for item in value:
                references(item)

    references(schema)
    schema["$defs"] = {
        name: value for name, value in definitions.items() if name in needed
    }
    if prompt_view:
        for branch in schema["properties"]["next_action"]["oneOf"]:
            branch["properties"]["arguments"] = {
                "type": "object",
                "description": "Use the selected tool's parameters in the tools catalog.",
            }
    return schema


def resolve_proposal(response, context, env):
    """只补机械字段；明确给出的时间范围、引用和判断均保持原意。"""
    proposed = deepcopy(response)
    if proposed.get("schema_version") != "5":
        raise PublicValidationError(
            "decision_schema_version: new runs require model interface 5"
        )
    try:
        jsonschema.Draft202012Validator(context["decision_schema"]).validate(proposed)
    except jsonschema.ValidationError as exc:
        raise PublicValidationError(
            "invalid_model_field: " + public_validation_error(exc, prefix=())
        ) from exc
    action = proposed["next_action"]
    name, args = action["tool_name"], action["arguments"]
    selector = SELECTORS.get(name)
    if selector:
        field, choices = selector
        value = args.pop(field)
        backend = choices[value]
        if name == "read_records":
            args[
                {
                    "evidence": "evidence_ids",
                    "anomaly": "anomaly_ids",
                    "knowledge": "knowledge_ids",
                }[value]
            ] = args.pop("record_ids")
    else:
        backend = TOOL_GROUPS[name][0]
    action["tool_name"] = backend
    action["basis_refs"] = args.pop("basis_refs", [])
    if "knowledge_level" in args:
        action["knowledge_level"] = args.pop("knowledge_level")
    scope = args.pop("time_scope", None)
    if scope:
        action["temporal_scope"] = scope
    window = context["body"]["L1"]["observation"].get("window") or {}
    if (
        "time_range" not in args
        and "time_range" in env.registry.specs[backend].input_schema["properties"]
    ):
        if scope not in (None, "current_window"):
            raise PublicValidationError(
                "time_range_required: historical scope needs explicit start/end"
            )
        args["time_range"] = {
            "start": window["window_start"],
            "end": window["window_end"],
        }
    limits = env.task.tool_limits.get(backend, {})
    for field, value in limits.items():
        if field in env.registry.specs[backend].input_schema["properties"]:
            args.setdefault(field, value)
    operations = proposed.get("memory_ops", [])
    new_cases = []
    for index, item in enumerate(operations):
        operation, values = item.pop("operation"), item["arguments"]
        item["op"] = operation
        if operation == "open_case":
            values.setdefault("case_id", f"CASE-{env.decisions:06}-{index}")
            new_cases.append(values["case_id"])
        for field, prefix in (("gap_id", "GAP"), ("alert_id", "ALERT")):
            if (
                operation == "add_or_resolve_gap"
                and values.get("action") == "add"
                and field == "gap_id"
            ) or (operation == "emit_alert" and field == "alert_id"):
                values.setdefault(field, f"{prefix}-{env.decisions:06}-{index}")
        for key in REFERENCES:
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
                    "hypothesis_id", f"HYP-{env.decisions:06}-{index}-{change_index}"
                )
    proposed["schema_version"] = "4"
    return proposed
