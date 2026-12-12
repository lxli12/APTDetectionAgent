"""工具合同与模型目录共用同一名称；执行器仅在同名入口内分派子操作。"""

import json
from copy import deepcopy

from .detector import query_detector
from .graph import query_graph, search_observed_entities
from .read import read_detail, read_memory
import jsonschema

from apt_detection_agent.environment.tools.feedback import ContractError, PublicValidationError
from apt_detection_agent.environment.tools.interface import ToolSpec, parse_page_token, detail_arguments
from apt_detection_agent.environment.windows import default_tool_limits
from apt_detection_agent.preprocessing.events import source_relations
from apt_detection_agent.utils.storage import digest


def object_schema(properties, required=()):
    """建立拒绝额外字段的对象合同。"""
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


STRING = {"type": "string", "minLength": 1}
STRINGS = {"type": "array", "items": STRING, "minItems": 1, "uniqueItems": True}
TIME = {
    "description": "Use current, an observed record_id with actual event bounds, or UTC start/end strings in YYYY-MM-DDTHH:MM:SS[.fraction][Z] format. Ranges are [start,end); end is excluded and must be within released data.",
    "oneOf": [
        {"enum": ["current"]},
        object_schema({"start": STRING, "end": STRING}, ("start", "end")),
        object_schema({"record_id": STRING}, ("record_id",)),
    ],
}
SOURCE = object_schema(
    {
        "record_id": {
            **STRING,
            "description": "Copy an already supplied record ID; a node UUID, event ID, file path or unexpanded search hit is not an evidence record body.",
        }
    },
    ("record_id",),
)
SOURCES = {"type": "array", "items": SOURCE, "minItems": 1}
ATTACK_STAGES = {
    "Initial Compromise": "The evidenced action obtains initial unauthorized execution or access.",
    "Establish Foothold": "The evidenced action establishes an initial usable presence after compromise.",
    "Escalate Privileges": "The evidenced action obtains higher privileges or security authority.",
    "Internal Reconnaissance": "The evidenced action discovers internal systems, accounts, services or resources for the attack.",
    "Move Laterally": "The evidenced action accesses or executes on another internal system.",
    "Maintain Presence": "The evidenced action preserves or restores attacker access over time.",
    "Complete Mission": "The evidenced action achieves the attack objective, such as collection, exfiltration or disruption.",
}


def memory_schemas():
    """仅暴露实际由事务与恢复上下文消费的字段。"""
    members = {"type": "array", "minItems": 1, "uniqueItems": True, "items": {"oneOf": [
        object_schema({"record_id": STRING, field: STRING}, ("record_id", field))
        for field in ("event_id", "node_uuid", "neighbor_uuid")
    ]}}
    query_source = object_schema({"query_ref": {**STRING, "description": "Returned CALL ID of a displayed successful query. Cite only its observed scope and coverage."}}, ("query_ref",))
    observation_sources = {**SOURCES, "items": {"oneOf": [SOURCE, query_source]}}
    case = {"case_id": STRING}
    note = object_schema(
        {
            "kind": {"enum": ["hypothesis", "finding"], "description": "Use hypothesis for an unresolved interpretation. For a finding about detector output cite a displayed ANOM; for an observed behavior cite displayed EV members. A supported malicious judgment requires original EV evidence."},
            "text": {**STRING, "description": "State observed behavior and time scope, source-backed interpretation, counterevidence and unresolved distinction. Revise this note when the same finding changes; do not preserve stale conclusions as current facts."},
            "judgment": {"enum": ["unknown", "benign", "malicious"]},
            "status": {"enum": ["open", "supported", "refuted"]},
            "sources": observation_sources,
        },
        ("kind", "text", "sources"),
    )
    revised_note = object_schema({"note_id": {**STRING, "description": "Select an existing note ID and supply only changed fields; omitted fields are retained."}, **note["properties"]}, ("note_id",))
    revised_note["minProperties"] = 2
    task_fields = {
        "question": {**STRING, "description": "Name the entity or relationship and interval, the unresolved distinction, and the obtainable next observation that could resolve it. Do not ask only whether something is an APT."},
        "hypothesis_ids": STRINGS,
        "state": {"enum": ["ready", "waiting", "done", "cancelled"]},
        "wake": {"oneOf": [object_schema({"after": STRING}, ("after",)), object_schema({"node_uuid": STRING}, ("node_uuid",))]},
        "reason": STRING,
        "conclusion": STRING,
        "sources": observation_sources,
    }
    node = object_schema(
        {
            "node_uuid": STRING,
            "attack_stage": {"enum": [*ATTACK_STAGES, None], "description": "Optional evidence-supported role, not a required sequence. Omit when unknown; null clears an existing assignment. " + " ".join(f"{name}: {meaning}" for name, meaning in ATTACK_STAGES.items())},
            "reason": {**STRING, "description": "State this node's specific use on the attack's path and the record showing it; the node's own behavior may be ordinary and a role-level justification may be shared with other nodes of the same evidenced role. An entity the records do not connect to the attack's use is insufficient."},
            "sources": SOURCES,
        },
        ("node_uuid", "reason", "sources"),
    )
    node_patch = object_schema(node["properties"], ("node_uuid",))
    node_patch["description"] = "For a new node supply reason and sources. For an existing node supply only changed fields; supplied sources replace its source list. Omitted fields and other nodes remain unchanged."
    node_patch["minProperties"] = 2

    def branch(operation, fields, required=()):
        """为指定记忆操作构建判别分支及必填字段。"""
        schema = object_schema({**({} if operation == "open" else case), "operation": {"const": operation}, **fields}, ("operation", *required))
        if operation in {"task", "revise_task"}:
            schema["allOf"] = [{"if": {"properties": {"state": {"const": "done"}}, "required": ["state"]}, "then": {"required": ["conclusion", "sources"]}}]
        if operation == "update" and "alert_id" in fields:
            schema["anyOf"] = [{"required": [field]} for field in ("summary", "upsert_nodes", "remove_nodes")]
        return schema

    return {
        "manage_case": {
            "oneOf": [
                branch("open", {"question": {**STRING, "description": "Specify observed entities, interval, competing interpretation and evidence needed to distinguish it; cite the observations motivating this case."}, "sources": SOURCES}, ("question", "sources")),
                branch("update", {"question": {**STRING, "description": "Revise this case question to reflect changed evidence, scope and the remaining observable distinction."}}),
                branch("reopen", {}),
                branch(
                    "close",
                    {"outcome": {"enum": ["benign", "malicious", "inconclusive"]}, "conclusion": STRING, "sources": SOURCES},
                    ("outcome", "conclusion", "sources"),
                ),
            ]
        },
        "update_investigation": {
            "oneOf": [
                branch("note", {"notes": {"type": "array", "items": note, "minItems": 1}}, ("notes",)),
                branch("revise_note", {"notes": {"type": "array", "items": revised_note, "minItems": 1}}, ("notes",)),
                branch("task", {**task_fields, "state": {"enum": ["ready", "waiting"]}}, ("question",)),
                branch(
                    "revise_task",
                    {"task_id": {**STRING, "description": "Omit to revise the current task; select a returned existing task ID only for another task."}, **task_fields},
                ),
                branch("link", {"related_case_id": STRING, "reason": STRING, "sources": SOURCES}, ("related_case_id", "reason", "sources")),
                branch("retain_material", {"members": members, "reason": STRING}, ("members", "reason")),
                branch("release_material", {"members": members}, ("members",)),
            ]
        },
        "manage_alert": {
            "oneOf": [
                branch("publish", {"summary": STRING, "nodes": {"type": "array", "items": node, "minItems": 1}}, ("summary", "nodes")),
                branch(
                    "update",
                    {
                        "alert_id": STRING,
                        "summary": STRING,
                        "upsert_nodes": {"type": "array", "items": node_patch, "minItems": 1},
                        "remove_nodes": {"type": "array", "items": object_schema({"node_uuid": STRING, "reason": STRING}, ("node_uuid", "reason")), "minItems": 1},
                    },
                    ("alert_id",),
                ),
            ]
        },
    }


MEMORY_TOOLS = frozenset(memory_schemas())


def window_update_schema(schemas):
    """从当前记忆工具派生切窗更新，仅开放已有案件的结案分支。"""
    branches = []
    for name in ("update_investigation", "manage_alert", "manage_case"):
        if name not in schemas:
            continue
        arguments = schemas[name]
        if name == "manage_case":
            arguments = next(branch for branch in arguments["oneOf"] if branch["properties"]["operation"]["const"] == "close")
        branches.append(object_schema({"tool_name": {"const": name}, "arguments": arguments}, ("tool_name", "arguments")))
    return {"oneOf": branches}


class ToolRegistry:
    """统一持有公开工具合同、复用校验器及执行器。"""

    def __init__(self, specs, executors=None):
        """检查唯一工具名和合同结构，编译各工具校验器并固定注册表身份。"""
        self.specs = {s.name: s for s in specs}
        self.executors = dict(executors or {})
        if len(self.specs) != len(specs) or self.executors.keys() - self.specs.keys():
            raise ValueError("invalid tool registry")
        for spec in specs:
            jsonschema.Draft202012Validator.check_schema(spec.input_schema)
            jsonschema.Draft202012Validator.check_schema(spec.output_schema)
        self.validators = {s.name: jsonschema.Draft202012Validator(s.input_schema) for s in specs}
        self.result_validators = {s.name: jsonschema.Draft202012Validator(s.output_schema) for s in specs}
        self.hash = digest([s.model_dump() for s in sorted(specs, key=lambda s: s.name)])

    def validate(self, call):
        """剔除环境解析的时间与预算字段，再校验模型提交参数。"""
        if call.tool_name not in self.specs:
            raise ContractError("unknown_tool")

        args = {k: v for k, v in call.arguments.items() if k not in {"time_range", *default_tool_limits().get(call.tool_name, {})}}
        if call.tool_name == "manage_case" and args.get("operation") == "open":
            args.pop("case_id", None)
        if "page_token" in args and len(args) > 1:
            args.pop("page_token")
        if call.tool_name == "read_detail":
            args = detail_arguments(args)
        self.validators[call.tool_name].validate(args)

    def validate_result(self, name, payload):
        """复用对应工具的输出校验器，检查执行反馈合同。"""
        self.result_validators[name].validate(payload)

    def execute(self, env, call, call_id):
        """通过环境的统一查询入口执行已注册工具。"""
        route = getattr(env, "tool_route", None)
        if route is not None:
            return route.invoke(env, call, call_id, self.executors[call.tool_name])
        return env.execute_query(call, call_id, self.executors[call.tool_name])

    def filtered(self, names):
        """按指定名称创建工具及执行器一致的子集。"""
        names = set(names)
        return ToolRegistry([s for n, s in self.specs.items() if n in names], {n: f for n, f in self.executors.items() if n in names})

    def for_investigation(self, ablations):
        """根据消融配置确定当前调查可见的工具集合。"""
        specs = []
        for name, spec in self.specs.items():
            if (ablations.get("no_detector") and spec.category == "detector") or (ablations.get("no_memory_retrieval") and name == "read_memory"):
                continue
            schema = deepcopy(spec.input_schema)
            if name == "update_investigation":
                schema["oneOf"] = [branch for branch in schema["oneOf"] if not (
                    (ablations.get("no_note_memory") and branch["properties"]["operation"]["const"] in {"note", "revise_note"})
                    or (ablations.get("no_task_memory") and branch["properties"]["operation"]["const"] in {"task", "revise_task"})
                )]
                if ablations.get("no_note_memory"):
                    for branch in schema["oneOf"]:
                        branch["properties"].pop("hypothesis_ids", None)
            if name == "read_memory" and ablations.get("no_task_memory"):
                schema["oneOf"] = [branch for branch in schema["oneOf"] if branch.get("properties", {}).get("operation", {}).get("const") != "task"]
                for branch in schema["oneOf"]:
                    operation = branch.get("properties", {}).get("operation", {})
                    if "enum" in operation:
                        operation["enum"] = [value for value in operation["enum"] if value != "tasks"]
            description = spec.description
            if name == "update_investigation" and (ablations.get("no_note_memory") or ablations.get("no_task_memory")):
                operations = ", ".join(branch["properties"]["operation"]["const"] for branch in schema["oneOf"])
                description = "Purpose: update committed investigation state. Available operations: " + operations + ". Follow the selected operation schema; completing a task requires conclusion text and already read sources. Case links remain available."
            if name == "read_memory" and ablations.get("no_task_memory"):
                description = description.replace("{\"operation\": \"tasks\"} lists unfinished tasks; ", "").replace("{\"operation\": \"task\"} returns the current task by default or a specified task_id, with related notes and source locators; ", "")
            specs.append(spec.model_copy(update={"input_schema": schema, "description": description}))
        schemas = {spec.name: spec.input_schema for spec in specs}
        for spec in specs:
            if spec.name == "advance_time":
                spec.input_schema["properties"]["updates"]["items"] = window_update_schema(schemas)
        return ToolRegistry(specs, {name: executor for name, executor in self.executors.items() if name in schemas})


def default_registry(limits=None, partition=None):
    """组装固定公开工具合同，统一首次查询和令牌续页形式。"""
    limits = default_tool_limits() if limits is None else limits
    query = {"time": TIME, "page_token": STRING}
    relation_types = {**STRINGS, "items": {"enum": source_relations(partition)}} if partition else STRINGS
    definitions = {
        "query_detector": (
            "detector",
            object_schema(
                {
                    **query,
                    "detector_id": STRING,
                    "node_uuids": {**STRINGS, "description": "Observed node UUIDs for exact directed score lookup. Returns all requested score states without relevance selection; omit for anomaly discovery."},
                    "entity_types": {
                        "type": "array",
                        "items": {"enum": ["subject", "file", "netflow"]},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                },
                ("detector_id",),
            ),
            "Purpose: discover ranked leads from one detector, or retrieve published scores for known node_uuids. Input: detector_id from environment.detector_catalog; optional time defaults to current, and entity_types narrows the entities. Omit node_uuids for discovery; include observed UUIDs for directed lookup, including below-threshold scores. Result: discovery returns anomaly records; directed lookup returns scores and score_status, retaining node/edge/graph granularity. A graph score is not an independent score for each member. No new inference or cross-detector fusion. Follow up with raw evidence; a score alone is not maliciousness. Continue with page_token alone.",
        ),
        "read_audit_events": (
            "provenance",
            object_schema(
                {
                    **query,
                    "relation_types": relation_types,
                    "dst_addr": STRING,
                    "exclude_dst_ports": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0, "maximum": 65535},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                    "node_types": {"type": "array", "items": {"enum": ["subject", "file", "netflow"]}, "minItems": 1, "uniqueItems": True},
                }
            ),
            "Hunt visible events by time and optional relation_types, node_types, dst_addr or exclude_dst_ports. Time defaults to current. Results preserve chronological order, original event IDs, endpoint attributes and coverage. Use read_detail with an event reference for exact event recovery. An empty result applies only to this query scope. Continue the frozen hunt with page_token alone.",
        ),
        "query_entity_events": (
            "provenance",
            {"oneOf": [
                object_schema({"operation": {"const": "timeline"}, "node_uuid": STRING, "time": TIME,
                               "peer_node_uuids": STRINGS, "direction": {"enum": ["outgoing", "incoming", "both"]},
                               "relation_types": relation_types}, ("operation", "node_uuid")),
                object_schema({"operation": {"enum": ["process_overview", "file_lineage"]},
                               "node_uuid": STRING, "time": TIME}, ("operation", "node_uuid")),
                object_schema({"operation": {"const": "flow_peers"}, "node_uuid": STRING, "time": TIME}, ("operation", "node_uuid")),
                object_schema({"operation": {"const": "flow_peers"}, "dst_addr": STRING,
                               "dst_port": {"type": "integer", "minimum": 0, "maximum": 65535}, "time": TIME},
                              ("operation", "dst_addr", "dst_port")),
            ]},
            "Investigate observed entities. process_overview inventories process children, files and communication, with historical execution-file writers under explicit writer_lookup_range. file_lineage inventories file writers, executors and each executor's communication after its first matching execute. flow_peers inventories communication processes for one flow UUID or exact destination address and port. Counts cover the complete query interval; frozen member groups supply read_detail actions. timeline reads chronological events with optional peer UUID, relation and direction hard filters. Representative events are examples, not complete timelines. No operation determines maliciousness. Time defaults to current.",
        ),
        "search_observed_entities": (
            "provenance",
            object_schema({**query, "attribute_name": {**STRING, "description": "Exact visible attribute name from environment.schema; not a semantic search expression."}, "attribute_value": {**STRING, "description": "Exact attribute value to match before any relevance selection; not a substring, pattern or natural-language query."}}, ("attribute_name", "attribute_value")),
            "Purpose: locate a visible entity when an exact property value is known but its UUID is not. Input: attribute_name from environment.schema, exact attribute_value, and optional time (current by default). This is not substring or semantic search. Result: matching entity evidence and page coverage, not a maliciousness judgment. Use a returned node_uuid for targeted event queries; continue with page_token alone.",
        ),
        "read_detail": (
            "memory_read",
            object_schema({"ref": {"type": "object", "oneOf": [
                object_schema({"kind": {"enum": ["record", "event", "group", "page"]}, "id": STRING}, ("kind", "id")),
                object_schema({"kind": {"const": "member"}, "id": STRING, "member": {"oneOf": [
                    object_schema({field: STRING}, (field,)) for field in ("event_id", "node_uuid", "neighbor_uuid")
                ]}}, ("kind", "id", "member")),
                object_schema({"kind": {"const": "fragment"}, "id": STRING,
                               "path": {"type": "array", "items": {"anyOf": [STRING, {"type": "integer", "minimum": 0}]}},
                               "offset": {"type": "integer", "minimum": 0}}, ("kind", "id")),
            ]}}, ("ref",)),
            "Read one frozen reference exactly. Copy a returned read action. record reads EV/ANOM members, member reads one exact member from the specified EV, event reads an observed event, group reads a frozen member directory or raw result, page continues its original frozen query, and fragment reads serialized JSON with optional path and character offset. same_content_as marks an identical earlier delivery and preserves its read locator, not proof of further investigation. No relevance selection or new entity search occurs. Use read_memory operation=evidence to search saved evidence by node_uuid.",
        ),
        "read_memory": (
            "memory_read",
            {
                "oneOf": [
                    object_schema({"operation": {"const": "evidence"}, "node_uuid": STRING, "time": TIME, "relation_types": relation_types}, ("operation", "node_uuid")),
                    object_schema({"operation": {"const": "query_receipt"}, "query_ref": STRING}, ("operation", "query_ref")),
                    object_schema({"operation": {"enum": ["tasks", "cases", "detector_queries"]}}, ("operation",)),
                    object_schema({"operation": {"const": "task"}, "task_id": {**STRING, "description": "Omit to read the focused ready task."}}, ("operation",)),
                    object_schema({"operation": {"const": "materials"}, "case_id": STRING, "record_ids": {**STRINGS, "description": "Optional retained record IDs; reads their retained pages, not unexpanded original members."}}, ("operation",)),
                    object_schema({"operation": {"const": "case"}, "case_id": STRING, "page_token": STRING}, ("operation",)),
                    object_schema(
                        {"operation": {"const": "search"}, "query": STRING, "case_id": STRING, "time": TIME, "page_token": STRING},
                        ("operation", "query"),
                    ),
                ]
            },
            "Purpose: recover committed investigation state or locate prior work. Use operation=evidence with node_uuid to search saved EV members; optional time and relation_types filter event matches, and omitted filters include saved entity and neighbor views. citable_evidence links the requested node to members shown in this result, with the original EV ID and an exact read action. A citation link identifies provenance; assess the underlying member before making an alert claim. This search does not query new source data. Use query_receipt with query_ref to recover a cited query and its delivered result. Input: {\"operation\": \"cases\"} lists open case state and compact material locators without retained bodies; {\"operation\": \"materials\"} explicitly reads retained pages for case_id (or current focus), optionally restricted by record_ids; {\"operation\": \"detector_queries\"} pages historical detector query locators; {\"operation\": \"tasks\"} lists unfinished tasks; {\"operation\": \"case\"} reads case_id (or current focus); {\"operation\": \"task\"} returns the current task by default or a specified task_id, with related notes and source locators; {\"operation\": \"search\"} requires query and supports case_id/time restrictions. Result: investigation records or search locators, with available pagination. Search does not itself create evidence. Read evidence/anomaly bodies through read_detail and investigation records through a case read. Continue a paged query with page_token alone.",
        ),
        "advance_time": (
            "control",
            object_schema(
                {
                    "updates": {
                        "type": "array",
                        "items": window_update_schema(memory_schemas()),
                    }
                }
            ),
            "Purpose: when investigation of the current window is complete, commit it and request release of the next one. Input: optional updates containing ordered update_investigation, manage_alert or manage_case(close) calls on existing cases; call with {} when no open case needs updates (nested updates require an explicit case_id when no focus case is open). Nested updates may reference only pre-existing case/note/task/alert IDs, not IDs another nested update would create; no retrieval occurs inside submission. Result: advance_pending and current window information. The runtime saves window statistics before opening future data. Preserve unresolved work and incomplete coverage; never interpret submission as proof that all activity was benign.",
        ),
    }
    for name, schema in memory_schemas().items():
        definitions[name] = (
            "control",
            schema,
            {
                "manage_case": "Manage a scoped evidence-backed question. Open with question and sources; omit case_id because it is generated. Specify entities, interval, unresolved interpretation and discriminating evidence. Other operations use an existing case or current focus. Update changes the question; reopen reactivates a case. Close requires outcome, supported conclusion and read sources after finishing or cancelling tasks; malicious closure also needs an active alert. Inconclusive is legitimate. Closure does not change alerts or advance time. Follow returned review obligations; prior labels are not evidence.",
                "update_investigation": "Commit changed investigation state using a direct operation and its schema fields. Notes state observations, interval, interpretation, uncertainty and sources; revise_note updates an existing note_id as evidence changes. Avoid duplicate or stale conclusions. Use task to create an unresolved question about an entity, scope, competing interpretation and next observation. Reuse the existing task ID when its question is unchanged. Use revise_task to change or finish an existing task; omit task_id only to revise the current task. Ready means evidence is obtainable now; waiting needs reason and wake (future after time strictly beyond visible_until_exclusive, or an observed node_uuid). For completion set state=done and supply conclusion and sources. For cancellation set state=cancelled and give a reason. hypothesis_ids belongs only to task operations and selects existing notes. link relates existing cases without merging. retain_material/release_material use members containing record_id and exactly one event_id, node_uuid or neighbor_uuid; retain requires a reason and displayed member, release applies to the current task. Return values confirm committed changes; unchanged findings need no rewrite.",
                "manage_alert": "Submit or revise evidence-supported attack participants. Publish requires summary and nodes with observed node_uuid, specific role/reason and sources; at least one cited EV must contain each node among displayed members. Include both endpoints of a cited event when it supports an attack role for both. Expand each supported UUID in a group and reuse the reason and EV when they apply to multiple entries. A source page can contain incidental endpoints. attack_stage is optional. Update requires alert_id and changed summary, upsert_nodes or remove_nodes; new nodes need reason and sources, existing nodes accept changed fields, and supplied sources replace that node source list. Omitted nodes and fields remain unchanged. Removal needs node_uuid and reason; removing every node leaves an active alert without predictions. Give the intended case_id when multiple cases are open; otherwise the current focus is used. Report the displayed EV supporting each attack step, including group claims in the summary.",
            }[name],
        )
    outputs = {
        "query_entity_events": object_schema({"records": {"type": "array"}, "overview": {"type": "object"}, "distribution": {"type": "array"}, "lineage": {"type": "object"}, "peers": {"type": "object"}, "query_range": {"type": "object"}}, ("records",)),
        "query_detector": {
            "oneOf": [
                object_schema({"records": {"type": "array"}, "processing": {"type": "object"}}, ("records", "processing")),
                object_schema({"scores": {"type": "array"}, "entities": {"type": "array"}, "score_status": STRING}, ("scores", "score_status")),
            ]
        },
        "read_detail": object_schema({"records": {"type": "array"}, "fragment": {"type": "object"}, "distribution": {"type": "array"}}, ("records",)),
        "read_memory": object_schema(
            {"records": {"type": "array"}, "case_id": STRING, "question": STRING, "state": STRING, "conclusion": STRING, "conclusion_sources": SOURCES, "retained_materials": {"type": "object"}},
            ("records",),
        ),
        "advance_time": object_schema(
            {"advance_pending": {"type": "boolean"}, "window": {"type": ["object", "null"]}, "detector_processing": {"type": "object"},
             "alert_reports": {"type": "array", "items": {"type": "object"}}},
            ("advance_pending", "window", "detector_processing"),
        ),
    }
    for name in MEMORY_TOOLS:
        outputs[name] = object_schema({"operation": STRING, "case_id": STRING}, ("operation", "case_id"))
    outputs["manage_alert"]["properties"].update(
        alert_id=STRING,
        cited_endpoints_outside_nodes={"type": "object", "additionalProperties": STRINGS},
        report_scope=STRING,
    )

    def initial_schema(schema):
        """从首次查询合同移除续页字段，避免重复提供两套查询参数。"""
        schema = deepcopy(schema)
        if "oneOf" in schema:
            schema["oneOf"] = [initial_schema(branch) for branch in schema["oneOf"]]
        schema.get("properties", {}).pop("page_token", None)
        return schema

    for name in (
        "query_detector",
        "read_audit_events",
        "query_entity_events",
        "search_observed_entities",
        "read_memory",
    ):
        category, schema, description = definitions[name]
        definitions[name] = (
            category,
            {"oneOf": [initial_schema(schema), object_schema({"page_token": STRING}, ("page_token",))]},
            description.replace("continues the identical query", "alone continues the frozen query"),
        )
    entity_branches = definitions["query_entity_events"][1]["oneOf"]
    definitions["query_entity_events"][1]["oneOf"] = [*entity_branches[0]["oneOf"], entity_branches[1]]
    specs = [
        ToolSpec(
            name=name,
            category=category,
            description=description
            + (
                " Configured page limits: " + ", ".join(f"{key}={value}" for key, value in limits[name].items()) + "."
                if name in limits
                else ""
            ),
            input_schema=schema,
            output_schema=outputs.get(name, object_schema({"records": {"type": "array"}}, ("records",))),
        )
        for name, (category, schema, description) in definitions.items()
    ]
    return ToolRegistry(specs, {n: DEFAULT_EXECUTORS[n] for n in definitions})


def model_tools(registry):
    """从实际注册表导出当前可用工具的完整合同。"""
    return [
        {"name": s.name, "description": s.description, "parameters": deepcopy(s.input_schema)}
        for s in registry.specs.values()
    ]


def invalid_cursor(descriptor=None):
    """用最后一次实际展示的导航纠正无效游标，不建议猜测偏移。"""
    page = (descriptor or {}).get("last_displayed_page", {})
    bounds = f' (range {page["start"]}–{page["end"]} of {page["total"]})' if {"start", "end", "total"} <= page.keys() else ""
    if page.get("page_status") == "last_page":
        return PublicValidationError(f'INVALID_ARGUMENT: Final page reached{bounds}. There is no next page for this query. A cursor is only a navigation position. Never cite it as a record_id or query_ref. For evidence, use a displayed record or reopen the original evidence. Continue the investigation using another action.')
    if page.get("next_read"):
        return PublicValidationError(f"INVALID_ARGUMENT: Invalid page cursor{bounds}. To continue this query copy " + json.dumps(page["next_read"]) + ".")
    return PublicValidationError("invalid_page_token")


def restore_page_arguments(arguments, pages, tool_name):
    """从已保存分页状态恢复查询，避免在令牌中重复携带参数。"""
    if set(arguments) != {"page_token"}:
        return arguments
    try:
        identity, offset = parse_page_token(arguments["page_token"])
        page = pages[identity]
        query = page["arguments"]
        owner = page.get("tool_name", "read_memory" if "rows" in page else None)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise invalid_cursor() from None
    if owner != tool_name:
        if page.get("last_displayed_page") or offset not in page.get("issued_offsets", ()):
            raise invalid_cursor(page)
        raise PublicValidationError(
            f"INVALID_ARGUMENT: Cursor belongs to {json.dumps(owner)}; Continue with {json.dumps(owner)} using only {json.dumps(detail_arguments(arguments) if owner == 'read_detail' else arguments)}, or omit \"page_token\" to start a new query.",
            field="action.tool_name",
        )
    return {**query, "page_token": arguments["page_token"]}


def advance_time(env, call, call_id):
    """记录推进请求，当前决策提交后再发布下一完整窗口。"""
    page = {"next_page_token": None, "truncated": False}
    env.pending_advance = True
    return (
        {
            "window": env.manifest,
            "advance_pending": True,
            "detector_processing": (env.detector_window_timings[-1].get("processing", {}) if env.manifest else {}),
        },
        page,
        [],
        [],
    )


def memory_receipt(env, call, call_id):
    # Agent负责事务；工具进程只记录同名操作的预算和回执。
    """返回已经由记忆事务提交的操作回执。"""
    return (
        {"operation": call.arguments["operation"], "case_id": call.arguments.get("case_id")},
        {"next_page_token": None, "truncated": False},
        [],
        [],
    )


DEFAULT_EXECUTORS = {
    "advance_time": advance_time,
    "query_detector": query_detector,
    "read_detail": read_detail,
    "read_memory": read_memory,
    "search_observed_entities": search_observed_entities,
    "read_audit_events": query_graph,
    "query_entity_events": query_graph,
    "manage_case": memory_receipt,
    "update_investigation": memory_receipt,
    "manage_alert": memory_receipt,
}
