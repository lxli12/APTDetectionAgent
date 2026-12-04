"""工具合同与模型目录共用同一名称；执行器仅在同名入口内分派子操作。"""

from copy import deepcopy

from .detector import anomaly_view, query_detector
from .graph import query_graph, search_observed_entities
from .reference import compare_normal_profile
import jsonschema

from apt_detection_agent.agent.memory.records import evidence_view, material_member
from apt_detection_agent.detectors.inference import BASELINE_FEATURES
from apt_detection_agent.environment.tools.feedback import ContractError, PublicValidationError
from apt_detection_agent.environment.tools.interface import ToolSpec, parse_page_token, result_page
from apt_detection_agent.environment.windows import default_tool_limits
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


def memory_schemas():
    """仅暴露实际由事务与恢复上下文消费的字段。"""
    members = {"type": "array", "minItems": 1, "uniqueItems": True, "items": {"oneOf": [
        object_schema({"record_id": STRING, field: STRING}, ("record_id", field))
        for field in ("event_id", "node_uuid", "neighbor_uuid")
    ]}}
    case = {"case_id": STRING}
    note = object_schema(
        {
            "kind": {"enum": ["hypothesis", "finding"], "description": "Use hypothesis for an unresolved interpretation. For a finding about detector output cite a displayed ANOM; for an observed behavior cite displayed EV members. A supported malicious judgment requires original EV evidence."},
            "text": STRING,
            "judgment": {"enum": ["unknown", "benign", "malicious"]},
            "status": {"enum": ["open", "supported", "refuted"]},
            "sources": SOURCES,
        },
        ("kind", "text", "sources"),
    )
    revised_note = object_schema({"note_id": {**STRING, "description": "Select an existing note ID returned by memory."}, **note["properties"]}, ("note_id", "text"))
    task_fields = {
        "question": STRING,
        "hypothesis_ids": STRINGS,
        "state": {"enum": ["ready", "waiting", "done", "cancelled"]},
        "wake": {"oneOf": [object_schema({"after": STRING}, ("after",)), object_schema({"node_uuid": STRING}, ("node_uuid",))]},
        "reason": STRING,
        "conclusion": STRING,
        "sources": SOURCES,
    }
    node = object_schema(
        {
            "node_uuid": STRING,
            "attack_stage": {"enum": ["delivery", "execution", "control", "scanning", "persistence", "exfiltration", "other"]},
            "reason": {**STRING, "description": "Explain this node's specific malicious behavior using the supplied evidence and distinguish a plausible benign interpretation. Being an interaction endpoint, a victim, or an ordinary file used by another process is insufficient."},
            "sources": SOURCES,
        },
        ("node_uuid", "reason", "sources"),
    )

    def branch(operation, fields, required=()):
        """为指定记忆操作构建判别分支及必填字段。"""
        schema = object_schema({**({} if operation == "open" else case), "operation": {"const": operation}, **fields}, ("operation", *required))
        if operation in {"task", "revise_task"}:
            schema["allOf"] = [{"if": {"properties": {"state": {"const": "done"}}, "required": ["state"]}, "then": {"required": ["conclusion", "sources"]}}]
        return schema

    return {
        "manage_case": {
            "oneOf": [
                branch("open", {"question": STRING, "sources": SOURCES}, ("question", "sources")),
                branch("update", {"question": STRING}),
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
                    {"alert_id": STRING, "summary": STRING,
                     "add_nodes": {"type": "array", "items": node, "minItems": 1},
                     "edit_nodes": {"type": "array", "items": node, "minItems": 1},
                     "remove_nodes": {"type": "array", "minItems": 1, "items": object_schema({"node_uuid": STRING, "reason": STRING}, ("node_uuid", "reason"))}},
                ),
                branch("retract", {"alert_id": STRING, "reason": STRING}, ("reason",)),
            ]
        },
    }


MEMORY_TOOLS = frozenset(memory_schemas())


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
                spec.input_schema["properties"]["updates"]["items"]["oneOf"] = [
                    object_schema({"tool_name": {"const": name}, "arguments": schemas[name]}, ("tool_name", "arguments"))
                    for name in ("update_investigation", "manage_alert") if name in schemas
                ]
        return ToolRegistry(specs, {name: executor for name, executor in self.executors.items() if name in schemas})


def default_registry(limits=None):
    """组装固定公开工具合同，统一首次查询和令牌续页形式。"""
    limits = default_tool_limits() if limits is None else limits
    query = {"time": TIME, "page_token": STRING}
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
            "Purpose: discover ranked leads from one detector, or retrieve published scores for known node_uuids. Choose follow-up information using the investigation question, catalog capabilities and already queried methods/time ranges; combine method views or proceed to original events as the evidence requires. Input: detector_id from environment.detector_catalog; optional time defaults to current, and entity_types narrows the entities. Omit node_uuids for discovery; include observed UUIDs for directed lookup, including below-threshold scores. Result: discovery returns anomaly records; directed lookup returns scores and score_status, retaining node/edge/graph granularity. A graph score is not an independent score for each member. No new inference or cross-detector fusion. To inspect one process use 'query_entity_events' with operation events, its node_uuid and an information_need describing the behavior to verify. Continue with page_token alone.",
        ),
        "read_audit_events": (
            "provenance",
            object_schema(
                {
                    **query,
                    "event_ids": {**STRINGS, "description": "Already supplied event IDs for exact raw reads. Submit alone, without time, filters or information_need; results bypass mini-agent selection."},
                    "relation_types": STRINGS,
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
            "Purpose: inspect raw visible interactions when an event or a specific activity interval is known. Input: event_ids already observed, supplied alone; do not combine exact IDs with time or other filters. Exact lookup uses the released history. Otherwise query a time interval and optional relation_types, node_types, dst_addr or exclude_dst_ports. Omitted time means the current window. Result: chronological event evidence with endpoint properties and page coverage. An empty filtered page applies only to that query scope. Use relevant events to test a causal explanation; continue with page_token alone.",
        ),
        "query_entity_events": (
            "provenance",
            object_schema(
                {
                    **query,
                    "operation": {"enum": ["entities", "events", "neighbors"]},
                    "node_uuid": {**STRING, "description": "An observed node UUID. For entities, reads its exact attributes; for events/neighbors, bounds candidate activity only and information_need is required when mini-agent routing is enabled."},
                    "direction": {"enum": ["outgoing", "incoming", "both"]},
                    "relation_types": STRINGS,
                },
                ("operation", "node_uuid"),
            ),
            "Purpose: investigate one observed node_uuid. Input: {\"operation\": \"entities\"} reads its properties using only operation and node_uuid; {\"operation\": \"events\"} reads its chronological interactions; {\"operation\": \"neighbors\"} summarizes one-hop activity. For events/neighbors, optional direction is outgoing, incoming or both; time defaults to current and relation_types can narrow the query. Result: evidence records, entity properties and coverage. Follow relevant execution origins, descendants, file use and communication to investigate participants beyond the initial lead, including entities with ordinary or unavailable anomaly scores. Save unresolved relationships and their next available read in existing investigation tasks. Neighbor relation counts cover the requested visible range, but example event_ids are bounded and are not a complete timeline. Neighbor pages count entities; event pages count events. Reuse supplied properties; inspect selected events when exact order matters. Continue with page_token alone.",
        ),
        "compare_normal_profile": (
            "provenance",
            object_schema(
                {
                    "time": TIME,
                    "node_uuid": STRING,
                    "feature_set": {"type": "array", "items": {"enum": list(BASELINE_FEATURES)}, "minItems": 1, "uniqueItems": True},
                },
                ("node_uuid",),
            ),
            "Purpose: test whether one observed node differs from the available frozen normal-training reference. Input: node_uuid, optional time (current by default), and optional feature_set from the listed feature names. Result: measured features, comparison availability and coverage; outgoing activity is accumulated across pages. Partial or incomparable coverage does not support a complete percentile or a benign conclusion. Continue with page_token alone when more observations remain, or keep the comparison unresolved if a usable reference is absent.",
        ),
        "search_observed_entities": (
            "provenance",
            object_schema({**query, "attribute_name": {**STRING, "description": "Exact visible attribute name from environment.schema; not a semantic search expression."}, "attribute_value": {**STRING, "description": "Exact attribute value to match before any relevance selection; not a substring, pattern or natural-language query."}}, ("attribute_name", "attribute_value")),
            "Purpose: locate a visible entity when an exact property value is known but its UUID is not. Input: attribute_name from environment.schema, exact attribute_value, and optional time (current by default). This is not substring or semantic search. Result: matching entity evidence and page coverage, not a maliciousness judgment. Use a returned node_uuid for targeted event queries; continue with page_token alone.",
        ),
        "read_records": (
            "memory_read",
            {"oneOf": [
                object_schema({"record_ids": STRINGS}, ("record_ids",)),
                object_schema({"node_uuid": STRING, "time": TIME, "relation_types": STRINGS}, ("node_uuid",)),
                object_schema({"fragment_ref": STRING, "path": {"type": "array", "items": {"anyOf": [STRING, {"type": "integer", "minimum": 0}]}}, "offset": {"type": "integer", "minimum": 0}}, ("fragment_ref",)),
            ]},
            "Copy a returned fragment_ref to recover frozen public JSON. Only this branch accepts path and offset. Within path, strings select object keys and integers select zero-based array indices. The offset is a zero-based Unicode character position in the serialized selected value. Follow next_read until complete. Read registered evidence in this run. Supply record_ids for exact EV or ANOM member pages. Supply node_uuid to find saved EV members containing that entity, including unexpanded members. Optional time (event time) or relation_types restrict matches to events. Without either, include entity attributes, matching neighbor summaries and incident events across released history. Continue with page_token alone. For events outside saved evidence use 'query_entity_events'.",
        ),
        "read_memory": (
            "memory_read",
            {
                "oneOf": [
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
            "Purpose: recover committed investigation state or locate prior work. Input: {\"operation\": \"cases\"} lists open case state and compact material locators without retained bodies; {\"operation\": \"materials\"} explicitly reads retained pages for case_id (or current focus), optionally restricted by record_ids; {\"operation\": \"detector_queries\"} pages historical detector query locators; {\"operation\": \"tasks\"} lists unfinished tasks; {\"operation\": \"case\"} reads case_id (or current focus); {\"operation\": \"task\"} returns the current task by default or a specified task_id, with related notes and source locators; {\"operation\": \"search\"} requires query and supports case_id/time restrictions. Result: investigation records or search locators, with available pagination. Search does not itself create evidence. Read evidence/anomaly bodies through read_records and investigation records through a case read. Continue a paged query with page_token alone.",
        ),
        "advance_time": (
            "control",
            object_schema(
                {
                    "updates": {
                        "type": "array",
                        "items": {
                            "oneOf": [
                                object_schema(
                                    {"tool_name": {"const": name}, "arguments": memory_schemas()[name]}, ("tool_name", "arguments")
                                )
                                for name in ("update_investigation", "manage_alert")
                            ]
                        },
                    }
                }
            ),
            "Purpose: commit the current window and request release of the next one. Input: optional updates containing ordinary update_investigation or manage_alert arguments; {} is valid when no state changes are needed. Nested updates may reference only pre-existing case/note/task/alert IDs, not IDs another nested update would create; no retrieval occurs inside submission. Result: advance_pending and current window information. The runtime completes the current decision and saves window statistics before opening future data. Preserve unresolved work and incomplete coverage; never interpret submission as proof that all activity was benign.",
        ),
    }
    for name, schema in memory_schemas().items():
        definitions[name] = (
            "control",
            schema,
            {
                "manage_case": "Purpose: manage an evidence-backed investigation question. Input: {\"operation\": \"open\"} requires question and already supplied sources; {\"operation\": \"update\"} changes question; {\"operation\": \"reopen\"} explicitly reactivates an existing case; {\"operation\": \"close\"} requires outcome, conclusion text and already read evidence sources; first finish or explicitly cancel unfinished tasks. A benign/malicious conclusion must be supported, and malicious closure also needs an active alert. Omit case_id when opening, because the runtime generates it; other operations select an existing case or current focus. Result: confirmed operation and returned case_id. Use returned IDs in later actions, not invented IDs. Closing a case does not retract its alerts.",
                "update_investigation": "Purpose: preserve changed investigation knowledge. Input: {\"operation\": \"note\"} creates notes with kind, text and sources, optionally judgment and status; {\"operation\": \"task\"} creates a question with an optional initial ready/waiting state. Creation schemas omit note_id/task_id because the runtime generates them. {\"operation\": \"revise_note\"} selects existing note_ids to change their content; {\"operation\": \"revise_task\"} changes the current task without task_id, or selects a returned task_id for another task. Waiting needs reason and wake (future after time or an observed node_uuid), done needs conclusion and sources, and cancelled needs reason. hypothesis_ids refer only to previously returned notes; do not invent IDs or refer to a note created in the same submission. {\"operation\": \"link\"} relates existing cases using reason and sources. For retain_material and release_material, supply members with record_id and exactly one event_id, node_uuid or neighbor_uuid per member. Retain requires a reason and a previously shown member; release applies to the current task. Select case_id or current focus. Result: committed changes and generated IDs in memory changes. For an unfinished branch, describe the candidate entity or relationship, missing evidence, time range and next read or continuation in the existing question/text fields. Use ready tasks for released-data work and waiting tasks with wake conditions for future observations. An explicit link records the supported relationship between existing cases.",
                "manage_alert": "Purpose: submit or revise only nodes with evidence-supported malicious behavior. Input: {\"operation\": \"publish\"} requires summary and nodes, each with an observed node_uuid, reason and supplied sources; attack_stage is optional and must be evidence-supported. {\"operation\": \"update\"} accepts changed summary, add_nodes, edit_nodes, or remove_nodes (node_uuid and reason). Submit only changes. Use alert_id when the case has multiple active alerts. {\"operation\": \"retract\"} requires reason; omit alert_id only for the unique active alert in this case. Select case_id or current focus. Result: committed alert changes and returned IDs. For each node, at least one cited EV must contain the node among previously displayed members; other citations may provide chain context. In summary state the attack hypothesis, confirmed chain, scope and unresolved parts. Each node reason concisely explains its role, observed behavior and participation evidence. Include supported entry/executing/descendant processes, payloads and other files with evidenced attack functions, and communication entities. Assess file and process identities separately and explain endpoint roles using actual attributes and events. Extend the corresponding Alert for the same attack hypothesis using its returned ID; publish an independently supported hypothesis with its basis and relationship to existing findings. Preserve unresolved participants and relationships in existing notes/tasks with the next investigation step. Active status retains the submitted conclusion.",
            }[name],
        )
    outputs = {
        "query_detector": {
            "oneOf": [
                object_schema({"records": {"type": "array"}, "processing": {"type": "object"}}, ("records", "processing")),
                object_schema({"scores": {"type": "array"}, "score_status": STRING}, ("scores", "score_status")),
            ]
        },
        "read_records": object_schema({"records": {"type": "array"}, "fragment": {"type": "object"}}, ("records",)),
        "read_memory": object_schema(
            {"records": {"type": "array"}, "case_id": STRING, "question": STRING, "state": STRING, "conclusion": STRING, "conclusion_sources": SOURCES, "retained_materials": {"type": "object"}},
            ("records",),
        ),
        "advance_time": object_schema(
            {"advance_pending": {"type": "boolean"}, "window": {"type": ["object", "null"]}, "detector_processing": {"type": "object"}},
            ("advance_pending", "window", "detector_processing"),
        ),
    }
    for name in MEMORY_TOOLS:
        outputs[name] = object_schema({"operation": STRING, "case_id": STRING}, ("operation", "case_id"))

    for name in ("manage_alert", "advance_time"):
        outputs[name]["properties"]["alert_changes"] = {"type": "array", "items": object_schema(
            {"alert_id": STRING, "case_id": STRING, "version": {"type": "integer"}}, ("alert_id", "case_id", "version"))}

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
        "compare_normal_profile",
        "search_observed_entities",
        "read_records",
        "read_memory",
    ):
        category, schema, description = definitions[name]
        definitions[name] = (
            category,
            {"oneOf": [initial_schema(schema), object_schema({"page_token": STRING}, ("page_token",))]},
            description.replace("continues the identical query", "alone continues the frozen query"),
        )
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


def restore_page_arguments(arguments, pages):
    """从已保存分页状态恢复查询，避免在令牌中重复携带参数。"""
    if set(arguments) != {"page_token"}:
        return arguments
    try:
        identity, _ = parse_page_token(arguments["page_token"])
        query = pages[identity]["arguments"]
        return {**query, "page_token": arguments["page_token"]}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise PublicValidationError("invalid_page_token: use next_page_token from the previous result") from None


def advance_time(env, call, call_id):
    """记录推进请求，当前决策提交后再发布下一完整窗口。"""
    page = {"next_page_token": None, "truncated": False}
    env.pending_advance = True
    return (
        {
            "window": env.manifest,
            "advance_pending": True,
            "detector_processing": env.detector_processing if env.manifest else {},
        },
        page,
        [],
        [],
    )


def read_records(env, call, call_id):
    """读取已取得证据或告警记录，按成员页返回原始内容。"""
    a = dict(call.arguments)
    if "fragment_ref" in a:
        payload = env.memory_reader(a)
        return payload, {"next_page_token": None, "truncated": False}, [], []
    offset = env._page_token(a)
    limit = env.task.tool_limits["read_records"]["record_members_per_page"]
    if "node_uuid" in a:
        identity = parse_page_token(env._page_token(a, offset))[0]
        snapshot = env.page_queries[identity]
        if "matches" not in snapshot:
            matches = []
            node, interval = a["node_uuid"], a.get("time_range")
            relations = set(a.get("relation_types", []))
            for key, card in env.evidence.items():
                if card.visible_until_exclusive > env.query_visible.event_ns or node not in card.node_uuids:
                    continue
                body = card.observation
                if not interval and not relations and any(n["node_uuid"] == node for n in body.get("entities", [])):
                    matches.append((key, {"node_uuid": node}))
                if not interval and not relations:
                    for neighbor in body.get("neighbors", []):
                        if neighbor["entity"]["node_uuid"] == node:
                            matches.append((key, {"neighbor_uuid": node}))
                for event in body.get("events", []):
                    if node not in (event["src_uuid"], event["dst_uuid"]):
                        continue
                    if interval and not interval["start"] <= event["event_ns"] < interval["end"]:
                        continue
                    if not relations or event["relation"] in relations:
                        matches.append((key, {"event_id": event["event_id"]}))
            snapshot["matches"] = matches
        matches = snapshot["matches"]
        rows = [material_member(env.evidence[key].model_dump(), selector) for key, selector in matches[offset:offset + limit]]
        return {"records": rows}, result_page(env, a, len(matches), offset, len(rows), "saved_evidence_members"), [], []
    cards = []
    more = False
    for key in a["record_ids"]:
        card = env.evidence.get(key) or env.anomalies.get(key)
        if card is None:
            raise PublicValidationError("INVALID_REFERENCE: expected 'ANOM' or 'EV' record IDs, read observed edge IDs using 'read_audit_events' with 'event_ids'.")
        raw = card.model_dump()
        if raw["kind"] == "evidence" and offset:
            observation = raw["observation"]
            members = observation.get("neighbors", observation.get("events") or observation.get("entities", []))
            if offset >= len(members):
                continue
        view = anomaly_view(env, raw, offset, limit) if raw["kind"] == "anomaly" else evidence_view(raw, offset, limit)
        if offset and not view.get("node_uuids") and not view.get("edge_ids"):
            continue
        more |= view.get("page", {}).get("next_offset") is not None
        cards.append(view)
    return ({"records": cards}, {"next_page_token": env._page_token(a, offset + limit) if more else None, "truncated": more}, [], [])


def read_memory(env, call, call_id):
    """调用绑定的记忆读取接口，返回当前查询页。"""
    if env.memory_reader is None:
        raise PublicValidationError("memory_reader_unavailable: use existing record IDs and the returned page token")
    payload = env.memory_reader(call.arguments)
    token = payload.pop("next_page_token", None)
    page = payload.pop("page", {})
    return payload, {**page, "next_page_token": token, "truncated": bool(token)}, [], []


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
    "read_records": read_records,
    "read_memory": read_memory,
    "compare_normal_profile": compare_normal_profile,
    "search_observed_entities": search_observed_entities,
    "read_audit_events": query_graph,
    "query_entity_events": query_graph,
    "manage_case": memory_receipt,
    "update_investigation": memory_receipt,
    "manage_alert": memory_receipt,
}
