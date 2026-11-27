"""工具合同与模型目录共用同一名称；执行器仅在同名入口内分派子操作。"""

# 模块关系：共用 schema 片段 → 记忆子操作 → 工具注册与执行映射 → 模型目录 → 续页参数恢复；页大小由配置注入，不由模型自由填写。

import base64
import json

from copy import deepcopy

import jsonschema

from detectors.inference import BASELINE_FEATURES
from env.schemas import ToolSpec, default_tool_limits
from env.tools.executors import DEFAULT_EXECUTORS
from env.tools.feedback import ContractError, PublicValidationError
from storage import digest


def configure_investigation(environment, ablations, memory_reader=None):
    """本地环境与远程代理复用同一工具可见性和调查状态绑定。"""
    environment.ablations = dict(ablations)
    environment.registry = environment.registry.for_investigation(ablations)
    environment.memory_reader = memory_reader


# 用途：构造禁止额外字段的 JSON 对象合同，统一工具及子操作的必填字段。
# 输入：properties：JSON schema 的字段到约束映射。
#       required：必须具备的字段或评分依赖集合；默认 ()。
# 返回：禁止额外字段的 JSON 对象 schema，required 明确指定必填项。
def object_schema(properties, required=()):
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


STRING = {"type": "string", "minLength": 1}
STRINGS = {"type": "array", "items": STRING, "minItems": 1, "uniqueItems": True}
TIME = {
    "oneOf": [
        {"enum": ["current"]},
        object_schema({"start": STRING, "end": STRING}, ("start", "end")),
        object_schema({"record_id": STRING}, ("record_id",)),
    ]
}
SOURCE = object_schema(
    {"record_id": STRING},
    ("record_id",),
)
SOURCES = {"type": "array", "items": SOURCE, "minItems": 1}


# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：字典（manage_case, update_investigation, manage_alert）。
def memory_schemas():
    """仅暴露实际由事务与恢复上下文消费的字段。"""
    case = {"case_id": STRING}
    note = object_schema(
        {
            "note_id": STRING,
            "kind": {"enum": ["hypothesis", "finding"]},
            "text": STRING,
            "judgment": {"enum": ["unknown", "benign", "malicious"]},
            "status": {"enum": ["open", "supported", "refuted"]},
            "sources": SOURCES,
        },
        ("text",),
    )
    node = object_schema(
        {
            "node_uuid": STRING,
            "attack_stage": {
                "enum": [
                    "delivery",
                    "execution",
                    "control",
                    "scanning",
                    "persistence",
                    "exfiltration",
                    "other",
                ]
            },
            "reason": STRING,
            "sources": SOURCES,
        },
        ("node_uuid", "reason", "sources"),
    )

    # 用途：为一个 operation 分支生成字段合同，复用案件标识和公共约束。
    # 输入：operation：当前接口选择的子操作。
    #       fields：要读写或选择的字段集合。
    #       required：必须具备的字段或评分依赖集合；默认 ()。
    # 返回：object_schema({**case, 'operation': {'const': operation}, **fields},
    # ('operation', *required))。
    def branch(operation, fields, required=()):
        return object_schema(
            {**case, "operation": {"const": operation}, **fields},
            ("operation", *required),
        )

    return {
        "manage_case": {
            "oneOf": [
                branch(
                    "open",
                    {
                        "question": STRING,
                        "sources": SOURCES,
                        "priority": {"type": "integer", "minimum": 0, "maximum": 10},
                    },
                    ("question", "sources"),
                ),
                branch(
                    "update",
                    {
                        "question": STRING,
                        "priority": {"type": "integer", "minimum": 0, "maximum": 10},
                    },
                ),
                branch(
                    "close",
                    {
                        "outcome": {"enum": ["benign", "malicious", "inconclusive"]},
                        "conclusion_note_id": STRING,
                    },
                    ("outcome", "conclusion_note_id"),
                ),
            ]
        },
        "update_investigation": {
            "oneOf": [
                branch(
                    "note",
                    {"notes": {"type": "array", "items": note, "minItems": 1}},
                    ("notes",),
                ),
                branch(
                    "task",
                    {
                        "task_id": STRING,
                        "question": STRING,
                        "hypothesis_ids": STRINGS,
                        "state": {"enum": ["ready", "waiting", "done", "cancelled"]},
                        "wake": {
                            "oneOf": [
                                object_schema({"after": STRING}, ("after",)),
                                object_schema({"node_uuid": STRING}, ("node_uuid",)),
                            ]
                        },
                        "reason": STRING,
                        "completion_note_id": STRING,
                    },
                ),
                branch(
                    "link",
                    {"related_case_id": STRING, "reason": STRING, "sources": SOURCES},
                    ("related_case_id", "reason", "sources"),
                ),
            ]
        },
        "manage_alert": {
            "oneOf": [
                branch(
                    "publish",
                    {
                        "summary": STRING,
                        "nodes": {"type": "array", "items": node, "minItems": 1},
                    },
                    ("summary", "nodes"),
                ),
                branch(
                    "update",
                    {
                        "alert_id": STRING,
                        "summary": STRING,
                        "nodes": {"type": "array", "items": node, "minItems": 1},
                    },
                    ("alert_id", "summary", "nodes"),
                ),
                branch(
                    "retract",
                    {"alert_id": STRING, "reason": STRING},
                    ("alert_id", "reason"),
                ),
            ]
        },
    }


MEMORY_TOOLS = frozenset(memory_schemas())


# 类型职责：将同名工具 schema 与执行器绑定，筛选时两者同步。
class ToolRegistry:
    # 用途：初始化 ToolRegistry 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：specs：已校验的组件能力／配置定义。
    #       executors：工具名到同名执行器的映射；默认 None。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, specs, executors=None):
        self.specs = {s.name: s for s in specs}
        self.executors = dict(executors or {})
        if len(self.specs) != len(specs) or self.executors.keys() - self.specs.keys():
            raise ValueError("invalid tool registry")
        for spec in specs:
            jsonschema.Draft202012Validator.check_schema(spec.input_schema)
            jsonschema.Draft202012Validator.check_schema(spec.output_schema)
        self.hash = digest(
            [s.model_dump() for s in sorted(specs, key=lambda s: s.name)]
        )

    # 用途：验证当前对象合同、参数与可用范围，成功才允许后续执行。
    # 输入：call：工具名与参数组成的调用对象。
    # 返回：None；未知工具或参数不满足注册 schema 时抛合同／schema 错误。
    def validate(self, call):
        if call.tool_name not in self.specs:
            raise ContractError("unknown_tool")
        # Public time is resolved once by the harness; backend limits are frozen config.
        args = {
            k: v
            for k, v in call.arguments.items()
            if k
            not in {
                "time_range",
                *default_tool_limits().get(call.tool_name, {}),
            }
        }
        if "page_token" in args and len(args) > 1:
            args.pop("page_token")
        jsonschema.validate(args, self.specs[call.tool_name].input_schema)

    # 用途：执行选定准备命令，或者返回任务状态／校验结果。
    # 输入：env：实现 Environment 合同的当前调查环境。
    #       call：工具名与参数组成的调用对象。
    #       call_id：本次工具调用的审计标识。
    # 返回：真实执行器的 payload、page、证据卡和异常卡四元组。
    def execute(self, env, call, call_id):
        return env.execute_query(call, call_id, self.executors[call.tool_name])

    # 用途：按实际允许名称裁出工具注册表，执行器和 schema 同步筛选。
    # 输入：names：允许选择的名称集合。
    # 返回：只包含允许名称的新 ToolRegistry，原注册表不变。
    def filtered(self, names):
        names = set(names)
        return ToolRegistry(
            [s for n, s in self.specs.items() if n in names],
            {n: f for n, f in self.executors.items() if n in names},
        )

    # 用途：按消融配置构造调查工具集合，避免只隐藏描述却保留执行入口。
    # 输入：ablations：控制记忆、历史、压缩和检测器的消融开关。
    # 返回：self.filtered((n for (n, s) in self.specs.items() if not
    # (ablations.get('disable_detector') and s.category == 'detector' or
    # (ablations.get('disable…。
    def for_investigation(self, ablations):
        return self.filtered(
            n
            for n, s in self.specs.items()
            if not (
                (ablations.get("disable_detector") and s.category == "detector")
                or (ablations.get("disable_memory") and n in {"read_memory"})
            )
        )


# 用途：从统一定义生成 11 个模型工具的 schema、说明和执行器映射；页大小取实际配置。
# 输入：limits：对应模块的执行／分页／触发限制配置；默认 None。
# 返回：ToolRegistry；模型目录与执行端复用同名合同。
def default_registry(limits=None):
    limits = default_tool_limits() if limits is None else limits
    query = {"time": TIME, "page_token": STRING}
    definitions = {
        "query_detector": (
            "detector",
            object_schema(
                {
                    **query,
                    "detector_id": STRING,
                    "entity_types": {
                        "type": "array",
                        "items": {"enum": ["subject", "file", "netflow"]},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                },
                ("detector_id",),
            ),
            "Read published anomaly scores with entity properties and event summaries. Page size is configured; page_token continues the identical query.",
        ),
        "read_audit_events": (
            "provenance",
            object_schema(
                {
                    **query,
                    "event_ids": STRINGS,
                    "relation_types": STRINGS,
                    "dst_addr": STRING,
                    "exclude_dst_ports": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0, "maximum": 65535},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                    "node_types": {
                        "type": "array",
                        "items": {"enum": ["subject", "file", "netflow"]},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                }
            ),
            "Read exact observed event IDs or a chronological time page, including endpoint properties. For a range, match netflow destination address or exclude known destination ports before paging. Exact event IDs take no filters.",
        ),
        "query_entity_events": (
            "provenance",
            object_schema(
                {
                    **query,
                    "operation": {"enum": ["entities", "events", "neighbors"]},
                    "node_uuid": STRING,
                    "direction": {"enum": ["outgoing", "incoming", "both"]},
                    "relation_types": STRINGS,
                },
                ("operation", "node_uuid"),
            ),
            "Read entity properties, chronological events, or one-hop neighbors. Neighbor relation counts cover the requested visible range; event_ids are bounded supporting examples per neighbor, not the full event history. Neighbor pages count entities; event pages count events. Returned entity properties need not be queried again.",
        ),
        "compare_normal_profile": (
            "provenance",
            object_schema(
                {
                    "time": TIME,
                    "node_uuid": STRING,
                    "feature_set": {
                        "type": "array",
                        "items": {"enum": list(BASELINE_FEATURES)},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                },
                ("node_uuid",),
            ),
            "Compare observed activity with frozen normal-training reference; reports coverage for each feature.",
        ),
        "search_observed_entities": (
            "provenance",
            object_schema(
                {**query, "attribute_name": STRING, "attribute_value": STRING},
                ("attribute_name", "attribute_value"),
            ),
            "Find already observed entities by exact property value and visible activity time.",
        ),
        "read_records": (
            "memory_read",
            object_schema(
                {"record_ids": STRINGS, "page_token": STRING}, ("record_ids",)
            ),
            "Read saved records by their IDs; type is inferred. Use the returned page_token to continue.",
        ),
        "read_memory": (
            "memory_read",
            {
                "oneOf": [
                    object_schema(
                        {"operation": {"enum": ["tasks", "cases"]}}, ("operation",)
                    ),
                    object_schema(
                        {"operation": {"const": "task"}, "task_id": STRING},
                        ("operation", "task_id"),
                    ),
                    object_schema(
                        {
                            "operation": {"const": "case"},
                            "case_id": STRING,
                            "page_token": STRING,
                        },
                        ("operation",),
                    ),
                    object_schema(
                        {
                            "operation": {"const": "search"},
                            "query": STRING,
                            "case_id": STRING,
                            "time": TIME,
                            "page_token": STRING,
                        },
                        ("operation", "query"),
                    ),
                ]
            },
            "Read a case, list unfinished tasks, select a task with its investigation basis, or search saved records by words, IDs or paths. Optional case_id/time narrow search. Search hits are locators, not new evidence; read_records retrieves evidence/anomaly bodies and case reads retrieve investigation records.",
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
                                    {
                                        "tool_name": {"const": name},
                                        "arguments": memory_schemas()[name],
                                    },
                                    ("tool_name", "arguments"),
                                )
                                for name in ("update_investigation", "manage_alert")
                            ]
                        },
                    }
                }
            ),
            "Finish this window, atomically save optional memory updates, then checkpoint before releasing the next window. Updates use ordinary memory tool arguments. Only pre-existing case/note/task/alert IDs may be referenced; new IDs are returned. Empty updates are allowed. No retrieval inside updates.",
        ),
    }
    for name, schema in memory_schemas().items():
        definitions[name] = (
            "control",
            schema,
            {
                "manage_case": "Open, update or close an investigation case.",
                "update_investigation": "Save changed findings/hypotheses, an unresolved question with readiness or wake conditions, or a case link. Unchanged state needs no rewrite.",
                "manage_alert": "Publish, replace or retract evidence-supported malicious nodes, including processes, files and flows.",
            }[name],
        )
    outputs = {
        "query_detector": object_schema(
            {"records": {"type": "array"}, "processing": {"type": "object"}},
            ("records", "processing"),
        ),
        "read_records": object_schema({"records": {"type": "array"}}, ("records",)),
        "read_memory": object_schema(
            {
                "records": {"type": "array"},
                "case_id": STRING,
                "question": STRING,
                "state": STRING,
            },
            ("records",),
        ),
        "advance_time": object_schema(
            {
                "advance_pending": {"type": "boolean"},
                "window": {"type": ["object", "null"]},
                "detector_processing": {"type": "object"},
            },
            ("advance_pending", "window", "detector_processing"),
        ),
    }
    for name in MEMORY_TOOLS:
        outputs[name] = object_schema(
            {"operation": STRING, "case_id": STRING}, ("operation", "case_id")
        )

    # 用途：去掉首请求分支内的续页字段，确保完整查询与仅令牌续页互斥。
    # 输入：schema：待校验或投影的 JSON schema。
    # 返回：schema。
    def initial_schema(schema):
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
            {
                "oneOf": [
                    initial_schema(schema),
                    object_schema({"page_token": STRING}, ("page_token",)),
                ]
            },
            description.replace(
                "continues the identical query", "alone continues the frozen query"
            ),
        )
    specs = [
        ToolSpec(
            name=name,
            category=category,
            description=description
            + (
                " Configured page limits: "
                + ", ".join(f"{key}={value}" for key, value in limits[name].items())
                + "."
                if name in limits
                else ""
            ),
            input_schema=schema,
            output_schema=outputs.get(
                name, object_schema({"records": {"type": "array"}}, ("records",))
            ),
        )
        for name, (category, schema, description) in definitions.items()
    ]
    return ToolRegistry(specs, {n: DEFAULT_EXECUTORS[n] for n in definitions})


# 用途：从同一注册表生成模型可见目录；结束提交时只暴露 advance_time。
# 输入：registry：当前工具或检测器注册表。
#       submission_required：是否只开放窗口结束提交动作；默认 False。
# 返回：name、description、parameters 组成的模型工具列表。
def model_tools(registry, submission_required=False):
    return [
        {
            "name": s.name,
            "description": s.description,
            "parameters": deepcopy(s.input_schema),
        }
        for s in registry.specs.values()
        if not submission_required or s.name == "advance_time"
    ]


# 输入：arguments：当前函数或工具操作的入参集合。
# 返回：首次请求原参数或令牌中冻结参数与 page_token；执行层还须再次校验令牌来源。
def restore_page_arguments(arguments):
    """续页从不透明令牌恢复查询，执行时再次核验运行/可见边界及偏移。"""
    if set(arguments) != {"page_token"}:
        return arguments
    try:
        token = json.loads(base64.urlsafe_b64decode(arguments["page_token"]))
        query = token["arguments"]
        if not isinstance(query, dict) or "page_token" in query:
            raise ValueError()
        return {**query, "page_token": arguments["page_token"]}
    except (ValueError, KeyError, TypeError):
        raise PublicValidationError(
            "invalid_page_token: use next_page_token from the previous result"
        ) from None
