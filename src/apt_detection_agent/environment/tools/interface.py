"""工具调用、反馈和模型可见工具合同。"""

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field
from typing_extensions import TypedDict

from apt_detection_agent.utils.configuration import Contract
from apt_detection_agent.utils.storage import digest


class ToolCall(Contract):
    """声明唯一工具名和参数对象。"""

    tool_name: str
    arguments: dict


@dataclass(frozen=True)
class PreparedToolCall:
    """将已校验执行参数与模型原始提交绑定，仅供本次内部执行消费。"""

    action: ToolCall
    requested_action: dict


class ToolSpec(Contract):
    """定义工具类别及统一的模型输入、执行输出合同。"""

    name: str
    description: str
    category: Literal["detector", "provenance", "memory_read", "control"]
    input_schema: dict
    output_schema: dict = Field(default_factory=lambda: {"type": "object"})


class ToolFeedback(TypedDict):
    """记录调用结果及工具执行、记忆提交的实际状态。"""

    code: str
    field: str | None
    message: str
    requested_action: Any
    visible_until_exclusive: int
    tool_executed: bool
    memory_committed: bool


class ToolResult(Contract):
    """承载动作反馈及用量，未执行的决策拒绝没有工具调用编号。"""

    feedback: ToolFeedback | None = None
    call_id: str | None
    tool_name: str | None
    status: Literal["ok", "invalid", "not_ready", "tool_error"]
    visible_until_exclusive: int
    state_version_before: int
    state_version_after: int
    payload: dict = Field(default_factory=dict)
    anomaly_card_ids: list[str] = Field(default_factory=list)
    evidence_card_ids: list[str] = Field(default_factory=list)
    page: dict = Field(default_factory=lambda: {"next_page_token": None, "truncated": False})
    usage: dict = Field(default_factory=dict)
    artifact_refs: list[str] = Field(default_factory=list)
    error: str | None = None


def model_schema(tools):
    """定义内部单动作校验合同，工具参数直接引用实际注册合同。"""
    return {
        "type": "object",
        "properties": {
            "action": {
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
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    }


def query_state(env, arguments):
    """定位当前不透明查询令牌绑定的持久分页状态。"""
    token = env._page_token(arguments, 0)
    return env.page_queries[parse_page_token(token)[0]]


def result_page(env, arguments, total, offset, count, unit):
    """按统一格式生成当前页范围和后续查询令牌。"""
    end = offset + count
    identity = parse_page_token(env._page_token(arguments, offset))[0]
    page = {
        "query_id": identity,
        "unit": unit,
        "total": total,
        "start": offset + 1 if count else 0,
        "end": end,
        "next_page_token": env._page_token(arguments, end) if end < total else None,
        "truncated": end < total,
    }

    if page["next_page_token"] and env._query_tool == "read_detail":
        page["next_read"] = {"tool_name": "read_detail", "arguments": detail_arguments({"page_token": page["next_page_token"]})}
    return page


def describe_page(page, tool):
    """按最终展示范围说明末页，只从已发放的游标构造续读动作。"""
    token = page.get("next_page_token")
    if token:
        owner = page.get("continuation_tool") or tool
        args = {"page_token": token}
        page["next_read"] = {"tool_name": owner, "arguments": detail_arguments(args) if owner == "read_detail" else args}
    elif not page.get("truncated") and (("end" in page and page["end"] == page.get("total")) or page.get("unit") == "candidate_page"):
        page["page_status"] = "last_page"
        page["message"] = "Final page for this query. There is no next page. Do not increment its cursor. Continue with another investigation action."
        page.pop("next_read", None)


def parse_page_token(token):
    """拆分运行内短查询编号和偏移；查询约束仍由对应状态持有者验证。"""
    identity, offset = token.rsplit(":", 1)
    return identity, int(offset)


def detail_arguments(arguments):
    """把内部冻结读取位置投影为唯一公开引用，不猜测引用前缀。"""
    if "ref" in arguments:
        return arguments
    if "page_token" in arguments:
        return {"ref": {"kind": "page", "id": arguments["page_token"]}}
    if "fragment_ref" in arguments:
        return {"ref": {"kind": "fragment", "id": arguments["fragment_ref"],
                        **{key: arguments[key] for key in ("path", "offset") if key in arguments}}}
    if "result_ref" in arguments:
        return {"ref": {"kind": "group", "id": arguments["result_ref"]}}
    if "event_ids" in arguments:
        return {"ref": {"kind": "event", "id": arguments["event_ids"][0]}}
    if "record_ids" in arguments and len(arguments["record_ids"]) == 1:
        if "member" in arguments:
            return {"ref": {"kind": "member", "id": arguments["record_ids"][0], "member": arguments["member"]}}
        return {"ref": {"kind": "record", "id": arguments["record_ids"][0]}}
    return arguments


def resolve_detail(arguments):
    """将已校验的公开引用解析成现有冻结读取参数。"""
    ref = arguments["ref"]
    if ref["kind"] == "member":
        return {"record_ids": [ref["id"]], "member": ref["member"]}
    field = {"record": "record_ids", "event": "event_ids", "group": "result_ref",
             "page": "page_token", "fragment": "fragment_ref"}[ref["kind"]]
    return {field: [ref["id"]] if field in {"record_ids", "event_ids"} else ref["id"],
            **{key: ref[key] for key in ("path", "offset") if key in ref}}


def fragment_coverage_key(ref, path):
    """用相同的冻结引用与 JSON 路径关联交付回执。"""
    return "fragment:" + digest([ref, path])
