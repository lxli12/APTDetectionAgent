"""工具调用、反馈和模型可见工具合同。"""

import base64
import json
from typing import Any, Literal
from typing_extensions import TypedDict
from pydantic import Field
from apt_detection_agent.utils.configuration import Contract



class ToolCall(Contract):
    tool_name: str
    arguments: dict


class ToolSpec(Contract):
    name: str
    description: str
    category: Literal["detector", "provenance", "memory_read", "control"]
    input_schema: dict
    output_schema: dict = Field(default_factory=lambda: {"type": "object"})


class ToolFeedback(TypedDict):
    """所有新调用的执行事实；历史产物可缺失，不能补造。"""

    code: str
    field: str | None
    message: str
    requested_action: Any
    visible_until_exclusive: int
    tool_executed: bool
    memory_committed: bool


class ToolResult(Contract):
    feedback: ToolFeedback | None = None
    call_id: str
    tool_name: str
    status: Literal["ok", "invalid", "budget_exceeded", "not_ready", "tool_error"]
    visible_until_exclusive: int
    state_version_before: int
    state_version_after: int
    payload: dict = Field(default_factory=dict)
    anomaly_card_ids: list[str] = Field(default_factory=list)
    evidence_card_ids: list[str] = Field(default_factory=list)
    page: dict = Field(
        default_factory=lambda: {"next_page_token": None, "truncated": False}
    )
    usage: dict = Field(default_factory=dict)
    artifact_refs: list[str] = Field(default_factory=list)
    error: str | None = None


def model_schema(tools, *, prompt_view=False):
    """模型只选择一个动作，读取与记忆写入共享实际注册合同。"""
    return {
        "type": "object",
        "properties": {
            "decision_summary": {"type": "string", "minLength": 1},
            "action": {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {
                            "tool_name": {"const": tool["name"]},
                            "arguments": (
                                {
                                    "type": "object",
                                    "description": "Use selected tool parameters.",
                                }
                                if prompt_view
                                else tool["parameters"]
                            ),
                        },
                        "required": ["tool_name", "arguments"],
                        "additionalProperties": False,
                    }
                    for tool in tools
                ]
            },
        },
        "required": ["decision_summary", "action"],
        "additionalProperties": False,
    }


def query_state(env, arguments):
    token = env._page_token(arguments, 0)
    return env.page_queries[json.loads(base64.urlsafe_b64decode(token))["identity"]]


def result_page(env, arguments, total, offset, count, unit):
    end = offset + count
    identity = json.loads(base64.urlsafe_b64decode(env._page_token(arguments, offset)))[
        "identity"
    ]
    return {
        "query_id": identity,
        "unit": unit,
        "total": total,
        "start": offset + 1 if count else 0,
        "end": end,
        "next_page_token": env._page_token(arguments, end) if end < total else None,
        "truncated": end < total,
    }
