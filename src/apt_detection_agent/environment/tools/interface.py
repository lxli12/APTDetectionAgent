"""工具调用、反馈和模型可见工具合同。"""

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field
from typing_extensions import TypedDict

from apt_detection_agent.utils.configuration import Contract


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
    return {
        "query_id": identity,
        "unit": unit,
        "total": total,
        "start": offset + 1 if count else 0,
        "end": end,
        "next_page_token": env._page_token(arguments, end) if end < total else None,
        "truncated": end < total,
    }


def parse_page_token(token):
    """拆分运行内短查询编号和偏移；查询约束仍由对应状态持有者验证。"""
    identity, offset = token.rsplit(":", 1)
    return identity, int(offset)
