"""统一Qwen原生工具解析、严格类型恢复及官方隐式思考边界。"""

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# 思考边界回移自vLLM v0.20.1，工具提取继承部署版本的官方实现。
# https://github.com/vllm-project/vllm/blob/v0.20.1/vllm/reasoning/qwen3_reasoning_parser.py

import json
import re
from functools import cache
from importlib import import_module
from types import SimpleNamespace

from apt_detection_agent.models.messages import response_message, tool_parameter_schema

QWEN_TOOL_PARSER = "apt_qwen3_coder"
QWEN_REASONING_PARSER = "apt_qwen3"
QWEN_TOOL_CALL = re.compile(r"<tool_call>\s*<function=([A-Za-z_][A-Za-z_0-9.-]*)>(.*?)</function>\s*</tool_call>\s*", re.DOTALL)
QWEN_TOOL_PARAMETER = re.compile(r"\s*<parameter=([A-Za-z_][A-Za-z_0-9.-]*)>(.*?)</parameter>", re.DOTALL)


def native_tool_parser(name, tokenizer):
    """本地调查与RL复用官方解析器，Qwen仅收窄参数类型转换。"""
    if name == QWEN_TOOL_PARSER:
        register_qwen_parsers()
    manager = import_module("vllm.tool_parsers").ToolParserManager
    parser = manager.get_tool_parser(name)
    return (_qwen_tool_parser_type(parser) if name == "qwen3_coder" else parser)(tokenizer)


def native_reasoning_parser(name, tokenizer):
    """复用服务端官方思考分区，缺失闭合由统一调用恢复处理。"""
    if name == QWEN_REASONING_PARSER:
        register_qwen_parsers()
    manager = import_module("vllm.reasoning").ReasoningParserManager
    return manager.get_reasoning_parser(name)(tokenizer)


@cache
def register_qwen_parsers():
    """通过官方插件注册接口共享解析实现，不覆盖上游解析器名称。"""
    tool_manager = import_module("vllm.tool_parsers").ToolParserManager
    reasoning_manager = import_module("vllm.reasoning").ReasoningParserManager
    tool_manager.register_module(name=QWEN_TOOL_PARSER, module=_qwen_tool_parser_type(tool_manager.get_tool_parser("qwen3_coder")))
    reasoning_manager.register_module(name=QWEN_REASONING_PARSER, module=_qwen_reasoning_parser_type(reasoning_manager.get_reasoning_parser("qwen3")))


def native_tool_message(parser, message, tools, *, reasoning_parser=None, finish_reason=None):
    """复用官方解析并恢复完整Qwen调用，原始响应和业务校验保持独立。"""
    message = response_message(message)
    if message.get("tool_calls"):
        return message
    request = SimpleNamespace(tools=[
        SimpleNamespace(type=tool["type"], function=SimpleNamespace(**tool["function"])) for tool in tools or []
    ])
    content = message.get("content") or ""
    if reasoning_parser is not None and message.get("reasoning_content") is None:
        reasoning, content = reasoning_parser.extract_reasoning(content, request)
        message = {**message, "content": content, "reasoning_content": reasoning}
    if tools is None:
        return message
    if getattr(parser, "strict_tool_calls", False):
        if finish_reason not in {"stop", "tool_calls"}:
            return message
        thought = message.get("reasoning_content") or ""
        from_thinking = not content and bool(thought)
        complete = _complete_qwen_tool_call(thought if from_thinking else content or "")
        if complete is None:
            return message
        prefix, content = complete
        parser.tools = request.tools
        result = parser.extract_tool_calls(content, request)
        if not result.tool_calls:
            return message
        return {
            **message,
            **({"reasoning_content": prefix} if from_thinking else {}),
            "content": "" if from_thinking else prefix,
            "tool_calls": [call.model_dump() for call in result.tool_calls],
        }
    result = parser.extract_tool_calls(content or "", request)
    return {**message, "content": result.content, "tool_calls": [call.model_dump() for call in result.tool_calls]}


@cache
def _qwen_tool_parser_type(base):
    """保留vLLM工具提取实现，分支类型投影和严格JSON转换由本地统一适配。"""

    class QwenToolParser(base):
        """基于vLLM 0.19.1 Qwen3CoderToolParser恢复类型，不修补模型参数。"""

        strict_tool_calls = True

        def __init__(self, tokenizer, tools=None):
            """初始化官方解析状态和按原schema身份复用的类型视图。"""
            super().__init__(tokenizer, tools)
            self._argument_views = {}

        def _get_arguments_config(self, func_name, tools):
            """从当步声明派生类型视图，原合同继续由既有Validator消费。"""
            for tool in tools or []:
                if tool.function.name != func_name:
                    continue
                schema = tool.function.parameters
                cached = self._argument_views.get(func_name)
                if cached is None or cached[0] is not schema:
                    cached = (schema, tool_parameter_schema(schema).get("properties", {}))
                    self._argument_views[func_name] = cached
                return cached[1]
            return {}

        def _convert_param_value(self, value, name, fields, func_name):
            """字符串保留原文；其他显式类型仅解码JSON，失败交原合同反馈。"""
            rule = fields.get(name) or self._get_arguments_config(func_name, self.tools).get(name)
            if not rule or _tool_string_value(rule, value):
                return value
            try:
                return json.loads(value)
            except ValueError:
                return value

    return QwenToolParser


def _tool_string_value(schema, value):
    """保留字符串类型及显式字符串枚举，不把字符串联合分支猜成其他类型。"""
    kind = schema.get("type")
    if kind == "string" or isinstance(kind, list) and "string" in kind:
        return True
    if schema.get("const") == value or value in schema.get("enum", []):
        return True
    return any(_tool_string_value(branch, value) for key in ("anyOf", "oneOf", "allOf") for branch in schema.get(key, []))


@cache
def _qwen_reasoning_parser_type(base):
    """复用官方0.20.1边界修复，回移到当前部署的0.19.1解析接口。"""
    delta_message_type = import_module("vllm.entrypoints.openai.engine.protocol").DeltaMessage

    class QwenReasoningParser(base):
        """回移vLLM 0.20.1的隐式工具边界，服务与训练共用同一思考分区。"""

        def __init__(self, tokenizer, *args, **kwargs):
            """沿用官方初始化，登记思考开关和工具边界token。"""
            super().__init__(tokenizer, *args, **kwargs)
            chat_kwargs = kwargs.get('chat_template_kwargs', {}) or {}
            self.thinking_enabled = chat_kwargs.get('enable_thinking', True)
            self._tool_call_tag = '<tool_call>'
            self._tool_call_token_id = self.vocab.get(self._tool_call_tag)
            self._tool_call_end_tag = '</tool_call>'
            self._tool_call_end_token_id = self.vocab.get(self._tool_call_end_tag)

        def is_reasoning_end(self, input_ids):
            """反向匹配最新思考边界，跳过prompt内已成对的工具示例。"""
            start_token_id = self.start_token_id
            end_token_id = self.end_token_id
            tool_call_token_id = self._tool_call_token_id
            tool_call_end_token_id = self._tool_call_end_token_id
            for i in range(len(input_ids) - 1, -1, -1):
                token_id = input_ids[i]
                if token_id == start_token_id:
                    return False
                if token_id == end_token_id:
                    return True
                if tool_call_token_id is not None and token_id == tool_call_token_id:
                    if tool_call_end_token_id is not None and any((input_ids[j] == tool_call_end_token_id for j in range(i + 1, len(input_ids)))):
                        continue
                    return True
            return False

        def is_reasoning_end_streaming(self, input_ids, delta_ids):
            """按当前片段识别显式或隐式思考结束，兼容一次性迭代器。"""
            delta_ids = tuple(delta_ids)
            if super().is_reasoning_end_streaming(input_ids, delta_ids):
                return True
            if self._tool_call_token_id is not None:
                return self._tool_call_token_id in delta_ids
            return False

        def extract_content_ids(self, input_ids):
            """保留显式思考之后或隐式工具标记开始的实际token。"""
            result = super().extract_content_ids(input_ids)
            if result:
                return result
            if self._tool_call_token_id is not None and self._tool_call_token_id in input_ids:
                tool_call_index = len(input_ids) - 1 - input_ids[::-1].index(self._tool_call_token_id)
                return input_ids[tool_call_index:]
            return []

        def extract_reasoning(self, model_output, request):
            """按官方显式或隐式边界分开思考与正文，不重写生成内容。"""
            model_output_parts = model_output.partition(self.start_token)
            model_output = model_output_parts[2] if model_output_parts[1] else model_output_parts[0]
            if self.end_token in model_output:
                reasoning, _, content = model_output.partition(self.end_token)
                return (reasoning, content or None)
            if not self.thinking_enabled:
                return (None, model_output)
            tool_call_index = model_output.find(self._tool_call_tag)
            if tool_call_index != -1:
                reasoning = model_output[:tool_call_index]
                content = model_output[tool_call_index:]
                return (reasoning or None, content or None)
            return (model_output, None)

        def extract_reasoning_streaming(self, previous_text, current_text, delta_text, previous_token_ids, current_token_ids, delta_token_ids):
            """按官方边界分发流式思考和正文，保留工具起始标记。"""
            if self.start_token_id in delta_token_ids:
                start_idx = delta_text.find(self.start_token)
                if start_idx >= 0:
                    delta_text = delta_text[start_idx + len(self.start_token):]
            if self.end_token_id in delta_token_ids:
                end_index = delta_text.find(self.end_token)
                if end_index >= 0:
                    reasoning = delta_text[:end_index]
                    content = delta_text[end_index + len(self.end_token):]
                    if not reasoning and (not content):
                        return None
                    return delta_message_type(reasoning=reasoning if reasoning else None, content=content if content else None)
                return None
            if self._tool_call_token_id is not None and self._tool_call_token_id in delta_token_ids:
                tool_index = delta_text.find(self._tool_call_tag)
                if tool_index >= 0:
                    reasoning = delta_text[:tool_index]
                    content = delta_text[tool_index:]
                    return delta_message_type(reasoning=reasoning if reasoning else None, content=content if content else None)
            if not delta_text:
                return None
            elif self.end_token_id in previous_token_ids:
                return delta_message_type(content=delta_text)
            elif self._tool_call_token_id is not None and self._tool_call_token_id in previous_token_ids:
                return delta_message_type(content=delta_text)
            else:
                return delta_message_type(reasoning=delta_text)

    return QwenReasoningParser


def _complete_qwen_tool_call(text):
    """只接受唯一完整末尾调用及完整唯一参数，提交语义沿用官方工具标记。"""
    if text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        return None
    start = text.index("<tool_call>")
    call = QWEN_TOOL_CALL.fullmatch(text[start:])
    if call is None:
        return None
    parameters, position, names = call.group(2), 0, set()
    while parameters[position:].strip():
        parameter = QWEN_TOOL_PARAMETER.match(parameters, position)
        if parameter is None or parameter.group(1) in names:
            return None
        if any(tag in parameter.group(2) for tag in ("<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>")):
            return None
        names.add(parameter.group(1))
        position = parameter.end()
    return text[:start], text[start:]

