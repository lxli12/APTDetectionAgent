"""维护固定调查消息、工具声明及统一调用对象的解析，不绑定模型语法。"""

import json
import re
from copy import deepcopy
from functools import cache

from apt_detection_agent.utils.configuration import resource_root

INVESTIGATION_PROTOCOL = "native_tool_call_v1"
CONTEXT_PROTOCOL = "window_tool_history_v2"
STRUCTURED_PURPOSES = frozenset({"history_compaction", "material_selection", "case_disposition"})


@cache
def load_prompt(name):
    """从统一提示词目录缓存读取文本，过滤模板注释块并保留正文空格。"""
    raw = (resource_root() / "apt_detection_agent/prompts" / f"{name}.txt").read_text()
    cleaned = re.sub(r"<!--.*?-->", "", raw, flags=re.DOTALL)
    return re.sub(r"\n{3,}", "\n\n", cleaned).rstrip("\n")


def chat_messages(system, body):
    """按固定角色和字段顺序组织系统协议与当前调查输入。"""
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(body, ensure_ascii=False, separators=(",", ":"))}]


def history_assistant(raw_response, message=None):
    """保存可接续的原生响应；损坏调用保留为明确的原始输出记录。"""
    if message is None and (not raw_response or not raw_response.get("choices")):
        return None
    original = response_message(message if message is not None else raw_response["choices"][0]["message"])
    message = {key: deepcopy(original[key]) for key in ("content", "reasoning_content", "tool_calls") if original.get(key) is not None}
    message["role"] = "assistant"
    try:
        for call in message.get("tool_calls", []):
            arguments = call["function"]["arguments"]
            if not call.get("id") or not call["function"].get("name"):
                raise ValueError("missing native call identity")
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            if not isinstance(parsed, dict):
                raise ValueError("arguments are not an object")
            if not isinstance(arguments, str):
                call["function"]["arguments"] = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    except (KeyError, TypeError, ValueError):
        return {"role": "assistant", "content": json.dumps({"invalid_native_response": original}, ensure_ascii=False, separators=(",", ":"))}
    return message


def conversation_messages(system, initial, history, latest, content, summaries=()):
    """窗内接续真实调用；新窗用交接与推进回执开启独立消息后缀。"""
    bootstrap = initial is None
    if bootstrap and latest:
        scope = json.loads(content)["scope"]
        initial = {"role": "user", "content": json.dumps({"window_start": scope.get("window"), "instruction": load_prompt("window_resume")}, ensure_ascii=False, separators=(",", ":"))}
    elif bootstrap:
        delivery = [{"role": "user", "content": content}]
        return [{"role": "system", "content": system}, *delivery], delivery
    messages = [{"role": "system", "content": system}, initial]
    if summaries:
        messages.append({"role": "user", "content": json.dumps({
            "historical_handoff": list(summaries),
            "authority": "Scope is a recorded delivery receipt for its named window. Summary text is prior assessment and context. The latest investigation snapshot supplies current cases, tasks, alerts and obligations.",
        }, ensure_ascii=False, separators=(",", ":"))})
    messages.extend(history)
    if latest:
        messages.append(latest)
    calls = (latest or {}).get("tool_calls", [])
    delivery = [{"role": "tool", "tool_call_id": call["id"], "content": content} for call in calls]
    if not delivery:
        delivery = [{"role": "user", "content": content}]
    return [*messages, *delivery], ([initial, *delivery] if bootstrap else delivery)


def tool_definitions(tools):
    """所有生成链路复用同一工具视图，执行端仍校验注册表原合同。"""
    return [{"type": "function", "function": {**tool, "parameters": tool_parameter_schema(tool["parameters"])}} for tool in tools]


def tool_parameter_schema(schema):
    """从严格合同派生模型可见字段与操作枚举，执行端仍使用原合同。"""
    schema = deepcopy(schema)
    branches = schema.pop("oneOf", None)
    if branches:
        properties = {}
        for branch in branches:
            for name, value in branch.get("properties", {}).items():
                properties.setdefault(name, []).append(value)
        if properties and all(branch.get("type") == "object" or "properties" in branch for branch in branches):
            schema["type"] = "object"
            schema["properties"] = {
                name: values[0] if all(value == values[0] for value in values) else {"anyOf": values}
                for name, values in properties.items()
            }
            common = set(branches[0].get("required", []))
            for branch in branches[1:]:
                common.intersection_update(branch.get("required", []))
            schema["required"] = sorted(common)
            for key in ("operation", "tool_name"):
                if key not in common:
                    continue
                rules = [branch["properties"][key] for branch in branches]
                if all("const" in rule or "enum" in rule for rule in rules):
                    choices = [choice for rule in rules for choice in (rule["enum"] if "enum" in rule else [rule["const"]])]
                    schema["properties"][key] = {"type": "string", "enum": list(dict.fromkeys(choices))}
        else:
            schema["anyOf"] = branches
    for name, value in schema.get("properties", {}).items():
        schema["properties"][name] = tool_parameter_schema(value)
    if isinstance(schema.get("items"), dict):
        schema["items"] = tool_parameter_schema(schema["items"])
    for keyword in ("anyOf", "allOf"):
        if keyword in schema:
            schema[keyword] = [tool_parameter_schema(value) for value in schema[keyword]]
    return schema


def grammar_schema(value):
    """移除后端不支持的生成约束，唯一性与非空白要求仍由原合同校验。"""
    if isinstance(value, dict):
        omitted = {"uniqueItems"}
        if value.get("type") == "string" and value.get("pattern") == r"\S":
            # XGrammar 将该模式当作整串语法，带长度约束的字符串还会拒绝 JSON 转义。
            omitted.update(("pattern", "minLength"))
        return {key: grammar_schema(item) for key, item in value.items() if key not in omitted}
    if isinstance(value, list):
        return [grammar_schema(item) for item in value]
    return value


def tools_for_context(context):
    """调查声明实际工具，摘要不传入任何调查工具。"""
    if context.get("purpose") == "baseline" and not context["tools"]:
        return None
    return None if context.get("purpose") in STRUCTURED_PURPOSES else context["tools"]


def ordered_message(message):
    """统一响应消息字段顺序，只重排字段，不改动供应商内容。"""
    names = ("role", "content", "reasoning_content")
    return {
        **{name: message[name] for name in names if name in message},
        **{key: value for key, value in message.items() if key not in names},
    }


def response_message(message):
    """把服务的思考字段映射到共享消息，保留原始响应由调用方存档。"""
    result = dict(message)
    reasoning = result.pop("reasoning", None)
    if result.get("reasoning_content") is None and reasoning is not None:
        result["reasoning_content"] = reasoning
    return ordered_message(result)


def parse_model_message(message, finish_reason, *, summary=False):
    """调查读取原生调用，辅助生成独立解析 JSON，不在协议之间回退。"""
    if finish_reason not in ({"stop", "length"} if summary else {"stop", "length", "tool_calls"}):
        return {"invalid_finish_reason": finish_reason}
    if summary:
        text = message.get("content") or ""
        if not text.strip():
            if finish_reason == "length":
                return {"invalid_generation_response": "thinking_limit" if message.get("reasoning_content") else "output_limit"}
            return {"invalid_generation_response": "empty_final"}
        return parse_summary_generation(
            text,
            thinking=text.lstrip().startswith("<think>"),
            limit_reached=finish_reason == "length",
        )
    calls = message.get("tool_calls") or []
    if not calls:
        return {"invalid_generation_response": "tool_call_limit" if finish_reason == "length" else "no_tool_call"}
    if len(calls) > 1:
        return {"invalid_raw_response": message, "parse_error": f"expected one tool call, received {len(calls)}"}
    function = calls[0].get("function") or {}
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        parsed = parse_json_object(arguments)
        if "invalid_raw_response" in parsed:
            if finish_reason == "length" and parsed.get("incomplete_json"):
                return {"invalid_generation_response": "tool_call_limit"}
            return parsed
        arguments = parsed
    if not isinstance(function.get("name"), str) or not function["name"] or not isinstance(arguments, dict):
        return {"invalid_raw_response": message, "parse_error": "tool call requires a function name and JSON object arguments"}
    return {"action": {"tool_name": function["name"], "arguments": arguments}}


def parse_summary_generation(text, *, thinking=False, limit_reached=False):
    """复用一次JSON解析，区分真实额度截断与普通格式错误。"""
    if thinking:
        _, closed, answer = text.partition("</think>")
        if not closed:
            return {"invalid_generation_response": "thinking_limit" if limit_reached else "thinking_unclosed"}
        text = answer.strip()
    if isinstance(text, str):
        fenced = re.fullmatch(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*", text, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced[1]
    decision = parse_json_object(text)
    if "invalid_raw_response" in decision and limit_reached:
        if decision.get("incomplete_json"):
            return {"invalid_generation_response": "final_json_limit"}
        if not isinstance(text, str) or not text.strip():
            return {"invalid_generation_response": "output_limit"}
    return decision


def parse_json_object(text):
    """解析完整JSON对象，保留解析器给出的具体位置和失败原因。"""
    original = text
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        if isinstance(text, str) and exc.msg == "Extra data":
            stripped = text.lstrip()
            try:
                decoded, end = json.JSONDecoder().raw_decode(stripped)
                tail = stripped[end:].strip()
                if isinstance(decoded, dict) and tail in {"}", "}}", "```", "}```"}:
                    return decoded
            except json.JSONDecodeError:
                pass
        return {
            "invalid_raw_response": original,
            "parse_error": f"invalid JSON at line {exc.lineno} column {exc.colno} ({exc.msg})",
            "incomplete_json": exc.pos >= len(text.rstrip()) or exc.msg.startswith("Unterminated"),
        }
    except TypeError:
        return {"invalid_raw_response": original, "parse_error": "response contains no JSON text"}
    if not isinstance(value, dict):
        return {"invalid_raw_response": original, "parse_error": "response must be a JSON object rather than an array or scalar"}
    return value
