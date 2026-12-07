"""统一聊天消息、供应商请求、本地模板及训练响应的适配转换。"""

import json
import os
import re
import sys
import time
import urllib.request
from collections import deque
from copy import deepcopy
from functools import cache
from importlib import import_module
from types import SimpleNamespace


from apt_detection_agent.utils.configuration import resource_root

INVESTIGATION_PROTOCOL = "native_tool_call_v1"
CONTEXT_PROTOCOL = "window_tool_history_v2"
STRUCTURED_PURPOSES = frozenset({"history_compaction", "material_selection", "alert_review"})

GENERATION_USAGE_FIELDS = (
    "input_tokens", "output_tokens", "cached_input_tokens", "thinking_tokens", "final_tokens",
    "time_to_first_token_seconds", "thinking_seconds", "final_seconds",
)


class GenerationMetrics:
    """按Swift返回的真实token统计思考与回答数量，不估算非流式耗时。"""

    def __init__(self, thinking, closing_ids):
        """绑定思考模式与闭合标记，保留匹配所需的有界尾部。"""
        self.thinking = thinking
        self.closing_ids = tuple(closing_ids)
        self.tail = deque(maxlen=len(self.closing_ids))
        self.closed = not thinking
        self.output_tokens = 0
        self.thinking_tokens = 0

    def observe(self, token_ids):
        """累计生成数量，闭合标记归思考，后续结束标记归回答。"""
        self.output_tokens += len(token_ids)
        if not self.closed:
            for token in token_ids:
                self.thinking_tokens += 1
                self.tail.append(token)
                if tuple(self.tail) == self.closing_ids:
                    self.closed = True
                    break

    def usage(self):
        """返回实际阶段数量，非流式生成的时间指标留空。"""
        return {
            "thinking_tokens": self.thinking_tokens,
            "final_tokens": self.output_tokens - self.thinking_tokens,
            "time_to_first_token_seconds": None,
            "thinking_seconds": None if self.thinking else 0.0,
            "final_seconds": None,
            "phase_timing_method": "unavailable_nonstream",
        }


@cache
def load_prompt(name):
    """从统一提示词目录缓存读取文本，保留模板本身的空格。"""
    return (resource_root() / "apt_detection_agent/prompts" / f"{name}.txt").read_text().rstrip("\n")


def provider_generation_usage(usage):
    """沿用供应商报告的思考数量；完整响应没有分段时间时明确留空。"""
    thinking = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    output = usage.get("completion_tokens")
    return {
        "thinking_tokens": thinking,
        "final_tokens": output - thinking if output is not None and thinking is not None else None,
        "time_to_first_token_seconds": None,
        "thinking_seconds": None,
        "final_seconds": None,
        "phase_timing_method": "unavailable_nonstream",
    }


def chat_messages(system, body):
    """按固定角色和字段顺序组织系统协议与当前调查输入。"""
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(body, ensure_ascii=False, separators=(",", ":"))}]


def history_assistant(raw_response, message=None):
    """保存可接续的原生响应；损坏调用保留为明确的原始输出记录。"""
    if message is None and (not raw_response or not raw_response.get("choices")):
        return None
    original = message if message is not None else raw_response["choices"][0]["message"]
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
        messages.append({"role": "user", "content": json.dumps({"historical_handoff": list(summaries), "authority": "Historical observations and model assessments only. A saved or submitted judgment is not independent confirmation; current feedback supplies the latest state."}, ensure_ascii=False, separators=(",", ":"))})
    messages.extend(history)
    if latest:
        messages.append(latest)
    calls = (latest or {}).get("tool_calls", [])
    delivery = [{"role": "tool", "tool_call_id": call["id"], "content": content} for call in calls]
    if not delivery:
        delivery = [{"role": "user", "content": content}]
    return [*messages, *delivery], ([initial, *delivery] if bootstrap else delivery)


def template_messages(messages, *, training=False):
    """按本地 Qwen 官方用户轮次转换思考及工具参数，训练历史不计损失。"""
    result = deepcopy(messages)
    last_user = next((i for i in range(len(result) - 1, -1, -1) if result[i]["role"] == "user"), -1)
    for index, message in enumerate(result):
        if message.get("role") != "assistant":
            continue
        if training:
            message["loss"] = False
        reasoning = message.pop("reasoning_content", None)
        if index < last_user:
            content = message.get("content") or ""
            if isinstance(content, str) and "</think>" in content:
                message["content"] = content.split("</think>")[-1].lstrip("\n")
        elif reasoning is not None:
            message["content"] = "<think>\n" + reasoning + "\n</think>\n\n" + (message.get("content") or "")
        for call in message.get("tool_calls", []):
            arguments = call["function"]["arguments"]
            if isinstance(arguments, str):
                call["function"]["arguments"] = json.loads(arguments)
    return result


def template_options(options, thinking=None):
    """合并模型模板选项及单次思考设置，计数和生成共享结果。"""
    return {**options, **({"enable_thinking": thinking} if thinking is not None else {})}


def tool_definitions(tools, *, constrained=False):
    """复用注册表合同；受约束后端保留分支必填关系，计数与请求共享定义。"""
    return [{"type": "function", "function": {**tool, "parameters": grammar_schema(tool["parameters"]) if constrained else tool_parameter_schema(tool["parameters"])}} for tool in tools]


def tool_parameter_schema(schema, *, argument=False):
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
        schema["properties"][name] = tool_parameter_schema(value, argument=True)
    if isinstance(schema.get("items"), dict):
        schema["items"] = tool_parameter_schema(schema["items"], argument=True)
    for keyword in ("anyOf", "allOf"):
        if keyword in schema:
            schema[keyword] = [tool_parameter_schema(value, argument=True) for value in schema[keyword]]
    return schema


def grammar_schema(value):
    """仅移除当前官方语法后端不支持的唯一性关键字，接收端仍校验原合同。"""
    if isinstance(value, dict):
        return {key: grammar_schema(item) for key, item in value.items() if key != "uniqueItems"}
    if isinstance(value, list):
        return [grammar_schema(item) for item in value]
    return value


def native_tool_parser(name, tokenizer):
    """仅在本地RL装配时加载与HTTP服务相同的官方工具解析器。"""
    manager = import_module("vllm.tool_parsers").ToolParserManager
    return manager.get_tool_parser(name)(tokenizer)


def native_reasoning_parser(name, tokenizer):
    """在RL适配层复用服务端官方思考解析，避免执行思考中的工具示例。"""
    manager = import_module("vllm.reasoning").ReasoningParserManager
    return manager.get_reasoning_parser(name)(tokenizer)


def native_tool_message(parser, message, tools, *, reasoning_parser=None):
    """统一复用官方思考解析，调查才解析原生工具，辅助请求保留纯 JSON。"""
    request = SimpleNamespace(tools=[
        SimpleNamespace(type=tool["type"], function=SimpleNamespace(**tool["function"])) for tool in tools or []
    ])
    content = message.get("content") or ""
    if reasoning_parser is not None and message.get("reasoning_content") is None:
        reasoning, content = reasoning_parser.extract_reasoning(content, request)
        message = {**message, "content": content, "reasoning_content": reasoning}
    if tools is None:
        return message
    result = parser.extract_tool_calls(content or "", request)
    return {**message, "content": result.content, "tool_calls": [call.model_dump() for call in result.tool_calls]}


def tools_for_context(context):
    """调查声明实际工具，摘要不传入任何调查工具。"""
    if context.get("purpose") == "baseline" and not context["tools"]:
        return None
    return None if context.get("purpose") in STRUCTURED_PURPOSES else context["tools"]


def smolagents_model(policy, builder, record):
    """让作者 smolagents 循环复用项目模型、模板与真实用量，不接管调查流程。"""
    smol = import_module("smolagents.models")

    class ProjectModel(smol.Model):
        """把 smolagents 的原生消息映射为项目统一模型请求。"""

        def __init__(self):
            """初始化作者框架需要的 token 计数字段。"""
            super().__init__()

        def __call__(self, messages, stop_sequences=None, grammar=None, tools_to_call_from=None, **kwargs):
            """返回作者框架消息，所有模型角色共享同一冻结供应商配置。"""
            messages = smol.get_clean_message_list(messages, role_conversions=smol.tool_role_conversions, flatten_messages_as_text=True)
            tools = [smol.get_tool_json_schema(tool) for tool in tools_to_call_from or ()]
            context = {"purpose": "baseline", "messages": messages, "tools": tools}
            count = builder.message_counter(messages, tools=tools)
            if count > builder.token_budget:
                raise ValueError(f"ProvSeek input {count} exceeds frozen input budget {builder.token_budget}")
            started = time.monotonic()
            response = policy.act(context)
            record(context, response, time.monotonic() - started)
            if "invalid_provider_model" in response.decision:
                raise ValueError(str(response.decision))
            body = response.raw_response["choices"][0]["message"]
            self.last_input_token_count = response.usage.get("input_tokens")
            self.last_output_token_count = response.usage.get("output_tokens")
            message = smol.ChatMessage.from_dict({key: deepcopy(body[key]) for key in ("role", "content", "tool_calls") if key in body})
            return smol.parse_tool_args_if_needed(message) if message.tool_calls else message

    return ProjectModel()


def baseline_generate(policy, builder, system, prompt, record, history=None):
    """固定领域流程复用同一供应商与模板，返回原始正文并记录实际调用。"""
    messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": prompt}]
    context = {"purpose": "baseline", "messages": messages, "tools": []}
    count = builder.message_counter(messages, tools=[])
    if count > builder.token_budget:
        raise ValueError(f"baseline input {count} exceeds frozen input budget {builder.token_budget}")
    started = time.monotonic()
    response = policy.act(context)
    record(context, response, time.monotonic() - started)
    if "invalid_provider_model" in response.decision:
        raise ValueError(str(response.decision))
    return response.raw_response["choices"][0]["message"].get("content") or ""


def baseline_embeddings(texts, options, timeout):
    """使用指定嵌入端点批量编码检索材料，不改变生成模型配置。"""
    request = urllib.request.Request(
        options["base_url"].rstrip("/") + "/embeddings",
        data=json.dumps({"model": options["model"], "input": texts}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ[options["api_key_env"]]},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    return [row["embedding"] for row in sorted(body["data"], key=lambda row: row["index"])], body.get("usage", {})


def tool_request(context, *, required=False):
    """普通服务使用同一工具声明与单调用策略。"""
    tools = tools_for_context(context)
    choice = "required" if required and context.get("purpose") != "baseline" else "auto"
    return {} if tools is None else {"tools": tools, "tool_choice": choice, "parallel_tool_calls": False}


def sampling_options(temperature, generation, non_thinking_generation, thinking):
    """按实际请求的思考模式选取模型采样参数，不改变统一容量预算。"""
    return {"temperature": temperature, **(generation or {}), **((non_thinking_generation or {}) if not thinking else {})}


def vllm_payload(context, model, temperature, max_tokens, options, seed, stop_token_ids, generation=None, non_thinking_generation=None):
    """把状态视图与实际工具交给vLLM，摘要沿用独立生成额度。"""
    response_format = {}
    if context.get("purpose") in {"material_selection", "alert_review"}:
        schema = grammar_schema(context["decision_schema"])
        if context["purpose"] == "alert_review":
            # 交叉字段语义由既有接收校验保留，语法后端约束完整对象及字段合同。
            schema.pop("oneOf", None)
        response_format = {"response_format": {"type": "json_schema", "json_schema": {"name": context["purpose"], "schema": schema}}}
    return {
        "model": model,
        "messages": context["messages"],
        **sampling_options(temperature, generation, non_thinking_generation, template_options(options, context.get("thinking")).get("enable_thinking", True)),
        "max_tokens": context.get("max_output_tokens", max_tokens),
        "seed": seed,
        "stop_token_ids": stop_token_ids,
        "ignore_eos": False,
        "chat_template_kwargs": template_options(options, context.get("thinking")),
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
        **response_format,
        **tool_request(context, required=True),
    }


def receive_vllm_stream(response, progress_interval=None):
    """合并官方SSE响应并按片段到达时间记录思考耗时，不估算token数量。"""
    content, reasoning, calls, token_ids = [], [], {}, []
    body = {"choices": [{"message": {"role": "assistant"}, "finish_reason": None}]}
    first = first_content = last_reasoning = None
    completed = False
    started = last_report = time.perf_counter()
    reported = False
    try:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                completed = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError("GENERATION_ERROR: " + json.dumps(event["error"], ensure_ascii=False))
            for key in ("id", "model", "created", "system_fingerprint", "usage"):
                if event.get(key) is not None:
                    body[key] = event[key]
            for choice in event.get("choices", []):
                token_ids.extend(choice.get("token_ids") or [])
                delta = choice.get("delta", {})
                thought = delta.get("reasoning") or delta.get("reasoning_content")
                text = delta.get("content")
                for fragment in delta.get("tool_calls") or []:
                    index = fragment["index"]
                    call = calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if fragment.get("id"):
                        call["id"] = fragment["id"]
                    function = fragment.get("function") or {}
                    for key in ("name", "arguments"):
                        if function.get(key):
                            call["function"][key] += function[key]
                if thought or text or delta.get("tool_calls"):
                    now = time.perf_counter()
                    if progress_interval and sys.stderr.isatty() and now - last_report >= progress_interval:
                        phase = "思考" if thought else "工具参数" if delta.get("tool_calls") else "正文"
                        print(f"\r模型正在生成{phase}｜已用 {now - started:.0f} 秒", end="", file=sys.stderr, flush=True)
                        last_report = now
                        reported = True
                    first = now if first is None else first
                    if thought:
                        reasoning.append(thought)
                        last_reasoning = now
                    if text:
                        content.append(text)
                    if text or delta.get("tool_calls"):
                        first_content = now if first_content is None else first_content
                if choice.get("finish_reason") is not None:
                    body["choices"][0]["finish_reason"] = choice["finish_reason"]
                if choice.get("stop_reason") is not None:
                    body["choices"][0]["stop_reason"] = choice["stop_reason"]
    except KeyboardInterrupt as exc:
        exc.partial_response = {"reasoning_content": "".join(reasoning), "content": "".join(content), "tool_calls": list(calls.values())}
        raise
    finally:
        if reported:
            print(file=sys.stderr, flush=True)
    if not completed:
        raise RuntimeError("GENERATION_ERROR: vLLM stream interrupted; no complete response was received.")
    body["choices"][0]["message"].update(content="".join(content))
    body["choices"][0]["token_ids"] = token_ids
    if calls:
        body["choices"][0]["message"]["tool_calls"] = [calls[index] for index in sorted(calls)]
    if reasoning:
        body["choices"][0]["message"]["reasoning_content"] = "".join(reasoning)
    return body, {
        "thinking_seconds": ((first_content or last_reasoning) - first) if reasoning else 0.0,
        "phase_timing_method": "stream_arrival_excluding_first_token_wait",
    }


def render_chat(tokenizer, messages, options, *, tokenize, tools=None):
    """模型官方模板同时编码消息与工具，不复制工具标签实现。"""
    return tokenizer.apply_chat_template(
        template_messages(messages),
        tools=tools or [],
        tokenize=tokenize,
        add_generation_prompt=True,
        **options,
    )


def training_messages(messages, raw_response, *, response_token_ids=None, response_prefix_ids=None):
    """SFT保存真实原生调用，RL使用框架补齐前缀后的原始token。"""
    if response_token_ids is None and response_prefix_ids is not None:
        sampled = raw_response["choices"][0]["token_ids"]
        assistant = {"role": "assistant", "content": {
            "token_ids": [*response_prefix_ids, *sampled],
            "loss_scale": [0] * len(response_prefix_ids) + [1] * len(sampled),
        }}
    elif response_token_ids is not None:
        assistant = {"role": "assistant", "content": list(response_token_ids)}
    else:
        assistant = template_messages([raw_response["choices"][0]["message"]])[0]
        assistant["role"] = "assistant"
    assistant["loss"] = True
    return [*template_messages(messages, training=True), assistant]


def provider_generation(options, parameter, thinking):
    """把统一思考开关转换为供应商声明的参数结构。"""
    generation = dict(options)
    if parameter:
        generation[parameter] = {"type": "enabled" if thinking else "disabled"} if parameter == "thinking" else thinking
    return generation


def chat_payload(context, model, temperature, max_tokens, summary_response_mode, generation, seed=None, non_thinking_generation=None):
    """把统一上下文转换为 Chat Completion 请求，供应商差异只在此处处理。"""
    generation = dict(generation)
    if "chat_template_kwargs" in generation:
        generation["chat_template_kwargs"] = template_options(generation["chat_template_kwargs"], context.get("thinking"))
    if context.get("purpose") in {"history_compaction", "material_selection"}:
        if model.lower().startswith("glm-5.3") and context.get("purpose") == "material_selection":
            raise ValueError("Mini-agent selection requires a model that supports disabling thinking.")
        if model.lower().startswith("glm-5.3"):
            generation["thinking"] = {"type": "enabled"}
            if context.get("purpose") == "history_compaction":
                generation["reasoning_effort"] = "low"
            else:
                generation.setdefault("reasoning_effort", "low")
        elif "enable_thinking" in generation:
            generation["enable_thinking"] = False
        elif "thinking" in generation:
            generation["thinking"] = {"type": "disabled"}
    thinking = generation.get("thinking", {}).get("type") == "enabled" if "thinking" in generation else generation.get("enable_thinking", generation.get("chat_template_kwargs", {}).get("enable_thinking", True))
    payload = {
        "model": model,
        "messages": context["messages"],
        **sampling_options(temperature, generation, non_thinking_generation, thinking),
        "max_tokens": context.get("max_output_tokens", max_tokens),
    }
    if seed is not None:
        payload["seed"] = seed
    if model.lower().startswith("deepseek") and thinking:
        payload.pop("temperature")
    if context.get("purpose") in STRUCTURED_PURPOSES:
        payload["response_format"] = {"type": summary_response_mode}
        if summary_response_mode == "json_schema":
            payload["response_format"]["json_schema"] = {"name": context["purpose"], "strict": True, "schema": context["decision_schema"]}
    else:
        payload.update(tool_request(context))
    return payload


def ordered_message(message):
    """统一响应消息字段顺序，只重排字段，不改动供应商内容。"""
    names = ("role", "content", "reasoning_content")
    return {
        **{name: message[name] for name in names if name in message},
        **{key: value for key, value in message.items() if key not in names},
    }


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


def generation_stops(tokenizer, model_config):
    """装配时合并官方EOS标识，普通vLLM与Swift生成共享结束边界。"""
    ids = []
    text_config = getattr(model_config, "text_config", model_config)
    for source in (tokenizer, model_config, text_config):
        value = getattr(source, "eos_token_id", None)
        ids.extend(value if isinstance(value, (list, tuple)) else [value] if value is not None else [])
    ids = list(dict.fromkeys(ids))
    words = [tokenizer.decode([token], skip_special_tokens=False) for token in ids]
    return ids, words


def configure_thinking(settings, thinking=None, effort=None):
    """首次运行前绑定真实模型支持的思考选项，不为本地模型伪造强度。"""
    if thinking not in {None, "on", "off"}:
        raise ValueError("INVALID_ARGUMENT: thinking must be on or off.")
    policy = settings["policy"]
    local = policy.get("kind", "api") == "local"
    glm = str(policy.get("wire_model", policy.get("model", ""))).lower().startswith("glm-5.3")
    if local:
        if effort is not None:
            raise ValueError("UNAVAILABLE: local Qwen supports a thinking switch, not reasoning-effort levels.")
        if thinking is not None:
            settings["context"]["tokenizer"]["chat_template_kwargs"]["enable_thinking"] = thinking == "on"
        return
    options = policy.setdefault("generation_options", {})
    if glm:
        if thinking == "off":
            raise ValueError("UNAVAILABLE: GLM-5.3 requires thinking; choose low, high or max reasoning effort.")
        if thinking is not None:
            options["thinking"] = {"type": "enabled"}
    elif thinking is not None:
        parameter = policy.get("thinking_parameter")
        if parameter not in {"thinking", "enable_thinking"}:
            raise ValueError("UNAVAILABLE: this model has no declared thinking switch.")
        options[parameter] = {"type": "enabled" if thinking == "on" else "disabled"} if parameter == "thinking" else thinking == "on"
    if effort is not None:
        if "reasoning_effort" not in options or effort not in {"low", "high", "max"}:
            raise ValueError("INVALID_ARGUMENT: reasoning-effort is unsupported; use this model's declared levels.")
        options["reasoning_effort"] = effort
    if thinking is not None:
        settings["context"]["tokenizer"]["chat_template_kwargs"]["enable_thinking"] = thinking == "on"


def validate_resume_options(resume, thinking, effort, overrides):
    """恢复沿用冻结的思考、后端和消融设置，拒绝点路径覆盖绕过。"""
    if resume and (thinking is not None or effort is not None or any(any(word in item.partition("=")[0] for word in ("thinking", "reasoning_effort", "ablations", "backend", "policy.vllm")) for item in overrides)):
        raise ValueError("UNAVAILABLE: --resume preserves frozen thinking, backend and ablation settings; omit these overrides.")
