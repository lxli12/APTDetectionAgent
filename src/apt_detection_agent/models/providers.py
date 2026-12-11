"""适配供应商聊天请求、vLLM流式传输及官方用量字段。"""

import json
import sys
import time

from apt_detection_agent.models.configuration import history_reasoning_policy
from apt_detection_agent.models.messages import STRUCTURED_PURPOSES, grammar_schema, tools_for_context
from apt_detection_agent.models.templates import history_reasoning_messages, local_template_messages, template_options, tool_argument_messages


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


def tool_request(context):
    """使用模型原生调用路径，单调用要求由既有接收校验与反馈执行。"""
    tools = tools_for_context(context)
    return {} if tools is None else {"tools": tools, "tool_choice": "auto", "parallel_tool_calls": False}


def sampling_options(temperature, generation, non_thinking_generation, thinking):
    """按实际请求的思考模式选取模型采样参数，不改变统一容量预算。"""
    return {"temperature": temperature, **(generation or {}), **((non_thinking_generation or {}) if not thinking else {})}


def vllm_payload(context, model, temperature, max_tokens, options, seed, stop_token_ids, generation=None, non_thinking_generation=None):
    """把状态视图与实际工具交给vLLM，摘要沿用独立生成额度。"""
    response_format = {}
    if context.get("purpose") in STRUCTURED_PURPOSES:
        schema = grammar_schema(context["decision_schema"])
        response_format = {"response_format": {"type": "json_schema", "json_schema": {"name": context["purpose"], "schema": schema}}}
    return {
        "model": model,
        "messages": local_template_messages(context["messages"], serialized_arguments=True, wire=True),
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
        **tool_request(context),
    }


def receive_vllm_stream(response, progress_interval=None, *, request_started_at=None, tool_start_id=None, argument_guard=None):
    """合并SSE并按客户端到达时间分段，首token等待从发出HTTP请求前起算。"""
    content, reasoning, calls, token_ids = [], [], {}, []
    body = {"choices": [{"message": {"role": "assistant"}, "finish_reason": None}]}
    first = first_content = last_output = None
    completed = False
    inside_tool = False
    started = last_report = time.perf_counter()
    request_started_at = started if request_started_at is None else request_started_at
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
                fragment_ids = choice.get("token_ids") or []
                token_ids.extend(fragment_ids)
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
                if thought or text or delta.get("tool_calls") or fragment_ids:
                    now = time.perf_counter()
                    if progress_interval and sys.stderr.isatty() and now - last_report >= progress_interval:
                        phase = "思考" if thought else "工具参数" if delta.get("tool_calls") else "正文"
                        print(f"\r模型正在生成{phase}｜已用 {now - started:.0f} 秒", end="", file=sys.stderr, flush=True)
                        last_report = now
                        reported = True
                    first = now if first is None else first
                    last_output = now
                    if thought:
                        reasoning.append(thought)
                    if text:
                        content.append(text)
                    if text or delta.get("tool_calls") or tool_start_id is not None and tool_start_id in fragment_ids:
                        first_content = now if first_content is None else first_content
                if choice.get("finish_reason") is not None:
                    body["choices"][0]["finish_reason"] = choice["finish_reason"]
                if choice.get("stop_reason") is not None:
                    body["choices"][0]["stop_reason"] = choice["stop_reason"]
                if argument_guard and fragment_ids:
                    opening, closing, pattern = argument_guard
                    begin = len(token_ids) - len(fragment_ids)
                    for pos in range(begin, len(token_ids)):
                        token = token_ids[pos]
                        if token == opening or token == closing:
                            inside_tool = token == opening
                        elif inside_tool and token == pattern[-1] and tuple(token_ids[pos + 1 - len(pattern):pos + 1]) == pattern:
                            body["choices"][0].update(finish_reason="repetition", stop_reason="argument_repetition")
                            body.setdefault("usage", {})["completion_tokens"] = len(token_ids)
                            completed = True
                            break
                if completed:
                    break
            if completed:
                break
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
        "time_to_first_token_seconds": first - request_started_at if first is not None else None,
        "thinking_seconds": ((first_content or last_output) - first) if reasoning else 0.0,
        "final_seconds": last_output - first_content if first_content is not None else 0.0,
        "phase_timing_method": "client_stream_arrival",
    }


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
            raise ValueError("Filter agent selection requires a model that supports disabling thinking.")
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
        "messages": history_reasoning_messages(tool_argument_messages(context["messages"], serialized=True), history_reasoning_policy(model)),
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
