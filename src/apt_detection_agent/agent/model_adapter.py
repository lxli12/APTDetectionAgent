"""统一聊天消息、供应商请求、本地模板及训练响应的适配转换。"""

import json
import re
import time
from collections import deque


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


def template_options(options, thinking=None):
    """合并模型模板选项及单次思考设置，计数和生成共享结果。"""
    return {**options, **({"enable_thinking": thinking} if thinking is not None else {})}


def vllm_payload(context, model, temperature, max_tokens, options, seed, stop_token_ids):
    """把统一调查消息转换为vLLM请求，每次摘要沿用独立的思考及输出额度。"""
    return {
        "model": model,
        "messages": context["messages"],
        "temperature": temperature,
        "max_tokens": context.get("max_output_tokens", max_tokens),
        "seed": seed,
        "stop_token_ids": stop_token_ids,
        "ignore_eos": False,
        "chat_template_kwargs": template_options(options, context.get("thinking")),
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def receive_vllm_stream(response):
    """合并官方SSE响应并按片段到达时间记录思考耗时，不估算token数量。"""
    content, reasoning = [], []
    body = {"choices": [{"message": {"role": "assistant"}, "finish_reason": None}]}
    first = first_content = last_reasoning = None
    completed = False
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
            delta = choice.get("delta", {})
            thought = delta.get("reasoning") or delta.get("reasoning_content")
            text = delta.get("content")
            if thought or text:
                now = time.perf_counter()
                first = now if first is None else first
                if thought:
                    reasoning.append(thought)
                    last_reasoning = now
                if text:
                    content.append(text)
                    first_content = now if first_content is None else first_content
            if choice.get("finish_reason") is not None:
                body["choices"][0]["finish_reason"] = choice["finish_reason"]
            if choice.get("stop_reason") is not None:
                body["choices"][0]["stop_reason"] = choice["stop_reason"]
    if not completed:
        raise RuntimeError("GENERATION_ERROR: vLLM stream interrupted; no complete response was received.")
    body["choices"][0]["message"].update(content="".join(content))
    if reasoning:
        body["choices"][0]["message"]["reasoning_content"] = "".join(reasoning)
    return body, {
        "thinking_seconds": ((first_content or last_reasoning) - first) if reasoning else 0.0,
        "phase_timing_method": "stream_arrival_excluding_first_token_wait",
    }


def render_chat(tokenizer, messages, options, *, tokenize):
    """将统一消息交给模型官方模板，不自行复制模板正文。"""
    return tokenizer.apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=True, **options)


def training_messages(messages, raw_response):
    """把真实响应转换为训练消息，保留思考和正式回答的边界。"""
    return [*messages, {"role": "assistant", "content": assistant_text(raw_response)}]


def provider_generation(options, parameter, thinking):
    """把统一思考开关转换为供应商声明的参数结构。"""
    generation = dict(options)
    if parameter:
        generation[parameter] = {"type": "enabled" if thinking else "disabled"} if parameter == "thinking" else thinking
    return generation


def chat_payload(context, model, temperature, max_tokens, response_mode, generation, seed=None):
    """把统一上下文转换为 Chat Completion 请求，供应商差异只在此处处理。"""
    generation = dict(generation)
    if context.get("purpose") == "history_compaction":
        if model.lower().startswith("glm-5.3"):
            generation.update(thinking={"type": "enabled"}, reasoning_effort="low")
        elif "enable_thinking" in generation:
            generation["enable_thinking"] = False
        elif "thinking" in generation:
            generation["thinking"] = {"type": "disabled"}
    payload = {
        "model": model,
        "messages": context["messages"],
        "temperature": temperature,
        "max_tokens": context.get("max_output_tokens", max_tokens),
        "response_format": {"type": response_mode},
        **generation,
    }
    if seed is not None:
        payload["seed"] = seed
    if generation.get("thinking") == {"type": "enabled"}:
        payload.pop("temperature")
    if response_mode == "json_schema":
        payload["response_format"]["json_schema"] = {"name": "decision", "strict": True, "schema": context["decision_schema"]}
    return payload


def ordered_message(message):
    """统一响应消息字段顺序，只重排字段，不改动供应商内容。"""
    names = ("role", "content", "reasoning_content")
    return {
        **{name: message[name] for name in names if name in message},
        **{key: value for key, value in message.items() if key not in names},
    }


def assistant_text(raw_response):
    """从真实 API 或本地响应恢复思考及回答，保留正文而不重写决策。"""
    if "choices" in raw_response:
        message = raw_response["choices"][0]["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content")
        if reasoning is not None:
            return "<think>\n" + reasoning + "\n</think>\n\n" + content
    else:
        content = raw_response["text"]
    if "</think>" in content and not content.lstrip().startswith("<think>"):
        return "<think>\n" + content
    return content


def parse_generation(text, *, thinking=False, limit_reached=False):
    """复用一次JSON解析，区分真实额度截断与普通格式错误。"""
    if thinking:
        _, closed, answer = text.partition("</think>")
        if not closed:
            return {"invalid_generation_response": "thinking_limit" if limit_reached else "thinking_unclosed"}
        text = answer.strip()
    decision = parse_decision(text)
    if "invalid_raw_response" in decision and limit_reached:
        if decision.get("incomplete_json"):
            return {"invalid_generation_response": "final_json_limit"}
        if not isinstance(text, str) or not text.strip():
            return {"invalid_generation_response": "output_limit"}
    return decision


def parse_decision(text):
    """解析完整JSON对象，保留解析器给出的具体位置和失败原因。"""
    original = text
    if isinstance(text, str):
        fenced = re.fullmatch(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*", text, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced[1]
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
