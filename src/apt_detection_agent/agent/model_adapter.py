"""统一聊天消息、供应商请求、本地模板及训练响应的适配转换。"""

import json


def chat_messages(system, body):
    """按固定角色和字段顺序组织系统协议与当前调查输入。"""
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(body, ensure_ascii=False, separators=(",", ":"))}]


def template_options(options, thinking=None):
    """合并模型模板选项及单次思考设置，计数和生成共享结果。"""
    return {**options, **({"enable_thinking": thinking} if thinking is not None else {})}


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
    if context.get("enable_thinking") is False:
        if "enable_thinking" in payload:
            payload["enable_thinking"] = False
        if "thinking" in payload:
            payload["thinking"] = {"type": "disabled"}
        payload.pop("thinking_budget", None)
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
    """区分思考闭合、完整 JSON 与生成额度截断。"""
    if thinking:
        _, closed, answer = text.partition("</think>")
        if not closed:
            return {"invalid_generation_response": ("thinking_limit" if limit_reached else "thinking_unclosed")}
        text = answer.strip()
    decision = parse_decision(text)
    if "invalid_raw_response" in decision and limit_reached:
        # 生成上限是截断证据；完整对象即便恰好达到上限仍交给 schema 校验。
        if isinstance(text, str) and text.lstrip().startswith("{"):
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                if exc.pos >= len(text.rstrip()) or exc.msg.startswith("Unterminated"):
                    return {"invalid_generation_response": "final_json_limit"}
            # 明确位于正文中间的语法错误仍按格式错误处理，不因触及额度改称截断。
            return decision
        if not isinstance(text, str) or not text.strip():
            return {"invalid_generation_response": "output_limit"}
    return decision


def parse_decision(text):
    """只接受完整 JSON 对象，其余输出保留为格式错误。"""
    try:
        value = json.loads(text)
        if not isinstance(value, dict):
            return {"invalid_raw_response": text}
        return value
    except (json.JSONDecodeError, TypeError):
        return {"invalid_raw_response": text}
