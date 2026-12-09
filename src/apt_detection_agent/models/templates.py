"""统一分词器模板、历史思考转换、训练消息及生成结束边界。"""

import json
from collections import deque
from copy import deepcopy

from apt_detection_agent.models.messages import response_message


class GenerationMetrics:
    """按生成返回的真实token统计思考与回答数量，不估算非流式耗时。"""

    def __init__(self, thinking, closing_ids, tool_start_ids=()):
        """绑定显式及工具隐式结束标记，保留匹配所需的有界尾部。"""
        self.thinking = thinking
        self.closing_ids = tuple(closing_ids)
        self.tool_start_ids = tuple(tool_start_ids)
        self.tail = deque(maxlen=max(len(self.closing_ids), len(self.tool_start_ids)))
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
                tail = tuple(self.tail)
                if self.closing_ids and tail[-len(self.closing_ids):] == self.closing_ids:
                    self.closed = True
                    break
                if self.tool_start_ids and tail[-len(self.tool_start_ids):] == self.tool_start_ids:
                    self.thinking_tokens -= len(self.tool_start_ids)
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


def tool_argument_messages(messages, *, serialized=False):
    """HTTP使用JSON字符串，Transformers使用参数对象，转换均不改动原消息。"""
    result = deepcopy(messages)
    for message in result:
        for call in message.get("tool_calls", []):
            arguments = call["function"]["arguments"]
            if serialized and not isinstance(arguments, str):
                call["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
            elif not serialized and isinstance(arguments, str):
                call["function"]["arguments"] = json.loads(arguments)
    return result


def history_reasoning_messages(messages, policy):
    """按供应商要求保留或剔除历史思考字段，不改变其余消息内容。"""
    if policy != "ignore":
        return messages
    return [{key: value for key, value in message.items() if key != "reasoning_content"} for message in messages]


def template_messages(messages, *, training=False, serialized_arguments=False):
    """按Qwen用户轮次转换思考，HTTP使用字符串参数，模板使用对象参数。"""
    result = tool_argument_messages(messages, serialized=serialized_arguments)
    last_user = max((i for i, m in enumerate(result) if m.get("role") == "user"), default=-1)
    for index, message in enumerate(result):
        if message.get("role") != "assistant":
            continue
        if training:
            message["loss"] = False
        if index < last_user:
            message.pop("reasoning_content", None)
            message.pop("reasoning", None)
            content = message.get("content") or ""
            if isinstance(content, str) and "</think>" in content:
                message["content"] = content.split("</think>")[-1].lstrip("\n")
        else:
            reasoning = message.pop("reasoning", None)
            if message.get("reasoning_content") is None and reasoning is not None:
                message["reasoning_content"] = reasoning
    return result


def local_template_messages(messages, *, serialized_arguments=False, wire=False):
    """转换本地vLLM输入；wire使用API的reasoning字段，否则使用模板的reasoning_content。"""
    result = tool_argument_messages(messages, serialized=serialized_arguments)
    for message in result:
        if message.get("role") != "assistant":
            continue
        reasoning = message.pop("reasoning_content", None)
        reasoning = message.pop("reasoning", None) or reasoning
        content = message.get("content") or ""
        if isinstance(content, str) and "</think>" in content:
            prefix, _, content = content.partition("</think>")
            reasoning = reasoning or prefix.split("<think>")[-1].lstrip("\n")
            message["content"] = content.lstrip("\n")
        if reasoning:
            # vLLM只从请求的reasoning字段派生模板变量reasoning_content；直接传后者会被丢弃。
            message["reasoning" if wire else "reasoning_content"] = reasoning
    return result


def template_options(options, thinking=None):
    """合并模型模板选项及单次思考设置，计数和生成共享结果。"""
    return {**options, **({"enable_thinking": thinking} if thinking is not None else {})}


def render_chat(tokenizer, messages, options, *, tokenize, tools=None, local=True):
    """本地Qwen复用发送转换；云服务计数仅使用相应分词器的官方模板。"""
    return tokenizer.apply_chat_template(
        local_template_messages(messages) if local else tool_argument_messages(messages),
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
        assistant = template_messages([response_message(raw_response["choices"][0]["message"])])[0]
        assistant["role"] = "assistant"
    assistant["loss"] = True
    return [*template_messages(messages, training=True), assistant]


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
