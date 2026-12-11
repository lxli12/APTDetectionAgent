"""统一分词器模板、历史思考转换、训练消息及生成结束边界。"""

import json
import re
from uuid import uuid4
from collections import deque
from copy import deepcopy
from pathlib import Path

from apt_detection_agent.models.messages import response_message

# harmony通道格式模型的官方标识；生成以<|channel|>标头开始，分析通道以<|end|>结束。
HARMONY_MODEL_TYPE = "gpt_oss"
GEMMA_MODEL_TYPES = ("gemma4", "gemma4_unified")
GEMMA_TOOL_START = "<|tool_call>"
GEMMA_TOOL_END = "<tool_call|>"
# 官方 vLLM v0.24.0 工具模板，来源和许可证见第三方声明。
GEMMA_CHAT_TEMPLATE = Path(__file__).with_name("gemma4-vllm.jinja")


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


class GemmaGenerationMetrics(GenerationMetrics):
    """按 Gemma 的通道标记计数，支持工具前重新进入思考通道。"""

    def __init__(self, thinking, tokenizer):
        """当前模板只在启用思考时预开通道，工具内容一律归回答。"""
        super().__init__(thinking, ())
        self.open_id = tokenizer.convert_tokens_to_ids("<|channel>")
        self.close_id = tokenizer.convert_tokens_to_ids("<channel|>")
        self.tool_id = tokenizer.convert_tokens_to_ids(GEMMA_TOOL_START)
        self.in_thought = thinking

    def observe(self, token_ids):
        """通道标记归入思考，工具起始标记归入回答。"""
        self.output_tokens += len(token_ids)
        for token in token_ids:
            if token == self.tool_id:
                self.in_thought = False
            elif token == self.open_id:
                self.in_thought = True
            self.thinking_tokens += int(self.in_thought)
            if token == self.close_id:
                self.in_thought = False


class HarmonyGenerationMetrics:
    """按harmony通道标头统计思考与回答，分析通道内容计入思考。"""

    def __init__(self, analysis_id, end_id, message_id):
        """绑定通道名与分析消息边界；标头未结束时一律按思考累计。"""
        self.analysis_id = analysis_id
        self.end_id = end_id
        self.message_id = message_id
        self.in_header = True
        self.analysis = False
        self.closed = False
        self.output_tokens = 0
        self.thinking_tokens = 0

    def observe(self, token_ids):
        """逐token推进通道状态；分析通道遇<|end|>、其他通道遇标头结束即停止计思考。"""
        for token in token_ids:
            self.output_tokens += 1
            if self.closed:
                continue
            self.thinking_tokens += 1
            if self.in_header:
                if token == self.message_id:
                    self.in_header = False
                    self.closed = not self.analysis
                elif token == self.analysis_id:
                    self.analysis = True
            elif token == self.end_id:
                self.closed = True

    def usage(self):
        """返回与显式结束标记计数器一致的用量字段，非流式时间留空。"""
        return {
            "thinking_tokens": self.thinking_tokens,
            "final_tokens": self.output_tokens - self.thinking_tokens,
            "time_to_first_token_seconds": None,
            "thinking_seconds": None,
            "final_seconds": None,
            "phase_timing_method": "unavailable_nonstream",
        }


def generation_metrics(tokenizer, model_config, thinking):
    """按模型家族装配生成阶段计数器：harmony读通道标头，其余读显式结束标记。"""
    if getattr(model_config, "model_type", None) == HARMONY_MODEL_TYPE:
        names = ("analysis", "<|end|>", "<|message|>")
        return HarmonyGenerationMetrics(*(tokenizer.convert_tokens_to_ids(name) for name in names))
    if getattr(model_config, "model_type", None) in GEMMA_MODEL_TYPES:
        return GemmaGenerationMetrics(thinking, tokenizer)
    return GenerationMetrics(thinking, tokenizer.encode("</think>", add_special_tokens=False), tokenizer.encode("<tool_call>", add_special_tokens=False))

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
            if message.get("reasoning_content") is not None and "thinking" not in message:
                message["thinking"] = message["reasoning_content"]
    return result


def _harmony_tool_name(name, declared):
    """去掉gpt-oss把通道标记混入工具名的后缀，只保留已声明的工具名。"""
    if not isinstance(name, str):
        return name
    base = name.removeprefix("functions.")
    base = re.sub(r"<\|channel\|>(?:analysis|commentary|final)$", "", base).strip()
    return base if base in declared else name


def normalize_harmony_tool_calls(message, tools):
    """规范化gpt-oss返回的工具名，不改变参数和其余消息字段。"""
    calls = message.get("tool_calls") or []
    if not calls:
        return message
    declared = {tool.get("function", {}).get("name") for tool in tools or []}
    normalized = []
    for call in calls:
        call = deepcopy(call)
        function = call.get("function") or {}
        name = function.get("name")
        clean = _harmony_tool_name(name, declared)
        if clean != name:
            function["name"] = clean
            call["function"] = function
        normalized.append(call)
    return {**message, "tool_calls": normalized}


def recover_harmony_tool_call(message, tools, finish_reason):
    """只恢复gpt-oss写在final JSON中的唯一完整工具调用，不接收prose或半截输出。"""
    if finish_reason != "stop":
        return None
    text = (message.get("content") or "").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or set(payload) - {"name", "tool_name", "arguments"}:
        return None
    name = payload.get("name") or payload.get("tool_name")
    arguments = payload.get("arguments")
    declared = {tool.get("function", {}).get("name") for tool in tools or []}
    name = _harmony_tool_name(name, declared)
    if not isinstance(name, str) or name not in declared:
        return None
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    if not isinstance(arguments, dict):
        return None
    return {
        **message,
        "content": "",
        "tool_calls": [{
            "id": f"chatcmpl-tool-{uuid4().hex[:16]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))},
        }],
    }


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
            if wire:
                # vLLM只从请求的reasoning字段派生模板变量reasoning_content；直接传后者会被丢弃。
                message["reasoning"] = reasoning
            else:
                # Qwen模板读reasoning_content，gpt-oss harmony模板读thinking，同时写入。
                message["reasoning_content"] = reasoning
                message["thinking"] = reasoning
                if message.get("tool_calls") and message.get("content"):
                    # gpt-oss模板禁止tool call轮次同时出现content和thinking；保留分析。
                    message["content"] = ""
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
