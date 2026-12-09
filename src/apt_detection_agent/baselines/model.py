"""为固定baseline流程和作者框架提供共享模型调用及嵌入接口。"""

import json
import os
import time
import urllib.request
from copy import deepcopy
from importlib import import_module

from apt_detection_agent.models.configuration import history_reasoning_policy


def smolagents_model(policy, builder, record):
    """让作者 smolagents 循环复用项目模型、模板与真实用量，不接管调查流程。"""
    smol = import_module("smolagents.models")

    class ProjectModel(smol.Model):
        """把 smolagents 的原生消息映射为项目统一模型请求。"""

        def __init__(self):
            """初始化作者框架需要的 token 计数字段与历史思考旁路表。"""
            super().__init__()
            self.reasoning = {}
            self.history_reasoning = history_reasoning_policy(getattr(policy, "wire_model", None) or getattr(policy, "model", None))

        @staticmethod
        def reasoning_key(message):
            """用工具调用标识或正文指纹定位同一 assistant 轮次。"""
            calls = message.get("tool_calls") or ()
            identities = tuple(str(call.get("id") or "") for call in calls if isinstance(call, dict))
            return ("calls", identities) if any(identities) else ("content", str(message.get("content") or ""))

        def restore_reasoning(self, messages):
            """把本模型此前产生的思考补回历史 assistant 消息，只补本项目记录过的轮次。"""
            if self.history_reasoning == "ignore":
                return messages
            for message in messages:
                if message.get("role") != "assistant" or message.get("reasoning_content") is not None:
                    continue
                key = self.reasoning_key(message)
                if key in self.reasoning:
                    message["reasoning_content"] = self.reasoning[key]
            return messages

        def __call__(self, messages, stop_sequences=None, grammar=None, tools_to_call_from=None, **kwargs):
            """返回作者框架消息，所有模型角色共享同一冻结供应商配置。"""
            messages = smol.get_clean_message_list(messages, role_conversions=smol.tool_role_conversions, flatten_messages_as_text=True)
            if not any(message.get("role") == "assistant" for message in messages):
                self.reasoning.clear()
            messages = self.restore_reasoning(messages)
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
            if self.history_reasoning != "ignore":
                reasoning = body.get("reasoning_content")
                if reasoning is None:
                    reasoning = body.get("reasoning")
                if reasoning is not None:
                    self.reasoning[self.reasoning_key({"tool_calls": body.get("tool_calls"), "content": body.get("content")})] = reasoning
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


def baseline_embeddings(texts, options, timeout, batch_size=64):
    """使用指定嵌入端点分批编码检索材料，保持输入顺序并累计真实用量。"""
    embeddings, usage = [], {}
    for start in range(0, len(texts), batch_size):
        request = urllib.request.Request(
            options["base_url"].rstrip("/") + "/embeddings",
            data=json.dumps({"model": options["model"], "input": texts[start:start + batch_size]}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ[options["api_key_env"]]},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.load(response)
        embeddings.extend(row["embedding"] for row in sorted(body["data"], key=lambda row: row["index"]))
        for key, value in (body.get("usage") or {}).items():
            if isinstance(value, (int, float)):
                usage[key] = usage.get(key, 0) + value
    return embeddings, usage
