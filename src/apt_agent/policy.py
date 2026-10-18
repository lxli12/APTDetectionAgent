"""模型适配：APIClient 请求与响应解析；LocalPolicy 本地生成；参数与身份校验。"""

# 延迟解析类型标注，避免类型声明造成运行时循环依赖。
from __future__ import annotations

# 引入 datetime, timezone，供本模块下面的接口使用。
from datetime import datetime, timezone

# 以路径对象处理资源和产物位置。
from pathlib import Path

# 读写结构化配置和轨迹记录。
import json

# 读取环境变量及执行文件系统原子操作。
import os

# 发送模型 API 请求。
import urllib.request

# 引入 DecisionEnvelope，供本模块下面的接口使用。
from env.schemas import DecisionEnvelope

# 引入 storage 的共享接口，避免在业务分支中重复导入。
from storage import canonical, digest, file_hash

# 通过配置的兼容 API 调用策略，记录响应来源与用量。


# ── 远程模型：配置、传输与响应解析 ──
# 两类策略共用 JSON 解码；非法输出保留为可记录的拒绝依据。
def parse_decision(text):
    # 动作合同由循环统一校验，策略仅负责还原模型输出。
    try:
        # 保留原模型字段，不在策略层修改动作语义。
        return json.loads(text)
    # 解码失败仍进入统一的无效动作反馈路径。
    except (json.JSONDecodeError, TypeError):
        # 原始输出只写入该实验的策略轨迹。
        return {"invalid_raw_response": text}


# 封装策略服务配置、工具合同和调用遥测。
class APIClient:
    # 初始化实例持有的配置和状态。
    def __init__(
        # 参数 self：由调用方传入，供下面逻辑使用。
        self,
        # 参数 base_url：API 服务地址。
        base_url,
        # 参数 model：语言模型。
        model,
        # 参数 snapshot：模型快照版本。
        snapshot,
        # 参数 api_key_env：密钥环境变量名。
        api_key_env,
        # 参数 seed：随机种子。
        seed=0,
        # 参数 temperature：生成采样温度。
        temperature=0.7,
        # 参数 max_tokens：输出令牌上限。
        max_tokens=4096,
        # 参数 response_mode：响应序列化模式。
        response_mode="json_object",
        # 参数 wire_model：请求模型标识。
        wire_model=None,
        # 参数 reported_model：预期响应模型标识。
        reported_model=None,
        # 参数 supports_seed：服务是否支持种子参数。
        supports_seed=False,
        # 参数 generation_options：服务端生成参数。
        generation_options=None,
        # 参数 version_kind：模型版本类型。
        version_kind="provider_snapshot",
        # 参数 request_timeout_seconds：API 超时秒数。
        request_timeout_seconds=180,
        # 参数 version_evidence：版本来源记录。
        version_evidence=None,
    ):
        # 满足以下条件时处理该分支：模型版本类型 不属于 'provider_snapshot'、'rolling_api'。
        if version_kind not in {"provider_snapshot", "rolling_api"}:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unknown provider version kind")
        # 满足以下条件时处理该分支：模型版本类型 等于 'provider_snapshot' 且 不满足（模型快照版本）。
        if version_kind == "provider_snapshot" and not snapshot:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("exact provider model snapshot required")
        # 满足以下条件时处理该分支：模型版本类型 等于 'rolling_api' 且 模型快照版本 不是 空值 或 不满足（请求模型标识） 或 不满足（预期响应模型标识）。
        if version_kind == "rolling_api" and (
            # 取值：模型快照版本 不是 空值 或 不满足（请求模型标识） 或 不满足（预期响应模型标识）。
            snapshot is not None
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            or not wire_model
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            or not reported_model
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError(
                # 取值：'rolling API requires explicit model IDs and a null snapshot'。
                "rolling API requires explicit model IDs and a null snapshot"
            )
        # 满足以下条件时处理该分支：API 超时秒数的类型 不属于 int、float 或 不满足（0 小于 API 超时秒数 不大于 1800）。
        if (
            # 取值：API 超时秒数的类型 不属于 int、float。
            type(request_timeout_seconds) not in (int, float)
            # 继续限定当前结果的迭代或筛选条件：or not 0 < request_timeout_seconds <= 1800。
            or not 0 < request_timeout_seconds <= 1800
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("request timeout must be in (0, 1800] seconds")
        # 将self.版本来源记录设为版本来源记录 或 按字段组织的记录的字典。
        self.version_evidence = dict(version_evidence or {})
        # 将self.模型版本类型设为模型版本类型。
        self.version_kind = version_kind
        # 将self.API 超时秒数设为API 超时秒数。
        self.request_timeout_seconds = request_timeout_seconds
        # 满足以下条件时处理该分支：响应序列化模式 不属于 'json_object'、'json_schema'。
        if response_mode not in ("json_object", "json_schema"):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unsupported response serialization")
        # 将self.API 服务地址、self.语言模型、self.model_snapshot、self.key_env设为base_url.rstrip 的返回值、语言模型、模型快照版本、密钥环境变量名。
        self.base_url, self.model, self.model_snapshot, self.key_env = (
            # 取值：base_url.rstrip 的返回值。
            base_url.rstrip("/"),
            # 取值：语言模型。
            model,
            # 取值：模型快照版本。
            snapshot,
            # 取值：密钥环境变量名。
            api_key_env,
        )
        # 将self.请求模型标识设为请求模型标识 或 模型快照版本。
        self.wire_model = wire_model or snapshot
        # 将self.预期响应模型标识设为预期响应模型标识 或 模型快照版本。
        self.reported_model = reported_model or snapshot
        # 将self.服务是否支持种子参数设为服务是否支持种子参数。
        self.supports_seed = supports_seed
        # 将self.服务端生成参数设为服务端生成参数 或 按字段组织的记录的字典。
        self.generation_options = dict(generation_options or {})
        # 将允许的取值或字段设为'enable_thinking'、'thinking_budget'、'thinking'、'reasoning_effort'、'top_p'。
        allowed = {
            # 取值：'enable_thinking'。
            "enable_thinking",
            # 取值：'thinking_budget'。
            "thinking_budget",
            # 取值：'thinking'。
            "thinking",
            # 取值：'reasoning_effort'。
            "reasoning_effort",
            # 取值：'top_p'。
            "top_p",
        }
        # 满足以下条件时处理该分支：self.服务端生成参数的去重集合 减去 允许的取值或字段。
        if set(self.generation_options) - allowed:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unsupported provider generation option")
        # 满足以下条件时处理该分支：'enable_thinking' 属于 self.服务端生成参数 且 self.服务端生成参数['enable_thinking']的类型 不是 bool。
        if (
            # 取值：'enable_thinking' 属于 self.服务端生成参数。
            "enable_thinking" in self.generation_options
            # 继续限定当前结果的迭代或筛选条件：and type(self.generation_options["enable_thinking"]) is not bool。
            and type(self.generation_options["enable_thinking"]) is not bool
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("enable_thinking must be boolean")
        # 满足以下条件时处理该分支：'thinking' 属于 self.服务端生成参数 且 self.服务端生成参数['thinking'] 不属于 按字段组织的记录、按字段组织的记录。
        if "thinking" in self.generation_options and self.generation_options[
            # 取值：'thinking'。
            "thinking"
            # 字段 type：记录 'enabled'。
        ] not in ({"type": "enabled"}, {"type": "disabled"}):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("thinking must declare enabled or disabled")
        # 满足以下条件时处理该分支：'reasoning_effort' 属于 self.服务端生成参数 且 self.服务端生成参数['reasoning_effort'] 不属于 'low'、'high'、'max'。
        if "reasoning_effort" in self.generation_options and self.generation_options[
            # 取值：'reasoning_effort'。
            "reasoning_effort"
            # 取值：'low'、'high'、'max'。
        ] not in {"low", "high", "max"}:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("unsupported reasoning effort")
        # 满足以下条件时处理该分支：'top_p' 属于 self.服务端生成参数 且 不满足（0 小于 self.服务端生成参数['top_p'] 不大于 1）。
        if (
            # 取值：'top_p' 属于 self.服务端生成参数。
            "top_p" in self.generation_options
            # 继续限定当前结果的迭代或筛选条件：and not 0 < self.generation_options["top_p"] <= 1。
            and not 0 < self.generation_options["top_p"] <= 1
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("top_p must be in (0, 1]")
        # 按下面的完整表达式计算或检查该状态。
        if "thinking_budget" in self.generation_options and (
            # 取值：self.服务端生成参数['thinking_budget']的类型 不是 int。
            type(self.generation_options["thinking_budget"]) is not int
            # 继续限定当前结果的迭代或筛选条件：or self.generation_options["thinking_budget"] <= 0。
            or self.generation_options["thinking_budget"] <= 0
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("thinking_budget must be a positive integer")
        # 将self.随机种子、self.生成采样温度、self.输出令牌上限、self.响应序列化模式设为随机种子、生成采样温度、输出令牌上限、响应序列化模式。
        self.seed, self.temperature, self.max_tokens, self.response_mode = (
            # 取值：随机种子。
            seed,
            # 取值：生成采样温度。
            temperature,
            # 取值：输出令牌上限。
            max_tokens,
            # 取值：响应序列化模式。
            response_mode,
        )
        # 将self.实际策略内容身份设为按字段组织的记录的内容指纹。
        self.policy_hash = digest(
            {
                # 字段 model：记录 语言模型。
                "model": model,
                # 字段 snapshot：记录 模型快照版本。
                "snapshot": snapshot,
                # 字段 version_kind：记录 模型版本类型。
                "version_kind": version_kind,
                # 字段 version_evidence：记录 self.版本来源记录。
                "version_evidence": self.version_evidence,
                # 字段 request_timeout_seconds：记录 API 超时秒数。
                "request_timeout_seconds": request_timeout_seconds,
                # 字段 temperature：记录 生成采样温度。
                "temperature": temperature,
                # 字段 max_tokens：记录 输出令牌上限。
                "max_tokens": max_tokens,
                # 字段 response_mode：记录 响应序列化模式。
                "response_mode": response_mode,
                # 字段 wire_model：记录 self.请求模型标识。
                "wire_model": self.wire_model,
                # 字段 reported_model：记录 self.预期响应模型标识。
                "reported_model": self.reported_model,
                # 字段 supports_seed：记录 服务是否支持种子参数。
                "supports_seed": supports_seed,
                # 字段 seed：记录 条件成立时取 随机种子，否则取 空值。
                "seed": seed if supports_seed else None,
                # 字段 generation_options：记录 self.服务端生成参数。
                "generation_options": self.generation_options,
                # 字段 base_url：记录 self.API 服务地址。
                "base_url": self.base_url,
            }
        )
        # 将self.最近响应元数据设为空值。
        self.last_response = None

    # 远程调用按请求构造、HTTP 传输和响应解析顺序执行。
    def act(self, context, tools):
        # 构造消息和生成参数；凭据仅存在于发送请求头。
        payload, request = self._build_request(context)
        # 将请求发起时间设为datetime.now(timezone.utc).isoformat 的返回值。
        request_started_at_utc = datetime.now(timezone.utc).isoformat()
        # 在受控作用域中使用urllib.request.urlopen(request, timeout=self.request_timeout_seconds)。
        with urllib.request.urlopen(
            # 参数 timeout：使用 self.API 超时秒数。
            request,
            # 采用实例配置的请求超时时间。
            timeout=self.request_timeout_seconds,
            # 取值：策略或服务响应。
        ) as response:
            # 将待序列化内容设为json.load 的返回值。
            body = json.load(response)
        # 服务端身份、结束原因与用量统一进入响应记录。
        return self._parse_response(body, payload, request_started_at_utc)

    # 将实验配置与本轮上下文转换为 API 请求。
    def _build_request(self, context):
        # 每轮只使用本次上下文与已解析的生成设置。
        payload = {
            # 字段 model：记录 self.请求模型标识。
            "model": self.wire_model,
            # 字段 messages：记录 当前策略上下文['messages']。
            "messages": context["messages"],
            # 字段 temperature：记录 self.生成采样温度。
            "temperature": self.temperature,
            # 字段 max_tokens：记录 self.输出令牌上限。
            "max_tokens": self.max_tokens,
            # 字段 response_format：记录 按字段组织的记录。
            "response_format": {"type": self.response_mode},
        }
        # 满足以下条件时处理该分支：self.服务是否支持种子参数。
        if self.supports_seed:
            # 将请求或轨迹载荷['seed']设为self.随机种子。
            payload["seed"] = self.seed
        # 合并当前状态；目标为 请求或轨迹载荷。
        payload.update(self.generation_options)
        # 满足以下条件时处理该分支：self.服务端生成参数中键'thinking'的值或默认值 等于 按字段组织的记录。
        if self.generation_options.get("thinking") == {"type": "enabled"}:
            # 移除所选项；目标为 请求或轨迹载荷。
            payload.pop("temperature")
        # 满足以下条件时处理该分支：self.响应序列化模式 等于 'json_schema'。
        if self.response_mode == "json_schema":
            # 将请求或轨迹载荷['response_format']['json_schema']设为按字段组织的记录。
            payload["response_format"]["json_schema"] = {
                # 字段 name：记录 'decision'。
                "name": "decision",
                # 字段 strict：记录 真。
                "strict": True,
                # 字段 schema：记录 DecisionEnvelope.model_json_schema 的返回值。
                "schema": DecisionEnvelope.model_json_schema(),
            }
        # 将HTTP 请求设为urllib.request.Request 的返回值。
        request = urllib.request.Request(
            # 取值：self.API 服务地址 加上 '/chat/completions'。
            self.base_url + "/chat/completions",
            # 参数 data：使用 canonical(payload).encode 的返回值。
            data=canonical(payload).encode(),
            # 参数 headers：使用 按字段组织的记录。
            headers={
                # 字段 Authorization：记录 'Bearer ' 加上 os.environ[self.key_env]。
                "Authorization": "Bearer " + os.environ[self.key_env],
                # 字段 Content-Type：记录 'application/json'。
                "Content-Type": "application/json",
            },
        )
        # 返回请求身份所需的参数及实际网络请求。
        return payload, request

    # 保留供应商元数据并将有效结束的文本转换为动作提议。
    def _parse_response(self, body, payload, request_started_at_utc):
        # 实际 token 消耗采用服务端回执。
        usage = body.get("usage", {})
        # 将返回的决策文本设为待序列化内容['choices'][0]['message']['content']。
        text = body["choices"][0]["message"]["content"]
        # 将self.最近响应元数据设为按字段组织的记录。
        self.last_response = {
            # 字段 request_started_at_utc：记录 请求发起时间。
            "request_started_at_utc": request_started_at_utc,
            # 字段 provider_created_at：记录 待序列化内容中键'created'的值或默认值。
            "provider_created_at": body.get("created"),
            # 字段 generation_config：记录 按以下迭代与筛选条件收集的结果。
            "generation_config": {
                # 取值：k。
                k: v
                # 逐项遍历下面的集合，保持结果与来源记录对齐。
                for k, v in payload.items()
                # 继续限定当前分支或筛选项，条件以本行表达式为准。
                if k not in {"messages", "tools"}
            },
            # 字段 observed_at_utc：记录 datetime.now(timezone.utc).isoformat 的返回值。
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            # 字段 version_kind：记录 self.模型版本类型。
            "version_kind": self.version_kind,
            # 字段 version_evidence：记录 self.版本来源记录。
            "version_evidence": self.version_evidence,
            # 字段 system_fingerprint：记录 待序列化内容中键'system_fingerprint'的值或默认值。
            "system_fingerprint": body.get("system_fingerprint"),
            # 字段 request_hash：记录 请求或轨迹载荷的内容指纹。
            "request_hash": digest(payload),
            # 字段 raw_response_hash：记录 待序列化内容的内容指纹。
            "raw_response_hash": digest(body),
            # 字段 provider_response_id：记录 待序列化内容中键'id'的值或默认值。
            "provider_response_id": body.get("id"),
            # 字段 reported_model：记录 待序列化内容中键'model'的值或默认值。
            "reported_model": body.get("model"),
            # 字段 snapshot：记录 self.model_snapshot。
            "snapshot": self.model_snapshot,
            # 字段 wire_model：记录 self.请求模型标识。
            "wire_model": self.wire_model,
            # 字段 seed_requested：记录 条件成立时取 self.随机种子，否则取 空值。
            "seed_requested": self.seed if self.supports_seed else None,
            # 字段 finish_reason：记录 待序列化内容['choices'][0]中键'finish_reason'的值或默认值。
            "finish_reason": body["choices"][0].get("finish_reason"),
            # 字段 generation_options：记录 self.服务端生成参数。
            "generation_options": self.generation_options,
        }
        # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
        # 使用统一 JSON 解码路径保留原模型动作。
        decision = parse_decision(text)
        # 满足以下条件时处理该分支：待序列化内容中键'model'的值或默认值 不同于 self.预期响应模型标识。
        if body.get("model") != self.reported_model:
            # 将结构化决策设为按字段组织的记录。
            decision = {
                # 字段 invalid_provider_model：记录 待序列化内容中键'model'的值或默认值。
                "invalid_provider_model": body.get("model"),
                # 字段 expected_model：记录 self.预期响应模型标识。
                "expected_model": self.reported_model,
            }
        # 满足以下条件时处理该分支：待序列化内容['choices'][0]中键'finish_reason'的值或默认值 等于 'length'。
        elif body["choices"][0].get("finish_reason") == "length":
            # 将结构化决策设为按字段组织的记录。
            decision = {"invalid_truncated_response": True}
        # 满足以下条件时处理该分支：待序列化内容['choices'][0]中键'finish_reason'的值或默认值 不同于 'stop'。
        elif body["choices"][0].get("finish_reason") != "stop":
            # 将结构化决策设为按字段组织的记录。
            decision = {
                # 字段 invalid_finish_reason：记录 待序列化内容['choices'][0]中键'finish_reason'的值或默认值。
                "invalid_finish_reason": body["choices"][0].get("finish_reason")
            }
        # 返回按字段组织的记录。
        return {
            # 字段 decision：记录 结构化决策。
            "decision": decision,
            # 字段 provider_metadata：记录 self.最近响应元数据。
            "provider_metadata": self.last_response,
            # 字段 usage：记录 按字段组织的记录。
            "usage": {
                # 字段 input_tokens：记录 调用用量中键'prompt_tokens'的值或默认值。
                "input_tokens": usage.get("prompt_tokens", 0),
                # 字段 output_tokens：记录 调用用量中键'completion_tokens'的值或默认值。
                "output_tokens": usage.get("completion_tokens", 0),
                # 字段 cached_input_tokens：记录 调用用量中键'prompt_tokens_details'的值或默认值中键'cached_tokens'的值或默认值。
                "cached_input_tokens": usage.get("prompt_tokens_details", {}).get(
                    # 取值：'cached_tokens'。
                    "cached_tokens",
                    # 兼容服务商使用另一字段报告缓存命中令牌。
                    usage.get("prompt_cache_hit_tokens", 0),
                ),
            },
        }


# 加载冻结本地策略权重并生成可追溯的结构化决策。


# ── 本地模型：随机状态、生成与输出解析 ──
# 封装本地语言模型推理与可恢复随机状态。
class LocalPolicy:
    # 初始化实例持有的配置和状态。
    def __init__(
        # 参数 self：由调用方传入，供下面逻辑使用。
        self,
        # 参数 model：语言模型。
        model,
        # 参数 tokenizer：分词器。
        tokenizer,
        # 参数 policy_hash：实际策略内容身份。
        policy_hash,
        # 参数 seed：随机种子。
        seed=0,
        # 参数 max_new_tokens：新增令牌上限。
        max_new_tokens=4096,
        # 参数 temperature：生成采样温度。
        temperature=0.7,
    ):
        # 将self.语言模型、self.分词器、self.实际策略内容身份设为语言模型、分词器、实际策略内容身份。
        self.model, self.tokenizer, self.policy_hash = model, tokenizer, policy_hash
        # 将self.随机种子、self.新增令牌上限、self.生成采样温度设为随机种子、新增令牌上限、生成采样温度。
        self.seed, self.max_new_tokens, self.temperature = (
            # 取值：随机种子。
            seed,
            # 取值：新增令牌上限。
            max_new_tokens,
            # 取值：生成采样温度。
            temperature,
        )
        # 将self.调用轨迹设为空列表。
        self.calls = []

    # 按策略配置种子重置随机状态、调用记录与设备峰值计数。
    def reset(self, task):
        # 按需加载 torch，未使用该后端时无需初始化重依赖。
        import torch

        # 设置张量采样种子；目标为 torch。
        torch.manual_seed(self.seed)
        # 将self.调用轨迹设为空列表。
        self.calls = []
        # 满足以下条件时处理该分支：self.语言模型 不是 空值 且 self.语言模型.device.type 等于 'cuda'。
        if self.model is not None and self.model.device.type == "cuda":
            # 调用 torch.cuda.reset_peak_memory_stats；目标为 torch.cuda。
            torch.cuda.reset_peak_memory_stats(self.model.device)

    # 保存策略推理所需的随机状态。
    def snapshot(self):
        # 按需加载 torch，未使用该后端时无需初始化重依赖。
        import torch

        # 返回按字段组织的记录。
        return {
            # 字段 cpu_rng：记录 torch.get_rng_state().tolist 的返回值。
            "cpu_rng": torch.get_rng_state().tolist(),
            # 字段 cuda_rng：记录 条件成立时取 按以下迭代与筛选条件收集的结果，否则取 空列表。
            "cuda_rng": (
                # 取值：按以下迭代与筛选条件收集的结果。
                [s.tolist() for s in torch.cuda.get_rng_state_all()]
                # 继续限定当前结果的迭代或筛选条件：if torch.cuda.is_available()。
                if torch.cuda.is_available()
                # 取值：空列表。
                else []
            ),
        }

    # 恢复快照中的策略随机状态。
    def restore(self, state, spans):
        # 按需加载 torch，未使用该后端时无需初始化重依赖。
        import torch

        # 调用 torch.set_rng_state；目标为 torch。
        torch.set_rng_state(torch.tensor(state["cpu_rng"], dtype=torch.uint8))
        # 满足以下条件时处理该分支：state['cuda_rng']。
        if state["cuda_rng"]:
            # 调用 torch.cuda.set_rng_state_all；目标为 torch.cuda。
            torch.cuda.set_rng_state_all(
                # 参数 dtype：使用 torch.uint8。
                [torch.tensor(s, dtype=torch.uint8) for s in state["cuda_rng"]]
            )
        # 将self.调用轨迹设为按以下迭代与筛选条件收集的结果。
        self.calls = [
            # 取值：s['payload']['token_trace']。
            s["payload"]["token_trace"]
            # 继续限定当前结果的迭代或筛选条件：for s in spans。
            for s in spans
            # 继续限定当前结果的迭代或筛选条件：if s["kind"] == "llm" and s["payload"].get("token_trace")。
            if s["kind"] == "llm" and s["payload"].get("token_trace")
        ]

    # 序列化上下文并生成决策与令牌级训练信息。
    def act(self, context, tools):
        # 按需加载 torch，未使用该后端时无需初始化重依赖。
        import torch

        # 将序列化对话前缀设为self.tokenizer.apply_chat_template 的返回值。
        prompt = self.tokenizer.apply_chat_template(
            # 取值：当前策略上下文['messages']。
            context["messages"],
            # 参数 tokenize：使用 假。
            tokenize=False,
            # 参数 add_generation_prompt：使用 真。
            add_generation_prompt=True,
            # 参数 enable_thinking：使用 假。
            enable_thinking=False,
        )
        # 将模型输入张量设为self.tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to 的返回值。
        inputs = self.tokenizer(
            # 参数 return_tensors：使用 'pt'。
            prompt,
            # 分词结果直接转为 PyTorch 张量。
            return_tensors="pt",
            # 对话模板已提供特殊令牌，不重复添加。
            add_special_tokens=False,
            # 取值：self.语言模型.device。
        ).to(self.model.device)
        # 调用 self.model.eval；目标为 self.语言模型。
        self.model.eval()
        # 将GPU 计时起点设为空值。
        gpu_start = gpu_end = None
        # 满足以下条件时处理该分支：self.语言模型.device.type 等于 'cuda'。
        if self.model.device.type == "cuda":
            # 在受控作用域中使用torch.cuda.device(self.model.device)。
            with torch.cuda.device(self.model.device):
                # 将GPU 计时起点设为torch.cuda.Event 的返回值。
                gpu_start = torch.cuda.Event(enable_timing=True)
                # 将GPU 计时终点设为torch.cuda.Event 的返回值。
                gpu_end = torch.cuda.Event(enable_timing=True)
                # 记录 GPU 计时点；目标为 GPU 计时起点。
                gpu_start.record()
        # 在无梯度推理模式生成输出并保留采样信息。
        with torch.no_grad():
            # 将模型生成结果设为self.model.generate 的返回值。
            generated = self.model.generate(
                # 参数 None：使用 模型输入张量。
                **inputs,
                # 参数 max_new_tokens：新增令牌上限。
                max_new_tokens=self.max_new_tokens,
                # 参数 do_sample：使用 真。
                do_sample=True,
                # 参数 temperature：生成采样温度。
                temperature=self.temperature,
                # 参数 top_k：使用 0。
                top_k=0,
                # 参数 top_p：使用 1.0。
                top_p=1.0,
                # 参数 repetition_penalty：使用 1.0。
                repetition_penalty=1.0,
                # 参数 return_dict_in_generate：使用 真。
                return_dict_in_generate=True,
                # 参数 output_scores：使用 真。
                output_scores=True,
                # 参数 pad_token_id：使用 self.分词器.eos_token_id。
                pad_token_id=self.tokenizer.eos_token_id,
            )
            # 将输入前缀令牌数设为模型输入张量.input_ids.shape[1]。
            prefix = inputs.input_ids.shape[1]
            # 将生成令牌序列设为模型生成结果.sequences[0、prefix:]。
            tokens = generated.sequences[0, prefix:]
            # 行为策略的对数概率使用生成时的相同温度；训练重算概率时
            # 也采用该温度，避免概率比包含温度变化。
            old = torch.stack(
                [
                    # 参数 dim：使用 -1。
                    torch.log_softmax(s[0], dim=-1)[token]
                    # 继续限定当前结果的迭代或筛选条件：for s, token in zip(generated.scores, tokens)。
                    for s, token in zip(generated.scores, tokens)
                ]
            )
        # 将本次生成的 GPU 记录设为按字段组织的记录。
        gpu_usage = {}
        # 满足以下条件时处理该分支：GPU 计时起点 不是 空值。
        if gpu_start is not None:
            # 在受控作用域中使用torch.cuda.device(self.model.device)。
            with torch.cuda.device(self.model.device):
                # 记录 GPU 计时点；目标为 GPU 计时终点。
                gpu_end.record()
                # 等待计时点完成以读取实际耗时；目标为 GPU 计时终点。
                gpu_end.synchronize()
                # 将本次生成的 GPU 记录设为按字段组织的记录。
                gpu_usage = {
                    # 字段 gpu_seconds：记录 gpu_start.elapsed_time 的返回值 除以 1000。
                    "gpu_seconds": gpu_start.elapsed_time(gpu_end) / 1000,
                    # 字段 peak_gpu_allocated_bytes：记录 torch.cuda.max_memory_allocated 的返回值。
                    "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(
                        # 取值：self.语言模型.device。
                        self.model.device
                    ),
                    # 字段 peak_gpu_reserved_bytes：记录 torch.cuda.max_memory_reserved 的返回值。
                    "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(
                        # 取值：self.语言模型.device。
                        self.model.device
                    ),
                    # 按下面的完整表达式计算或检查该状态。
                    "gpu_measurement_status": "CUDA event elapsed generation interval for this policy stream; allocator peaks since run reset, not device utilization",
                }
        # 将返回的决策文本设为self.tokenizer.decode 的返回值。
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        # 将record设为按字段组织的记录。
        record = {
            # 字段 input_ids：记录 inputs.input_ids[0].tolist 的返回值。
            "input_ids": inputs.input_ids[0].tolist(),
            # 字段 output_ids：记录 tokens.tolist 的返回值。
            "output_ids": tokens.tolist(),
            # 字段 old_logprobs：记录 old.cpu().tolist 的返回值。
            "old_logprobs": old.cpu().tolist(),
            # 字段 temperature：记录 self.生成采样温度。
            "temperature": self.temperature,
            # 字段 policy_hash：记录 self.实际策略内容身份。
            "policy_hash": self.policy_hash,
        }
        # 追加当前记录；目标为 self.调用轨迹。
        self.calls.append(record)
        # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
        # 使用统一 JSON 解码路径保留原模型动作。
        decision = parse_decision(text)
        # 返回按字段组织的记录。
        return {
            # 字段 decision：记录 结构化决策。
            "decision": decision,
            # 字段 token_trace：记录 record。
            "token_trace": record,
            # 字段 usage：记录 按字段组织的记录。
            "usage": {
                # 字段 input_tokens：记录 输入前缀令牌数。
                "input_tokens": prefix,
                # 字段 output_tokens：记录 生成令牌序列的数量。
                "output_tokens": len(tokens),
                # 字段 cached_input_tokens：记录 0。
                "cached_input_tokens": 0,
                # 取值：本次生成的 GPU 记录。
                **gpu_usage,
            },
        }


# ── 本地权重和分词器装配 ──
# 校验本地模型与适配器指纹后创建推理策略。
def load_local_policy(config):
    """只加载本地模型资源，并记录基础权重与适配器的内容身份。"""
    # 按需加载 torch，未使用该后端时无需初始化重依赖。
    import torch

    # 引入 AutoModelForCausalLM, AutoTokenizer，供本模块下面的接口使用。
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 将本地基础模型目录设为Path(config['base_model_path']).resolve 的返回值。
    base = Path(config["base_model_path"]).resolve()

    # 计算推理模型文件集合的内容身份。
    def fingerprint(root):
        # 将资源文件清单设为按以下迭代与筛选条件收集的结果的有序结果。
        files = sorted(
            # 取值：p。
            p
            # 继续限定当前结果的迭代或筛选条件：for p in root.rglob("*")。
            for p in root.rglob("*")
            # 继续限定当前结果的迭代或筛选条件：if p.is_file()。
            if p.is_file()
            # 继续限定当前结果的迭代或筛选条件：and p.suffix。
            and p.suffix
            # 取值：'.json'、'.safetensors'、'.bin'、'.model'、'.txt'、'.jinja'。
            in {".json", ".safetensors", ".bin", ".model", ".txt", ".jinja"}
        )
        # 满足以下条件时处理该分支：不满足（以下条件至少一项成立）。
        if not any(p.suffix in {".safetensors", ".bin"} for p in files):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("local model weights missing")
        # 返回按以下迭代与筛选条件收集的结果的内容指纹。
        return digest({str(p.relative_to(root)): file_hash(p) for p in files})

    # 将基础模型文件指纹设为fingerprint 的返回值。
    base_hash = fingerprint(base)
    # 满足以下条件时处理该分支：有效实验配置中键'base_model_hash'的值或默认值 且 有效实验配置['base_model_hash'] 不同于 基础模型文件指纹。
    if config.get("base_model_hash") and config["base_model_hash"] != base_hash:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("base model content changed")
    # 将分词器设为AutoTokenizer.from_pretrained 的返回值。
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    # 按下面的完整表达式计算或检查该状态。
    model = AutoModelForCausalLM.from_pretrained(
        # 取值：本地基础模型目录。
        base,
        # 参数 torch_dtype：使用 getattr 的返回值。
        torch_dtype=getattr(torch, config.get("dtype", "bfloat16")),
        # 参数 local_files_only：使用 真。
        local_files_only=True,
        # 取值：有效实验配置中键'device'的值或默认值。
    ).to(config.get("device", "cuda"))
    # 将适配器文件指纹设为空值。
    adapter_hash = None
    # 满足以下条件时处理该分支：有效实验配置中键'adapter_path'的值或默认值。
    if config.get("adapter_path"):
        # 引入 PeftModel，供本模块下面的接口使用。
        from peft import PeftModel

        # 将适配器设为Path(config['adapter_path']).resolve 的返回值。
        adapter = Path(config["adapter_path"]).resolve()
        # 将适配器文件指纹设为fingerprint 的返回值。
        adapter_hash = fingerprint(adapter)
        # 将语言模型设为PeftModel.from_pretrained 的返回值。
        model = PeftModel.from_pretrained(
            # 参数 is_trainable：使用 假。
            model,
            # 所选适配器权重所在目录。
            adapter,
            # 加载的适配器只用于推理，不开启参数训练。
            is_trainable=False,
            # 只读取已准备的本地资源，不触发下载。
            local_files_only=True,
        )
    # 将实际策略内容身份设为按字段组织的记录的内容指纹。
    policy_hash = digest({"base": base_hash, "adapter": adapter_hash})
    # 满足以下条件时处理该分支：有效实验配置中键'policy_hash'的值或默认值 且 有效实验配置['policy_hash'] 不同于 实际策略内容身份。
    if config.get("policy_hash") and config["policy_hash"] != policy_hash:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("inference policy differs from frozen policy")
    # 将策略模型设为LocalPolicy 的返回值。
    policy = LocalPolicy(
        # 取值：model.eval 的返回值。
        model.eval(),
        # 取值：分词器。
        tokenizer,
        # 取值：实际策略内容身份。
        policy_hash,
        # 参数 seed：随机种子。
        seed=config.get("seed", 0),
        # 参数 max_new_tokens：新增令牌上限。
        max_new_tokens=config.get("max_new_tokens", 4096),
        # 参数 temperature：生成采样温度。
        temperature=config.get("temperature", 0.7),
    )
    # 返回策略模型、分词器。
    return policy, tokenizer
