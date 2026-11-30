"""模型适配：APIClient 请求与响应解析；LocalPolicy 本地生成；参数与身份校验。"""

from __future__ import annotations

import json
import os
import logging
import time
import ssl
import urllib.request
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError

import torch
from peft import PeftModel

from apt_detection_agent.agent.model_adapter import chat_payload, ordered_message, parse_generation, render_chat, template_options
from apt_detection_agent.utils.configuration import SEED, agent_defaults
from apt_detection_agent.utils.runtime import release_gpu_cache
from apt_detection_agent.utils.storage import local_policy_reference

logger = logging.getLogger("apt_detection_agent.policy")
RETRY_HTTP_STATUSES = frozenset({408, 500, 502, 503, 504})
RETRY_BUSINESS_CODES = frozenset({"1302", "1305"})


@dataclass(frozen=True)
class ModelResponse:
    """适配器已解析的跨组件响应；业务校验由 Validator 执行。"""

    decision: dict
    raw_response: Any = None
    usage: dict = field(default_factory=dict)
    provider_metadata: dict = field(default_factory=dict)
    token_trace: dict | None = None


class Model(Protocol):
    """统一远程 API 和本地策略的生成及恢复接口。"""

    policy_ref: dict | str

    last_raw_response: Any

    def act(self, context: dict) -> ModelResponse:
        """根据当前上下文生成结构化决策响应。"""
        ...

    def reset(self, task) -> None:
        """重置一次调查的策略状态。"""
        ...

    def snapshot(self) -> dict | None:
        """导出继续采样所需状态。"""
        ...

    def restore(self, state: dict | None, events: list[dict]) -> None:
        """恢复随机状态并接入已提交调用记录。"""
        ...

    def close(self) -> None:
        """释放策略持有的外部资源。"""
        ...


class StatelessPolicy:
    """无采样状态的模型实现；恢复时明确拒绝非空状态。"""

    last_raw_response = None

    def reset(self, task):
        """清空上一响应，无需恢复采样状态。"""
        self.last_raw_response = None

    def snapshot(self):
        """无状态策略不产生随机状态快照。"""
        return None

    def restore(self, state, events):
        """无状态策略只接受空采样快照。"""
        if state is not None:
            raise ValueError("stateless policy received sampling state")

    def close(self):
        """无常驻模型资源需要释放。"""
        pass


class APIClient(StatelessPolicy):
    """按冻结模型身份与生成参数调用聊天 API，并保留服务返回证据。"""

    def __init__(
        self,
        base_url,
        model,
        snapshot,
        api_key_env,
        temperature=None,
        max_tokens=None,
        response_mode="json_object",
        wire_model=None,
        reported_model=None,
        supports_seed=False,
        generation_options=None,
        version_kind="provider_snapshot",
        request_timeout_seconds=None,
        request_timeout_limit_seconds=None,
        retry_limit=None,
        retry_initial_delay_seconds=None,
        retry_max_delay_seconds=None,
        retry_backoff_factor=None,
        version_evidence=None,
    ):
        """核对模型版本方式、生成选项与请求限制，固定策略身份。"""
        defaults = agent_defaults()["generation"]
        network = agent_defaults()["api"]
        request_timeout_seconds = network["request_timeout_seconds"] if request_timeout_seconds is None else request_timeout_seconds
        request_timeout_limit_seconds = (
            network["request_timeout_limit_seconds"] if request_timeout_limit_seconds is None else request_timeout_limit_seconds
        )
        self.retry_limit = network["retry_limit"] if retry_limit is None else retry_limit
        self.retry_initial_delay_seconds = (
            network["retry_initial_delay_seconds"] if retry_initial_delay_seconds is None else retry_initial_delay_seconds
        )
        self.retry_max_delay_seconds = network["retry_max_delay_seconds"] if retry_max_delay_seconds is None else retry_max_delay_seconds
        self.retry_backoff_factor = network["retry_backoff_factor"] if retry_backoff_factor is None else retry_backoff_factor
        if (
            self.retry_limit < 0
            or self.retry_initial_delay_seconds < 0
            or self.retry_max_delay_seconds < self.retry_initial_delay_seconds
            or self.retry_backoff_factor < 1
        ):
            raise ValueError("invalid API retry configuration")
        temperature = defaults["temperature"] if temperature is None else temperature
        max_tokens = agent_defaults()["context"]["max_output_tokens"] if max_tokens is None else max_tokens
        if version_kind not in {"provider_snapshot", "rolling_api"}:
            raise ValueError("unknown provider version kind")
        if version_kind == "provider_snapshot" and not snapshot:
            raise ValueError("exact provider model snapshot required")
        if version_kind == "rolling_api" and (snapshot is not None or not wire_model or not reported_model):
            raise ValueError("rolling API requires explicit model IDs and a null snapshot")
        if type(request_timeout_seconds) not in (int, float) or not 0 < request_timeout_seconds <= request_timeout_limit_seconds:
            raise ValueError(f"request timeout must be in (0, {request_timeout_limit_seconds}] seconds")
        self.version_evidence = dict(version_evidence or {})
        self.version_kind = version_kind
        self.request_timeout_seconds = request_timeout_seconds
        if response_mode not in ("json_object", "json_schema"):
            raise ValueError("unsupported response serialization")
        self.base_url, self.model, self.model_snapshot, self.key_env = (base_url.rstrip("/"), model, snapshot, api_key_env)
        self.wire_model = wire_model or snapshot
        self.reported_model = reported_model or snapshot
        self.supports_seed = supports_seed
        self.generation_options = dict(generation_options or {})
        allowed = {"enable_thinking", "thinking_budget", "thinking", "reasoning_effort", "top_p"}
        if set(self.generation_options) - allowed:
            raise ValueError("unsupported provider generation option")
        if "enable_thinking" in self.generation_options and type(self.generation_options["enable_thinking"]) is not bool:
            raise ValueError("enable_thinking must be boolean")
        if "thinking" in self.generation_options and self.generation_options["thinking"] not in ({"type": "enabled"}, {"type": "disabled"}):
            raise ValueError("thinking must declare enabled or disabled")
        if "reasoning_effort" in self.generation_options and self.generation_options["reasoning_effort"] not in {"low", "high", "max"}:
            raise ValueError("unsupported reasoning effort")
        if "top_p" in self.generation_options and not 0 < self.generation_options["top_p"] <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if "thinking_budget" in self.generation_options and (
            type(self.generation_options["thinking_budget"]) is not int or self.generation_options["thinking_budget"] <= 0
        ):
            raise ValueError("thinking_budget must be a positive integer")
        self.temperature, self.max_tokens, self.response_mode = (temperature, max_tokens, response_mode)
        self.policy_ref = {
            "model": model,
            "snapshot": snapshot,
            "version_kind": version_kind,
            "version_evidence": self.version_evidence,
            "request_timeout_seconds": request_timeout_seconds,
            "request_timeout_limit_seconds": request_timeout_limit_seconds,
            "retry_limit": self.retry_limit,
            "retry_initial_delay_seconds": self.retry_initial_delay_seconds,
            "retry_max_delay_seconds": self.retry_max_delay_seconds,
            "retry_backoff_factor": self.retry_backoff_factor,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_mode": response_mode,
            "wire_model": self.wire_model,
            "reported_model": self.reported_model,
            "supports_seed": supports_seed,
            "seed": SEED if supports_seed else None,
            "generation_options": self.generation_options,
            "base_url": self.base_url,
        }
        self.last_response = None
        self.last_raw_response = None

    def act(self, context):
        """在同一逻辑调用内重试暂时网络故障，返回一次实际模型响应。"""
        self.last_raw_response = None
        self.request_attempts = []
        payload, request = self._build_request(context)
        request_started_at_utc = datetime.now(timezone.utc).isoformat()
        for attempt in range(self.retry_limit + 1):
            started = time.monotonic()
            attempt_started_at_utc = datetime.now(timezone.utc).isoformat()
            failure = None
            try:
                with urllib.request.urlopen(request, timeout=self.request_timeout_seconds) as response:
                    self.last_raw_response = {"body_text": response.read().decode("utf-8")}
                    body = json.loads(self.last_raw_response["body_text"])
                    self.last_raw_response = body
            except HTTPError as exc:
                failure = {
                    "http_status": exc.code,
                    "request_started_at_utc": attempt_started_at_utc,
                    "body_text": exc.read().decode("utf-8", errors="replace"),
                    "request_id": exc.headers.get("x-request-id"),
                    "retry_after": exc.headers.get("retry-after"),
                }
                exc.close()
                try:
                    error_body = json.loads(failure["body_text"])
                except json.JSONDecodeError:
                    error_body = {}
                error = error_body.get("error", {})
                code = str(error.get("code", ""))
                failure.update(
                    business_code=code,
                    message=error.get("message", failure["body_text"]),
                    request_id=failure["request_id"] or error_body.get("request_id"),
                )
                retryable = exc.code in RETRY_HTTP_STATUSES or exc.code == 429 and code in RETRY_BUSINESS_CODES
                self._request_failure(failure, attempt, started, retryable)
                if not retryable or attempt == self.retry_limit:
                    raise
            except (URLError, TimeoutError, ConnectionError) as exc:
                retryable = not isinstance(getattr(exc, "reason", None), ssl.SSLCertVerificationError)
                failure = {"error_type": type(exc).__name__, "message": str(exc), "request_started_at_utc": attempt_started_at_utc}
                self._request_failure(failure, attempt, started, retryable)
                if not retryable or attempt == self.retry_limit:
                    raise
            if failure is None:
                return self._parse_response(body, payload, request_started_at_utc)
            delay = min(self.retry_initial_delay_seconds * self.retry_backoff_factor**attempt, self.retry_max_delay_seconds)
            if failure.get("retry_after"):
                try:
                    delay = min(max(delay, float(failure["retry_after"])), self.retry_max_delay_seconds)
                except ValueError:
                    pass
            logger.warning("网络重试 %s/%s：%.1f 秒后再次请求 %s", attempt + 1, self.retry_limit, delay, self.wire_model)
            time.sleep(delay)

    def _request_failure(self, failure, attempt, started, retryable):
        """仅在请求失败时记录尝试证据，并输出供应商实际错误。"""
        failure.update(attempt=attempt + 1, elapsed_seconds=time.monotonic() - started)
        self.request_attempts.append(failure)
        self.last_raw_response = {**failure, "request_attempts": list(self.request_attempts)}
        logger.warning(
            "模型请求失败：HTTP %s，业务码 %s，%s；request_id=%s；%s",
            failure.get("http_status", "无响应"),
            failure.get("business_code", "无"),
            failure["message"],
            failure.get("request_id"),
            "将重试" if retryable and attempt < self.retry_limit else "停止请求",
        )

    def _build_request(self, context):
        """从统一上下文生成带授权头和指定响应格式的请求。"""
        payload = chat_payload(
            context,
            self.wire_model,
            self.temperature,
            self.max_tokens,
            self.response_mode,
            self.generation_options,
            SEED if self.supports_seed else None,
        )
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(),
            headers={"Authorization": "Bearer " + os.environ[self.key_env], "Content-Type": "application/json"},
        )
        return payload, request

    def _parse_response(self, body, payload, request_started_at_utc):
        """校验服务返回身份和结束原因，转换决策、用量和版本信息。"""
        usage = body.get("usage", {})
        body["choices"][0]["message"] = ordered_message(body["choices"][0]["message"])
        text = body["choices"][0]["message"]["content"]
        self.last_response = {
            "request_started_at_utc": request_started_at_utc,
            "request_attempts": self.request_attempts,
            "provider_created_at": body.get("created"),
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "version_kind": self.version_kind,
            "version_evidence": self.version_evidence,
            "system_fingerprint": body.get("system_fingerprint"),
            "provider_response_id": body.get("id"),
            "reported_model": body.get("model"),
            "snapshot": self.model_snapshot,
            "wire_model": self.wire_model,
            "finish_reason": body["choices"][0].get("finish_reason"),
        }
        decision = parse_generation(
            text,
            thinking=isinstance(text, str) and text.lstrip().startswith("<think>"),
            limit_reached=body["choices"][0].get("finish_reason") == "length",
        )
        if body.get("model") != self.reported_model:
            decision = {"invalid_provider_model": body.get("model"), "expected_model": self.reported_model}
        elif body["choices"][0].get("finish_reason") not in {"stop", "length"}:
            decision = {"invalid_finish_reason": body["choices"][0].get("finish_reason")}
        return ModelResponse(
            decision=decision,
            provider_metadata=self.last_response,
            raw_response=body,
            usage={
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "cached_input_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens", usage.get("prompt_cache_hit_tokens")),
            },
        )


class LocalPolicy(StatelessPolicy):
    """执行本地策略生成，复用精确固定前缀并记录训练所需 token 轨迹。"""

    def __init__(
        self, model, tokenizer, policy_ref, max_new_tokens=None, temperature=None, enable_thinking=None, chat_template_kwargs=None
    ):
        """绑定模型、分词器、策略身份及生成预算。"""
        defaults = agent_defaults()["generation"]
        temperature = defaults["temperature"] if temperature is None else temperature
        max_new_tokens = agent_defaults()["context"]["max_output_tokens"] if max_new_tokens is None else max_new_tokens
        self.model, self.tokenizer, self.policy_ref = model, tokenizer, policy_ref
        self.max_new_tokens, self.temperature = (max_new_tokens, temperature)
        if enable_thinking is None:
            enable_thinking = agent_defaults()["context"]["tokenizer"]["chat_template_kwargs"]["enable_thinking"]
        if type(enable_thinking) is not bool:
            raise ValueError("enable_thinking must be boolean")
        self.enable_thinking = enable_thinking
        self.chat_template_kwargs = template_options(
            chat_template_kwargs or agent_defaults()["context"]["tokenizer"]["chat_template_kwargs"], enable_thinking
        )
        self._prefix_cache = {}

    def reset(self, task):
        """清空前缀缓存并重置本次运行的显存峰值统计。"""
        self._prefix_cache = {}
        if self.model is not None and self.model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.model.device)

    def snapshot(self):
        """保存 CPU 和 CUDA 采样状态，不将 KV 缓存写入产物。"""
        return {
            "cpu_rng": torch.get_rng_state().tolist(),
            "cuda_rng": ([s.tolist() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []),
        }

    def restore(self, state, spans):
        """恢复采样状态，重新建立推理前缀缓存。"""
        if state is None:
            raise ValueError("checkpoint lacks policy sampling state")
        self._prefix_cache = {}
        torch.set_rng_state(torch.tensor(state["cpu_rng"], dtype=torch.uint8))
        if state["cuda_rng"]:
            torch.cuda.set_rng_state_all([torch.tensor(s, dtype=torch.uint8) for s in state["cuda_rng"]])

    def act(self, context):
        """按前缀缓存和分块预填充生成决策，返回实际 token 与用量。"""
        prompt = render_chat(
            self.tokenizer, context["messages"], template_options(self.chat_template_kwargs, context.get("enable_thinking")), tokenize=False
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        self.model.eval()
        gpu_start = gpu_end = None
        if self.model.device.type == "cuda":
            with torch.cuda.device(self.model.device):
                gpu_start = torch.cuda.Event(enable_timing=True)
                gpu_end = torch.cuda.Event(enable_timing=True)
                gpu_start.record()
        with torch.no_grad():
            cache = None
            chunk_size = self.model.generation_config.prefill_chunk_size
            reused = 0
            cache_key = context.get("purpose", "decision")
            if chunk_size and cache_key in self._prefix_cache:
                prefix, frozen = self._prefix_cache[cache_key]
                if prefix.size(1) < inputs.input_ids.size(1) and torch.equal(prefix, inputs.input_ids[:, : prefix.size(1)]):
                    cache = deepcopy(frozen)
                    reused = prefix.size(1)
            if chunk_size:
                position_ids = self.model._prepare_position_ids_for_generation(inputs.input_ids, {"attention_mask": inputs.attention_mask})
                # 沿用 Transformers 的分块位置切片，并保留首块供后续调用复用。
                for end in range(reused + chunk_size, inputs.input_ids.shape[1], chunk_size):
                    prepared = self.model.prepare_inputs_for_generation(
                        inputs.input_ids[:, end - chunk_size : end],
                        attention_mask=inputs.attention_mask[:, :end],
                        past_key_values=cache,
                        position_ids=position_ids[..., end - chunk_size : end],
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    prefilled = self.model(**prepared, return_dict=True)
                    cache = prefilled.past_key_values
                    if end == chunk_size:
                        self._prefix_cache[cache_key] = (inputs.input_ids[:, :end].clone(), deepcopy(cache))
                    del prepared, prefilled
            generated = self.model.generate(
                **inputs,
                past_key_values=cache,
                prefill_chunk_size=None,
                max_new_tokens=context.get("max_output_tokens", self.max_new_tokens),
                do_sample=True,
                temperature=self.temperature,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                return_dict_in_generate=True,
                output_scores=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            prefix = inputs.input_ids.shape[1]
            tokens = generated.sequences[0, prefix:].cpu()
        gpu_usage = {}
        if gpu_start is not None:
            with torch.cuda.device(self.model.device):
                gpu_end.record()
                gpu_end.synchronize()
                gpu_usage = {
                    "gpu_seconds": gpu_start.elapsed_time(gpu_end) / 1000,
                    "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(self.model.device),
                    "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(self.model.device),
                    "gpu_measurement_status": "CUDA event elapsed generation interval for this policy stream; allocator peaks since run reset, not device utilization",
                }
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        record = {"input_ids": inputs.input_ids[0].tolist(), "output_ids": tokens.tolist()}
        # 推理结果已转到 CPU；归还临时张量与空闲显存，供独立工具进程使用。
        del generated, inputs, tokens, cache
        release_gpu_cache(torch)
        # Qwen 的 thinking 起始标记可能已在输入模板中；只有闭合后才解析最终答案。
        decision = parse_generation(
            text,
            thinking=context.get("enable_thinking", self.enable_thinking),
            limit_reached=len(record["output_ids"]) >= context.get("max_output_tokens", self.max_new_tokens),
        )
        return ModelResponse(
            decision=decision,
            token_trace=record,
            raw_response={"text": text},
            usage={
                "input_tokens": prefix,
                "output_tokens": len(record["output_ids"]),
                "cached_input_tokens": reused,
                "prefill_chunk_size": self.model.generation_config.prefill_chunk_size,
                **gpu_usage,
            },
        )


def load_local_policy(config):
    """只加载本地模型资源，并记录选定基础模型与适配器的资源身份。"""

    # 独立运行仅在加载时设种子；RL 使用训练入口初始化的连续随机流。
    torch.manual_seed(SEED)
    chunk_size = config.get("prefill_chunk_size", agent_defaults()["generation"]["prefill_chunk_size"])
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
        raise ValueError("prefill_chunk_size must be a positive integer or null")
    base = Path(config["base_model_path"]).resolve()

    model, processor = import_module("swift.model").get_model_processor(
        str(base),
        model_type=config.get("model_type"),
        torch_dtype=getattr(torch, config.get("dtype", "bfloat16")),
        device_map=config.get("device_map") or {"": config.get("device", "cuda")},
        max_memory=config.get("max_memory"),
        attn_impl=config.get("attn_implementation"),
        model_kwargs={"local_files_only": True},
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    # 分块处理完整输入并延续同一 KV 缓存，限制预填充前馈层的临时显存峰值。
    model.generation_config.prefill_chunk_size = chunk_size
    if config.get("adapter_path"):
        adapter = Path(config["adapter_path"]).resolve()
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    policy_ref = local_policy_reference(base, config.get("adapter_path"))
    if config.get("policy_ref") and config["policy_ref"] != policy_ref:
        raise ValueError("inference policy differs from frozen policy")
    policy = LocalPolicy(
        model.eval(),
        tokenizer,
        policy_ref,
        max_new_tokens=config.get("max_new_tokens", agent_defaults()["context"]["max_output_tokens"]),
        temperature=config.get("temperature", agent_defaults()["generation"]["temperature"]),
    )
    return policy, tokenizer
