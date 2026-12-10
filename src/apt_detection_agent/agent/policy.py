"""提供聊天API客户端及统一策略响应合同。"""

from __future__ import annotations

import json
import os
import logging
import time
import ssl
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol
from urllib.error import HTTPError, URLError

from apt_detection_agent.models.messages import INVESTIGATION_PROTOCOL, ordered_message, parse_model_message, response_message
from apt_detection_agent.models.providers import chat_payload, provider_generation_usage
from apt_detection_agent.utils.configuration import SEED, agent_defaults, context_budgets, context_settings

logger = logging.getLogger("apt_detection_agent.policy")
RETRY_HTTP_STATUSES = frozenset({408, 500, 502, 503, 504})
RETRY_BUSINESS_CODES = frozenset({"1302", "1305"})


@dataclass(frozen=True)
class ModelResponse:
    """保存解析动作、原始响应和官方原生消息，业务校验由 Validator 执行。"""

    decision: dict
    raw_response: Any = None
    usage: dict = field(default_factory=dict)
    provider_metadata: dict = field(default_factory=dict)
    token_trace: dict | None = None
    native_message: dict | None = None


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
        """导出继续生成所需的策略状态。"""
        ...

    def restore(self, state: dict | None, events: list[dict]) -> None:
        """恢复后端策略状态并接入已提交调用记录。"""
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
        summary_response_mode="json_object",
        wire_model=None,
        reported_model=None,
        supports_seed=False,
        generation_options=None,
        non_thinking_generation_options=None,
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
        max_tokens = context_budgets(context_settings())["max_output_tokens"] if max_tokens is None else max_tokens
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
        if summary_response_mode not in ("json_object", "json_schema"):
            raise ValueError("unsupported response serialization")
        self.base_url, self.model, self.model_snapshot, self.key_env = (base_url.rstrip("/"), model, snapshot, api_key_env)
        self.wire_model = wire_model or snapshot
        self.reported_model = reported_model or snapshot
        self.supports_seed = supports_seed
        self.generation_options = dict(generation_options or {})
        self.non_thinking_generation_options = dict(non_thinking_generation_options or {})
        sampling = {"top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"}
        if set(self.non_thinking_generation_options) - {"temperature", *sampling}:
            raise ValueError("unsupported non-thinking sampling option")
        allowed = {"enable_thinking", "thinking_budget", "thinking", "reasoning_effort", "chat_template_kwargs", "stop_token_ids", "ignore_eos", *sampling}
        if set(self.generation_options) - allowed:
            raise ValueError("unsupported provider generation option")
        if "enable_thinking" in self.generation_options and type(self.generation_options["enable_thinking"]) is not bool:
            raise ValueError("enable_thinking must be boolean")
        if "thinking" in self.generation_options and self.generation_options["thinking"] not in ({"type": "enabled"}, {"type": "disabled"}):
            raise ValueError("thinking must declare enabled or disabled")
        if "reasoning_effort" in self.generation_options and self.generation_options["reasoning_effort"] not in {"low", "medium", "high", "max"}:
            raise ValueError("unsupported reasoning effort")
        if "top_p" in self.generation_options and not 0 < self.generation_options["top_p"] <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if "thinking_budget" in self.generation_options and (
            type(self.generation_options["thinking_budget"]) is not int or self.generation_options["thinking_budget"] <= 0
        ):
            raise ValueError("thinking_budget must be a positive integer")
        self.temperature, self.max_tokens, self.summary_response_mode = (temperature, max_tokens, summary_response_mode)
        self.policy_ref = {
            "investigation_protocol": INVESTIGATION_PROTOCOL,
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
            "non_thinking_generation_options": self.non_thinking_generation_options,
            "max_tokens": max_tokens,
            "summary_response_mode": summary_response_mode,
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
            delay = self._retry_delay_seconds(attempt, failure)
            logger.warning("网络重试 %s/%s：%.1f 秒后再次请求 %s", attempt + 1, self.retry_limit, delay, self.wire_model)
            time.sleep(delay)

    def _retry_delay_seconds(self, attempt, failure=None):
        """按统一退避配置计算下一次重试等待时间，并尊重供应商的Retry-After。"""
        delay = min(self.retry_initial_delay_seconds * self.retry_backoff_factor**attempt, self.retry_max_delay_seconds)
        if failure and failure.get("retry_after"):
            try:
                delay = min(max(delay, float(failure["retry_after"])), self.retry_max_delay_seconds)
            except ValueError:
                pass
        return delay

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
            self.summary_response_mode,
            self.generation_options,
            SEED if self.supports_seed else None,
            self.non_thinking_generation_options,
        )
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(),
            headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + os.environ[self.key_env]} if self.key_env else {})},
        )
        return payload, request

    def _parse_response(self, body, payload, request_started_at_utc):
        """校验服务返回身份和结束原因，转换决策、用量和版本信息。"""
        usage = body.get("usage", {})
        body["choices"][0]["message"] = ordered_message(body["choices"][0]["message"])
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
            "stop_reason": body["choices"][0].get("stop_reason"),
        }
        message = response_message(body["choices"][0]["message"])
        decision = parse_model_message(
            message,
            body["choices"][0].get("finish_reason"),
            summary=payload.get("tools") is None,
        )
        if body.get("model") != self.reported_model:
            decision = {"invalid_provider_model": body.get("model"), "expected_model": self.reported_model}
        return ModelResponse(
            decision=decision,
            native_message=message,
            provider_metadata=self.last_response,
            raw_response=body,
            usage={
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "cached_input_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens", usage.get("prompt_cache_hit_tokens")),
                **provider_generation_usage(usage),
            },
        )
