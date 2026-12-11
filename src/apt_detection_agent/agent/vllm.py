"""管理普通Agent专属的本机vLLM服务、流式生成和请求序号恢复。"""

from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Optional
import urllib.request
from urllib.parse import urlparse
from urllib.error import HTTPError, URLError

from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoConfig, AutoTokenizer

from apt_detection_agent.models.messages import INVESTIGATION_PROTOCOL, parse_model_message
from apt_detection_agent.models.providers import receive_vllm_stream, vllm_payload
from apt_detection_agent.models.templates import GEMMA_CHAT_TEMPLATE, GEMMA_MODEL_TYPES, GEMMA_TOOL_END, GEMMA_TOOL_START, HARMONY_MODEL_TYPE, generation_metrics, generation_stops, normalize_harmony_tool_calls, recover_harmony_tool_call
from apt_detection_agent.models.qwen import QWEN_REASONING_PARSER, QWEN_TOOL_PARSER, native_tool_parser, native_tool_message
from apt_detection_agent.agent.policy import APIClient
from apt_detection_agent.utils.configuration import SEED, CUDA_ALLOWED_ENV, agent_defaults, cuda_process_environment, local_model_devices, resource_root
from apt_detection_agent.utils.storage import local_policy_reference

logger = logging.getLogger("apt_detection_agent.agent")


def _retryable_generation_error(detail):
    """只把vLLM 500与Harmony消息头解析失败视为可重采样错误。"""
    text = str(detail)
    return (
        "unexpected tokens remaining in message header" in text
        or "HarmonyError" in text
        or '"code": 500' in text
        or '"code":500' in text
    )


class VLLMSettings(BaseModel):
    """约束模型分片、共享端点及服务资源，默认值只在模型配置维护。"""

    model_config = ConfigDict(extra="forbid")
    tensor_parallel_size: int = Field(gt=0)
    service_url: Optional[str]
    served_model_name: str = Field(min_length=1)
    gpu_memory_utilization: float = Field(gt=0, lt=1)
    max_num_seqs: int = Field(gt=0)
    max_num_batched_tokens: int = Field(gt=0)
    # 官方speculative config原样传给vLLM；null表示不使用投机解码。
    speculative_config: Optional[dict] = None
    enable_prefix_caching: bool
    mamba_cache_mode: str = Field(pattern="^(align|all|none)$")
    enable_chunked_prefill: bool
    enforce_eager: bool
    reasoning_parser: str
    tool_call_parser: str
    startup_timeout_seconds: float = Field(gt=0)
    progress_interval_seconds: float = Field(gt=0)
    request_timeout_seconds: float = Field(gt=0)
    shutdown_timeout_seconds: float = Field(gt=0)


def load_vllm_resources(options):
    """只读取本地模型元数据和官方分词器，不在Agent进程加载权重。"""
    base = Path(options["base_model_path"]).resolve()
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=True)
    model_config = AutoConfig.from_pretrained(str(base), local_files_only=True, trust_remote_code=True)
    if getattr(model_config, "model_type", None) in GEMMA_MODEL_TYPES:
        tokenizer.chat_template = GEMMA_CHAT_TEMPLATE.read_text(encoding="utf-8")
    return tokenizer, model_config


def local_execution_policy(config, gpu):
    """派生本次模型物理卡列表，外部服务只连接而不获得选卡权限。"""
    devices = local_model_devices(config, gpu)
    return {**config, "device": devices[0] if devices else config["device"], "devices": devices}


class VLLMPolicy(APIClient):
    """复用响应合同，通过单卡、多卡或独立共享服务生成。"""

    def __init__(self, options, builder, output_limit, output, tokenizer, model_config, *, serve=False, log_path=None):
        """冻结模型与服务参数，在空CUDA可见范围的协调进程中启动子服务。"""
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise ValueError("UNAVAILABLE: the vLLM Agent coordinator must have no visible CUDA devices.")
        self.settings = VLLMSettings.model_validate(options["vllm"])
        endpoint = self.settings.service_url
        self.external = bool(endpoint and not serve)
        if endpoint:
            address = urlparse(endpoint)
            if address.scheme != "http" or address.hostname not in {"127.0.0.1", "localhost"} or address.port is None or address.path.rstrip("/") != "/v1" or address.query or address.fragment or address.username:
                raise ValueError("service_url must be a local http://127.0.0.1:<port>/v1 endpoint")
        self.process = None
        self.output_relay = None
        self.terminate_handler = None
        self.request_index = 0
        self.options = options
        self.template_kwargs = builder.model_context["chat_template_kwargs"]
        self.capacity = builder.model_context["context_window"]
        self.stop_token_ids, _ = generation_stops(tokenizer, model_config)
        self.tokenizer = tokenizer
        self.model_config = model_config
        self.backend_version = version("vllm")
        self.tool_parser = native_tool_parser(self.settings.tool_call_parser, tokenizer) if self.settings.tool_call_parser in {"qwen3_coder", QWEN_TOOL_PARSER} else None
        self.gemma_tool_tokens = (
            (tokenizer.convert_tokens_to_ids(GEMMA_TOOL_START), tokenizer.convert_tokens_to_ids(GEMMA_TOOL_END))
            if getattr(model_config, "model_type", None) in GEMMA_MODEL_TYPES else None
        )
        if self.gemma_tool_tokens:
            self.gemma_repeat_count = options.get("gemma_repeat_count", agent_defaults()["generation"]["gemma_repeat_count"])
            self.argument_repeat_count = options.get("gemma_argument_repeat_count")
            self.argument_repeat = tuple(tokenizer.encode("-0000", add_special_tokens=False)) * self.argument_repeat_count if self.argument_repeat_count else ()
        reference = local_policy_reference(Path(options["base_model_path"]).resolve(), options.get("adapter_path"))
        if options.get("policy_ref") and options["policy_ref"] != reference:
            raise ValueError("INVALID_ARGUMENT: inference model paths differ from the frozen policy.")
        if endpoint:
            port = address.port
        else:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
        self.served_model = self.settings.served_model_name
        if options.get("adapter_path") and self.external:
            self.served_model = "apt-adapter"
        super().__init__(
            base_url=endpoint.rstrip("/") if endpoint else f"http://127.0.0.1:{port}/v1",
            model=self.served_model,
            snapshot=self.served_model,
            api_key_env="",
            max_tokens=output_limit,
            temperature=options.get("temperature", agent_defaults()["generation"]["temperature"]),
            generation_options=options.get("generation_options"),
            non_thinking_generation_options=options.get("non_thinking_generation_options"),
            request_timeout_seconds=self.settings.request_timeout_seconds,
            request_timeout_limit_seconds=self.settings.request_timeout_seconds,
        )
        self.policy_ref = {
            "investigation_protocol": INVESTIGATION_PROTOCOL,
            **reference,
            "backend": "vllm",
            "backend_version": self.backend_version,
            "service": self.settings.model_dump(),
            **({"gemma_repeat_count": self.gemma_repeat_count, "gemma_argument_repeat_count": self.argument_repeat_count} if self.gemma_tool_tokens else {}),
            "dtype": options["dtype"],
            "context_window": self.capacity,
            "chat_template_kwargs": self.template_kwargs,
            "temperature": self.temperature,
            "generation_options": self.generation_options,
            "non_thinking_generation_options": self.non_thinking_generation_options,
            "max_tokens": self.max_tokens,
            "stop_token_ids": self.stop_token_ids,
        }
        self.request_attempts = []
        log_path = Path(log_path) if log_path is not None else Path(output) / "logs" / "vllm.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        try:
            if self.external:
                logger.info("连接独立vLLM服务：%s；模型=%s；请求容量=%s", self.base_url, self.served_model, self.capacity)
                self._wait_ready()
                return
            self.terminate_handler = signal.signal(signal.SIGTERM, self._terminate)
            scope = cuda_process_environment(options["devices"])
            if len(options["devices"]) != self.settings.tensor_parallel_size:
                raise ValueError("tensor parallel size must match the selected physical GPU count")
            environment = {
                **os.environ,
                **scope,
                "PYTHONUNBUFFERED": "1",
                CUDA_ALLOWED_ENV: scope["CUDA_VISIBLE_DEVICES"],
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
            logger.info("正在启动vLLM服务：物理卡=%s；TP=%s；容量=%s；详细日志=%s", options["devices"], self.settings.tensor_parallel_size, self.capacity, log_path)
            # 独立进程组保证在 tmux 中按 Ctrl+C 时，转发器仍能交付服务退出前的输出。
            relay = [sys.executable, "-u", "-m", "apt_detection_agent.agent.logging", str(log_path)]
            self.output_relay = subprocess.Popen(relay, stdin=subprocess.PIPE, start_new_session=True)
            try:
                self.process = subprocess.Popen(self._command(port), env=environment, stdout=self.output_relay.stdin, stderr=subprocess.STDOUT, start_new_session=True)
            finally:
                self.output_relay.stdin.close()
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    def _command(self, port):
        """从冻结选项生成官方启动命令，分片与物理卡顺序由本次选卡确定。"""
        options, settings = self.options, self.settings
        command = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(Path(options["base_model_path"]).resolve()),
            "--served-model-name", self.served_model,
            "--host", "127.0.0.1", "--port", str(port),
            "--tensor-parallel-size", str(settings.tensor_parallel_size), "--dtype", options["dtype"],
            "--max-model-len", str(self.capacity),
            "--gpu-memory-utilization", str(settings.gpu_memory_utilization),
            "--max-num-seqs", str(settings.max_num_seqs),
            "--max-num-batched-tokens", str(settings.max_num_batched_tokens),
            "--reasoning-parser", settings.reasoning_parser,
            "--enable-auto-tool-choice", "--tool-call-parser", settings.tool_call_parser,
            "--mamba-cache-mode", settings.mamba_cache_mode if settings.enable_prefix_caching else "none",
            "--generation-config", "vllm", "--seed", str(SEED),
            "--trust-remote-code", "--no-enable-log-requests", "--enable-prompt-tokens-details",
            "--enable-prefix-caching" if settings.enable_prefix_caching else "--no-enable-prefix-caching",
            "--enable-chunked-prefill" if settings.enable_chunked_prefill else "--no-enable-chunked-prefill",
        ]
        if self.gemma_tool_tokens:
            command.extend(["--chat-template", str(GEMMA_CHAT_TEMPLATE)])
            command.extend(["--structured-outputs-config", '{"backend":"xgrammar","disable_any_whitespace":true}'])
        if settings.speculative_config:
            command.extend(["--speculative-config", json.dumps(settings.speculative_config, separators=(",", ":"))])
        if settings.tool_call_parser == QWEN_TOOL_PARSER or settings.reasoning_parser == QWEN_REASONING_PARSER:
            plugin = str(resource_root() / "apt_detection_agent/models/vllm_plugin.py")
            command.extend(["--tool-parser-plugin", plugin, "--reasoning-parser-plugin", plugin])
        if settings.enforce_eager:
            command.append("--enforce-eager")
        if options.get("adapter_path"):
            adapter = Path(options["adapter_path"]).resolve()
            with (adapter / "adapter_config.json").open() as stream:
                config = json.load(stream)
            rank = max(config["r"], *config.get("rank_pattern", {}).values()) if config.get("rank_pattern") else config["r"]
            command.extend(["--enable-lora", "--max-lora-rank", str(rank), "--lora-modules", f"apt-adapter={adapter}"])
        return command

    def _wait_ready(self):
        """仅在启动阶段等待权重、缓存及编译完成，周期显示等待进度。"""
        started = time.monotonic()
        progress = started
        while time.monotonic() - started < self.settings.startup_timeout_seconds:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(f"STARTUP_ERROR: vLLM exited with status {self.process.returncode}; inspect {self.log_path}.")
            try:
                with urllib.request.urlopen(self.base_url + "/models", timeout=1) as response:
                    records = json.load(response)["data"]
                if self.options.get("adapter_path"):
                    self.wire_model = self.reported_model = "apt-adapter"
                record = next((row for row in records if row["id"] == self.wire_model), None)
                if record is None or record.get("max_model_len", 0) < self.capacity:
                    raise ValueError("vLLM service model name or capacity differs from the frozen configuration")
                if self.external and self.gemma_tool_tokens:
                    with urllib.request.urlopen(self.base_url.rsplit("/v1", 1)[0] + "/version", timeout=1) as response:
                        self.backend_version = self.policy_ref["backend_version"] = json.load(response)["version"]
                logger.info("vLLM服务就绪；正在装配调查环境")
                return
            except (URLError, TimeoutError):
                pass
            now = time.monotonic()
            if now - progress >= self.settings.progress_interval_seconds:
                logger.info("等待vLLM加载权重、建立缓存或编译：已耗时%.0f秒；详细日志=%s", now - started, self.log_path)
                progress = now
            time.sleep(0.2)
        raise TimeoutError(f"STARTUP_ERROR: vLLM did not become ready within {self.settings.startup_timeout_seconds} seconds; inspect {self.log_path}.")

    def reset(self, task):
        """开始新调查时重置请求序号，恢复另由检查点设置。"""
        super().reset(task)
        self.request_index = 0

    def snapshot(self):
        """只保存下次请求种子序号，不将KV缓存当成调查状态。"""
        return {"backend": "vllm", "request_index": self.request_index}

    def restore(self, state, events):
        """恢复vLLM请求序号，只接受同后端的请求序号。"""
        if not isinstance(state, dict) or state.get("backend") != "vllm":
            raise ValueError("UNAVAILABLE: checkpoint is not a vLLM policy snapshot.")
        self.request_index = state["request_index"]

    def act(self, context):
        """流式接收一次完整调用，仅对vLLM 500与Harmony解析失败做有界重采样。"""
        self.last_raw_response = None
        self.request_attempts = []
        for attempt in range(self.retry_limit + 1):
            # 重试用确定性的递增种子；首次仍是实验种子，避免同一请求复现坏消息头。
            payload = vllm_payload(context, self.wire_model, self.temperature, self.max_tokens, self.template_kwargs, SEED + attempt, self.stop_token_ids, self.generation_options, self.non_thinking_generation_options)
            argument_guard = None
            if self.gemma_tool_tokens and payload.get("tools"):
                payload["repetition_detection"] = {"min_pattern_size": 4, "max_pattern_size": 4, "min_count": self.gemma_repeat_count}
                if self.argument_repeat:
                    argument_guard = (*self.gemma_tool_tokens, self.argument_repeat)
            self.request_index += 1
            request = urllib.request.Request(
                self.base_url + "/chat/completions",
                data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(),
                headers={"Content-Type": "application/json"},
            )
            started = datetime.now(timezone.utc).isoformat()
            request_started_at = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=self.request_timeout_seconds) as response:
                    tool_start_id = self.tool_parser.tool_call_start_token_id if self.tool_parser is not None else (self.gemma_tool_tokens or (None,))[0]
                    body, timing = receive_vllm_stream(response, self.settings.progress_interval_seconds, request_started_at=request_started_at, tool_start_id=tool_start_id, argument_guard=argument_guard)
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                failure = {"http_status": exc.code, "body_text": detail, "attempt": attempt + 1, "retry_after": exc.headers.get("retry-after")}
                self.request_attempts.append(failure)
                self.last_raw_response = failure
                exc.close()
                if exc.code != 500 or attempt == self.retry_limit:
                    raise RuntimeError(f"GENERATION_ERROR: vLLM HTTP {exc.code}: {detail}") from exc
                self._log_generation_retry(attempt, failure)
                continue
            except RuntimeError as exc:
                detail = str(exc)
                failure = {"error": detail, "attempt": attempt + 1}
                self.request_attempts.append(failure)
                self.last_raw_response = failure
                if not _retryable_generation_error(detail) or attempt == self.retry_limit:
                    raise
                self._log_generation_retry(attempt, failure)
                continue
            self.last_raw_response = body
            if getattr(self.model_config, "model_type", None) == HARMONY_MODEL_TYPE:
                body["choices"][0]["message"] = normalize_harmony_tool_calls(body["choices"][0]["message"], payload.get("tools"))
            result = self._parse_response(body, payload, started)
            if self.tool_parser is not None and result.decision.get("invalid_generation_response") == "no_tool_call" and payload.get("tools") is not None:
                choice = body["choices"][0]
                message = native_tool_message(self.tool_parser, choice["message"], payload["tools"], finish_reason=choice.get("finish_reason"))
                result = replace(result, decision=parse_model_message(message, choice.get("finish_reason")), native_message=message)
            if (
                getattr(self.model_config, "model_type", None) == HARMONY_MODEL_TYPE
                and result.decision.get("invalid_generation_response") == "no_tool_call"
                and payload.get("tools") is not None
            ):
                choice = body["choices"][0]
                message = recover_harmony_tool_call(choice["message"], payload["tools"], choice.get("finish_reason"))
                if message is not None:
                    result = replace(result, decision=parse_model_message(message, choice.get("finish_reason")), native_message=message)
            ids = body["choices"][0]["token_ids"]
            usage = dict(result.usage)
            thinking = payload["chat_template_kwargs"].get("enable_thinking", True)
            if self.gemma_tool_tokens is not None and payload.get("tools") is not None and "invalid_provider_model" not in result.decision:
                failure = self._gemma_tool_failure(body["choices"][0], ids, usage.get("output_tokens"), payload["max_tokens"], result.decision)
                if failure is not None:
                    result = replace(result, decision={"invalid_generation_response": failure, "retry_without_thinking": True})
            if ids:
                metrics = generation_metrics(self.tokenizer, self.model_config, thinking)
                metrics.observe(ids)
                counts = metrics.usage()
                usage.update(thinking_tokens=counts["thinking_tokens"], final_tokens=counts["final_tokens"])
            return replace(result, usage={**usage, **timing}, provider_metadata={**result.provider_metadata, "backend": "vllm", "backend_version": self.backend_version, "request_index": self.request_index - 1})
        raise AssertionError("vLLM generation loop exited without a response")

    def _gemma_tool_failure(self, choice, ids, output_tokens, limit, decision):
        """区分完整工具调用和在输出上限被服务提前解析的工具前缀。"""
        if choice.get("stop_reason") == "argument_repetition":
            return "argument_repetition"
        if choice.get("finish_reason") == "repetition" or choice.get("stop_reason") == "repetition_detected":
            return "generation_repetition"
        start, end = self.gemma_tool_tokens
        if choice.get("finish_reason") == "tool_calls" and max(len(ids), output_tokens or 0) >= limit:
            if start in ids and end not in ids and choice.get("stop_reason") not in (end, GEMMA_TOOL_END):
                return "tool_call_limit"
        failure = decision.get("invalid_generation_response")
        if failure == "tool_call_limit" and choice.get("finish_reason") == "length" and ids and start not in ids:
            message = choice["message"]
            if message.get("reasoning_content") and not (message.get("content") or "").strip() and not message.get("tool_calls"):
                return "tool_thinking_limit"
        if failure in {"tool_call_limit", "thinking_limit", "output_limit"}:
            return failure
        return None

    def _log_generation_retry(self, attempt, failure):
        """按统一网络退避等待下一次生成，并输出可观察的失败原因。"""
        delay = self._retry_delay_seconds(attempt, failure)
        logger.warning(
            "本地生成重试 %s/%s：%.1f 秒后再次请求；原因=%s",
            attempt + 1,
            self.retry_limit,
            delay,
            failure.get("body_text") or failure.get("error"),
        )
        time.sleep(delay)

    def close(self):
        """终止本次服务的独立进程组并关闭日志，重复清理不影响其他实验。"""
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=self.settings.shutdown_timeout_seconds)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait()
            self.process = None
        if self.output_relay is not None:
            try:
                self.output_relay.wait(timeout=self.settings.shutdown_timeout_seconds)
            except subprocess.TimeoutExpired:
                self.output_relay.kill()
                self.output_relay.wait()
            self.output_relay = None
        if self.terminate_handler is not None:
            signal.signal(signal.SIGTERM, self.terminate_handler)
            self.terminate_handler = None

    def _terminate(self, signum, frame):
        """把协调进程的SIGTERM转成可清理退出，由现有finally关闭服务。"""
        raise SystemExit(128 + signum)
