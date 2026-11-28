"""模型适配：APIClient 请求与响应解析；LocalPolicy 本地生成；参数与身份校验。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Protocol
import urllib.request

from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from apt_detection_agent.utils.configuration import SEED, agent_defaults
from apt_detection_agent.utils.runtime import release_gpu_cache
from apt_detection_agent.utils.storage import canonical, digest, file_hash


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

    policy_hash: str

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
        request_timeout_seconds=180,
        version_evidence=None,
    ):
        """核对模型版本方式、生成选项与请求限制，固定策略身份。"""
        defaults = agent_defaults()["generation"]
        temperature = defaults["temperature"] if temperature is None else temperature
        max_tokens = (
            agent_defaults()["context"]["max_output_tokens"]
            if max_tokens is None
            else max_tokens
        )
        if version_kind not in {"provider_snapshot", "rolling_api"}:
            raise ValueError("unknown provider version kind")
        if version_kind == "provider_snapshot" and not snapshot:
            raise ValueError("exact provider model snapshot required")
        if version_kind == "rolling_api" and (
            snapshot is not None or not wire_model or not reported_model
        ):
            raise ValueError(
                "rolling API requires explicit model IDs and a null snapshot"
            )
        if (
            type(request_timeout_seconds) not in (int, float)
            or not 0 < request_timeout_seconds <= 1800
        ):
            raise ValueError("request timeout must be in (0, 1800] seconds")
        self.version_evidence = dict(version_evidence or {})
        self.version_kind = version_kind
        self.request_timeout_seconds = request_timeout_seconds
        if response_mode not in ("json_object", "json_schema"):
            raise ValueError("unsupported response serialization")
        self.base_url, self.model, self.model_snapshot, self.key_env = (
            base_url.rstrip("/"),
            model,
            snapshot,
            api_key_env,
        )
        self.wire_model = wire_model or snapshot
        self.reported_model = reported_model or snapshot
        self.supports_seed = supports_seed
        self.generation_options = dict(generation_options or {})
        allowed = {
            "enable_thinking",
            "thinking_budget",
            "thinking",
            "reasoning_effort",
            "top_p",
        }
        if set(self.generation_options) - allowed:
            raise ValueError("unsupported provider generation option")
        if (
            "enable_thinking" in self.generation_options
            and type(self.generation_options["enable_thinking"]) is not bool
        ):
            raise ValueError("enable_thinking must be boolean")
        if "thinking" in self.generation_options and self.generation_options[
            "thinking"
        ] not in ({"type": "enabled"}, {"type": "disabled"}):
            raise ValueError("thinking must declare enabled or disabled")
        if "reasoning_effort" in self.generation_options and self.generation_options[
            "reasoning_effort"
        ] not in {"low", "high", "max"}:
            raise ValueError("unsupported reasoning effort")
        if (
            "top_p" in self.generation_options
            and not 0 < self.generation_options["top_p"] <= 1
        ):
            raise ValueError("top_p must be in (0, 1]")
        if "thinking_budget" in self.generation_options and (
            type(self.generation_options["thinking_budget"]) is not int
            or self.generation_options["thinking_budget"] <= 0
        ):
            raise ValueError("thinking_budget must be a positive integer")
        self.temperature, self.max_tokens, self.response_mode = (
            temperature,
            max_tokens,
            response_mode,
        )
        self.policy_hash = digest(
            {
                "model": model,
                "snapshot": snapshot,
                "version_kind": version_kind,
                "version_evidence": self.version_evidence,
                "request_timeout_seconds": request_timeout_seconds,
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
        )
        self.last_response = None
        self.last_raw_response = None

    def act(self, context):
        """发送当前消息并解析服务响应，保留原始输出用于诊断。"""
        self.last_raw_response = None
        payload, request = self._build_request(context)
        request_started_at_utc = datetime.now(timezone.utc).isoformat()
        with urllib.request.urlopen(
            request,
            timeout=self.request_timeout_seconds,
        ) as response:
            self.last_raw_response = {"body_text": response.read().decode("utf-8")}
            body = json.loads(self.last_raw_response["body_text"])
            self.last_raw_response = body
        return self._parse_response(body, payload, request_started_at_utc)

    def _build_request(self, context):
        """从统一上下文生成带授权头和指定响应格式的请求。"""
        payload = {
            "model": self.wire_model,
            "messages": context["messages"],
            "temperature": self.temperature,
            "max_tokens": context.get("max_output_tokens", self.max_tokens),
            "response_format": {"type": self.response_mode},
        }
        if self.supports_seed:
            payload["seed"] = SEED
        payload.update(self.generation_options)
        if self.generation_options.get("thinking") == {"type": "enabled"}:
            payload.pop("temperature")
        if self.response_mode == "json_schema":
            payload["response_format"]["json_schema"] = {
                "name": "decision",
                "strict": True,
                "schema": context["decision_schema"],
            }
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=canonical(payload).encode(),
            headers={
                "Authorization": "Bearer " + os.environ[self.key_env],
                "Content-Type": "application/json",
            },
        )
        return payload, request

    def _parse_response(self, body, payload, request_started_at_utc):
        """校验服务返回身份和结束原因，转换决策、用量和版本信息。"""
        usage = body.get("usage", {})
        text = body["choices"][0]["message"]["content"]
        self.last_response = {
            "request_started_at_utc": request_started_at_utc,
            "provider_created_at": body.get("created"),
            "generation_config": {
                k: v for k, v in payload.items() if k not in {"messages", "tools"}
            },
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "version_kind": self.version_kind,
            "version_evidence": self.version_evidence,
            "system_fingerprint": body.get("system_fingerprint"),
            "request_hash": digest(payload),
            "raw_response_hash": digest(body),
            "provider_response_id": body.get("id"),
            "reported_model": body.get("model"),
            "snapshot": self.model_snapshot,
            "wire_model": self.wire_model,
            "finish_reason": body["choices"][0].get("finish_reason"),
            "generation_options": self.generation_options,
        }
        decision = parse_generation(
            text,
            thinking=isinstance(text, str) and text.lstrip().startswith("<think>"),
            limit_reached=body["choices"][0].get("finish_reason") == "length",
        )
        if body.get("model") != self.reported_model:
            decision = {
                "invalid_provider_model": body.get("model"),
                "expected_model": self.reported_model,
            }
        elif body["choices"][0].get("finish_reason") not in {"stop", "length"}:
            decision = {
                "invalid_finish_reason": body["choices"][0].get("finish_reason")
            }
        return ModelResponse(
            decision=decision,
            provider_metadata=self.last_response,
            raw_response=body,
            usage={
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "cached_input_tokens": usage.get("prompt_tokens_details", {}).get(
                    "cached_tokens",
                    usage.get("prompt_cache_hit_tokens", 0),
                ),
            },
        )


class LocalPolicy(StatelessPolicy):
    """执行本地策略生成，复用精确固定前缀并记录训练所需 token 轨迹。"""

    def __init__(
        self,
        model,
        tokenizer,
        policy_hash,
        max_new_tokens=None,
        temperature=None,
        enable_thinking=False,
    ):
        """绑定模型、分词器、策略身份及生成预算。"""
        defaults = agent_defaults()["generation"]
        temperature = defaults["temperature"] if temperature is None else temperature
        max_new_tokens = (
            agent_defaults()["context"]["max_output_tokens"]
            if max_new_tokens is None
            else max_new_tokens
        )
        self.model, self.tokenizer, self.policy_hash = model, tokenizer, policy_hash
        self.max_new_tokens, self.temperature = (
            max_new_tokens,
            temperature,
        )
        self.calls = []
        if type(enable_thinking) is not bool:
            raise ValueError("enable_thinking must be boolean")
        self.enable_thinking = enable_thinking
        self._prefix_cache = None

    def reset(self, task):
        """清空前缀和调用历史，保留组内连续采样的随机状态。"""
        self._prefix_cache = None
        self.calls = []
        if self.model is not None and self.model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.model.device)

    def snapshot(self):
        """保存 CPU 和 CUDA 采样状态，不将 KV 缓存写入产物。"""
        return {
            "cpu_rng": torch.get_rng_state().tolist(),
            "cuda_rng": (
                [s.tolist() for s in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available()
                else []
            ),
        }

    def restore(self, state, spans):
        """恢复采样状态和已有 token 轨迹，重新建立推理前缀缓存。"""
        if state is None:
            raise ValueError("checkpoint lacks policy sampling state")
        self._prefix_cache = None
        torch.set_rng_state(torch.tensor(state["cpu_rng"], dtype=torch.uint8))
        if state["cuda_rng"]:
            torch.cuda.set_rng_state_all(
                [torch.tensor(s, dtype=torch.uint8) for s in state["cuda_rng"]]
            )
        self.calls = [
            s["payload"]["token_trace"]
            for s in spans
            if s["kind"] == "llm" and s["payload"].get("token_trace")
        ]

    def act(self, context):
        """按前缀缓存和分块预填充生成决策，返回行为概率与真实用量。"""
        prompt = self.tokenizer.apply_chat_template(
            context["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.model.device)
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
            if chunk_size and self._prefix_cache is not None:
                prefix, frozen = self._prefix_cache
                if prefix.size(1) < inputs.input_ids.size(1) and torch.equal(
                    prefix, inputs.input_ids[:, : prefix.size(1)]
                ):
                    cache = deepcopy(frozen)
                    reused = prefix.size(1)
            if chunk_size:
                # 只提交新增 token；完整前缀掩码和绝对位置使同一份缓存增量推进。
                for end in range(
                    reused + chunk_size, inputs.input_ids.shape[1], chunk_size
                ):
                    prepared = self.model.prepare_inputs_for_generation(
                        inputs.input_ids[:, end - chunk_size : end],
                        attention_mask=inputs.attention_mask[:, :end],
                        past_key_values=cache,
                        cache_position=torch.arange(
                            end - chunk_size, end, device=inputs.input_ids.device
                        ),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    prefilled = self.model(**prepared, return_dict=True)
                    cache = prefilled.past_key_values
                    if end == chunk_size:
                        self._prefix_cache = (
                            inputs.input_ids[:, :end].clone(),
                            deepcopy(cache),
                        )
                    del prepared, prefilled
            logprobs = TokenLogprobs(self.temperature)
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
                logits_processor=[logprobs],
                pad_token_id=self.tokenizer.eos_token_id,
            )
            prefix = inputs.input_ids.shape[1]
            tokens = generated.sequences[0, prefix:].cpu()
            old = torch.tensor(logprobs.finish(tokens[-1]), dtype=logprobs.dtype)
        gpu_usage = {}
        if gpu_start is not None:
            with torch.cuda.device(self.model.device):
                gpu_end.record()
                gpu_end.synchronize()
                gpu_usage = {
                    "gpu_seconds": gpu_start.elapsed_time(gpu_end) / 1000,
                    "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(
                        self.model.device
                    ),
                    "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(
                        self.model.device
                    ),
                    "gpu_measurement_status": "CUDA event elapsed generation interval for this policy stream; allocator peaks since run reset, not device utilization",
                }
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        record = {
            "input_ids": inputs.input_ids[0].tolist(),
            "output_ids": tokens.tolist(),
            "old_logprobs": old.cpu().tolist(),
            "temperature": self.temperature,
            "policy_hash": self.policy_hash,
        }
        if context.get("purpose") != "history_compaction":
            self.calls.append(record)
        # 推理结果已转到 CPU；归还临时张量与空闲显存，供独立工具进程使用。
        del generated, inputs, tokens, old, cache
        release_gpu_cache(torch)
        # Qwen 的 thinking 起始标记可能已在输入模板中；只有闭合后才解析最终答案。
        decision = parse_generation(
            text,
            thinking=self.enable_thinking,
            limit_reached=len(record["output_ids"])
            >= context.get("max_output_tokens", self.max_new_tokens),
        )
        return ModelResponse(
            decision=decision,
            token_trace=record,
            raw_response={"text": text, "output_ids": record["output_ids"]},
            usage={
                "input_tokens": prefix,
                "output_tokens": len(record["output_ids"]),
                "cached_input_tokens": reused,
                "prefill_chunk_size": self.model.generation_config.prefill_chunk_size,
                **gpu_usage,
            },
        )


def load_local_policy(config):
    """只加载本地模型资源，并记录基础权重与适配器的内容身份。"""

    # 独立运行仅在加载时设种子；RL 使用训练入口初始化的连续随机流。
    torch.manual_seed(SEED)
    chunk_size = config.get(
        "prefill_chunk_size", agent_defaults()["generation"]["prefill_chunk_size"]
    )
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
        raise ValueError("prefill_chunk_size must be a positive integer or null")
    base = Path(config["base_model_path"]).resolve()

    def fingerprint(root):
        """计算实际本地模型资源身份并要求存在权重文件。"""
        files = sorted(
            p
            for p in root.rglob("*")
            if p.is_file()
            and p.suffix
            in {".json", ".safetensors", ".bin", ".model", ".txt", ".jinja"}
        )
        if not any(p.suffix in {".safetensors", ".bin"} for p in files):
            raise ValueError("local model weights missing")
        return digest({str(p.relative_to(root)): file_hash(p) for p in files})

    base_hash = fingerprint(base)
    if config.get("base_model_hash") and config["base_model_hash"] != base_hash:
        raise ValueError("base model content changed")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    loading = {
        "torch_dtype": getattr(torch, config.get("dtype", "bfloat16")),
        "local_files_only": True,
    }
    if config.get("attn_implementation") is not None:
        loading["attn_implementation"] = config["attn_implementation"]
    if config.get("device_map") is not None:
        loading["device_map"] = config["device_map"]
        if config.get("max_memory") is not None:
            loading["max_memory"] = config["max_memory"]
    model = AutoModelForCausalLM.from_pretrained(base, **loading)
    if config.get("device_map") is None:
        model = model.to(config.get("device", "cuda"))
    # 分块处理完整输入并延续同一 KV 缓存，限制预填充前馈层的临时显存峰值。
    model.generation_config.prefill_chunk_size = chunk_size
    adapter_hash = None
    if config.get("adapter_path"):
        adapter = Path(config["adapter_path"]).resolve()
        adapter_hash = fingerprint(adapter)
        model = PeftModel.from_pretrained(
            model,
            adapter,
            is_trainable=False,
            local_files_only=True,
        )
    policy_hash = digest({"base": base_hash, "adapter": adapter_hash})
    if config.get("policy_hash") and config["policy_hash"] != policy_hash:
        raise ValueError("inference policy differs from frozen policy")
    policy = LocalPolicy(
        model.eval(),
        tokenizer,
        policy_hash,
        max_new_tokens=config.get(
            "max_new_tokens", agent_defaults()["context"]["max_output_tokens"]
        ),
        temperature=config.get(
            "temperature", agent_defaults()["generation"]["temperature"]
        ),
    )
    return policy, tokenizer


class TokenLogprobs:
    """在下一生成步确认选中 token 后记录其采样对数概率。"""

    def __init__(self, temperature):
        """保存采样温度及尚未确定选中 token 的分数。"""
        self.temperature = temperature
        self.pending = None
        self.values = []
        self.dtype = None

    def __call__(self, input_ids, scores):
        """记录上一步采样概率，暂存本步分数并保持模型采样分数不变。"""
        if self.pending is not None:
            self._record(input_ids[0, -1])
        # 自定义处理器在温度 warper 之前；其余采样变换已显式关闭。
        self.pending = (scores[0] / self.temperature).detach()
        self.dtype = self.pending.dtype
        return scores

    def finish(self, last_token):
        """补记末尾 token，返回完整行为策略概率序列。"""
        self._record(last_token)
        return self.values

    def _record(self, token):
        """仅将选中 token 的对数概率标量传到 CPU。"""
        self.values.append(float(self.pending.log_softmax(dim=-1)[int(token)]))
        self.pending = None


def parse_generation(text, *, thinking=False, limit_reached=False):
    """区分思考闭合、完整 JSON 与生成额度截断。"""
    if thinking:
        _, closed, answer = text.partition("</think>")
        if not closed:
            return {
                "invalid_generation_response": (
                    "thinking_limit" if limit_reached else "thinking_unclosed"
                )
            }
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
