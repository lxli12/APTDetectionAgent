"""远程 API 与本地策略模型的统一调用。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import urllib.request

from env.schemas import DecisionEnvelope
from storage import canonical, digest

# 调用官方策略 API 并记录请求、响应与模型版本来源。


# 封装策略服务配置、工具合同和调用遥测。
class APIClient:
    def __init__(
        self,
        base_url,
        model,
        snapshot,
        api_key_env,
        seed=0,
        temperature=0.7,
        max_tokens=4096,
        response_mode="json_object",
        wire_model=None,
        reported_model=None,
        supports_seed=False,
        generation_options=None,
        version_kind="provider_snapshot",
        request_timeout_seconds=180,
        version_evidence=None,
    ):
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
        self.seed, self.temperature, self.max_tokens, self.response_mode = (
            seed,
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
                "seed": seed if supports_seed else None,
                "generation_options": self.generation_options,
                "base_url": self.base_url,
            }
        )
        self.last_response = None

    # 发送当前上下文并解析结构化决策及调用元数据。
    def act(self, context, tools):
        payload = {
            "model": self.wire_model,
            "messages": context["messages"],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": self.response_mode},
        }
        if self.supports_seed:
            payload["seed"] = self.seed
        payload.update(self.generation_options)
        if self.generation_options.get("thinking") == {"type": "enabled"}:
            payload.pop("temperature")
        if self.response_mode == "json_schema":
            payload["response_format"]["json_schema"] = {
                "name": "decision",
                "strict": True,
                "schema": DecisionEnvelope.model_json_schema(),
            }
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=canonical(payload).encode(),
            headers={
                "Authorization": "Bearer " + os.environ[self.key_env],
                "Content-Type": "application/json",
            },
        )
        request_started_at_utc = datetime.now(timezone.utc).isoformat()
        with urllib.request.urlopen(
            request, timeout=self.request_timeout_seconds
        ) as response:
            body = json.load(response)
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
            "seed_requested": self.seed if self.supports_seed else None,
            "finish_reason": body["choices"][0].get("finish_reason"),
            "generation_options": self.generation_options,
        }
        try:
            decision = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            decision = {"invalid_raw_response": text}
        if body.get("model") != self.reported_model:
            decision = {
                "invalid_provider_model": body.get("model"),
                "expected_model": self.reported_model,
            }
        elif body["choices"][0].get("finish_reason") == "length":
            decision = {"invalid_truncated_response": True}
        elif body["choices"][0].get("finish_reason") != "stop":
            decision = {
                "invalid_finish_reason": body["choices"][0].get("finish_reason")
            }
        return {
            "decision": decision,
            "provider_metadata": self.last_response,
            "usage": {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "cached_input_tokens": usage.get("prompt_tokens_details", {}).get(
                    "cached_tokens", usage.get("prompt_cache_hit_tokens", 0)
                ),
            },
        }


# 加载冻结本地策略权重并生成可追溯的结构化决策。


# 封装本地语言模型推理与可恢复随机状态。
class LocalPolicy:
    def __init__(
        self,
        model,
        tokenizer,
        policy_hash,
        seed=0,
        max_new_tokens=4096,
        temperature=0.7,
    ):
        self.model, self.tokenizer, self.policy_hash = model, tokenizer, policy_hash
        self.seed, self.max_new_tokens, self.temperature = (
            seed,
            max_new_tokens,
            temperature,
        )
        self.calls = []

    # 按策略配置种子重置随机状态、调用记录与设备峰值计数。
    def reset(self, task):
        import torch

        torch.manual_seed(self.seed)
        self.calls = []
        if self.model is not None and self.model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.model.device)

    # 保存策略推理所需的随机状态。
    def snapshot(self):
        import torch

        return {
            "cpu_rng": torch.get_rng_state().tolist(),
            "cuda_rng": (
                [s.tolist() for s in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available()
                else []
            ),
        }

    # 恢复快照中的策略随机状态。
    def restore(self, state, spans):
        import torch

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

    # 序列化上下文并生成决策与令牌级训练信息。
    def act(self, context, tools):
        import torch

        prompt = self.tokenizer.apply_chat_template(
            context["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to(self.model.device)
        self.model.eval()
        gpu_start = gpu_end = None
        if self.model.device.type == "cuda":
            with torch.cuda.device(self.model.device):
                gpu_start = torch.cuda.Event(enable_timing=True)
                gpu_end = torch.cuda.Event(enable_timing=True)
                gpu_start.record()
        # 在无梯度推理模式生成输出并保留采样信息。
        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            prefix = inputs.input_ids.shape[1]
            tokens = generated.sequences[0, prefix:]
            # Behavior logprob uses the SAME temperature as generation. Train loss
            # recomputes policy probabilities with this fixed sampling temperature.
            old = torch.stack(
                [
                    torch.log_softmax(s[0], dim=-1)[token]
                    for s, token in zip(generated.scores, tokens)
                ]
            )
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
        self.calls.append(record)
        try:
            decision = json.loads(text)
        except json.JSONDecodeError:
            decision = {"invalid_raw_response": text}
        return {
            "decision": decision,
            "token_trace": record,
            "usage": {
                "input_tokens": prefix,
                "output_tokens": len(tokens),
                "cached_input_tokens": 0,
                **gpu_usage,
            },
        }


# 校验本地模型与适配器指纹后创建推理策略。
def load_local_policy(config):
    """Load only locally staged weights and fingerprint every inference artifact."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from storage import file_hash

    base = Path(config["base_model_path"]).resolve()

    # 计算推理模型文件集合的内容身份。
    def fingerprint(root):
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
    model = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=getattr(torch, config.get("dtype", "bfloat16")),
        local_files_only=True,
    ).to(config.get("device", "cuda"))
    adapter_hash = None
    if config.get("adapter_path"):
        from peft import PeftModel

        adapter = Path(config["adapter_path"]).resolve()
        adapter_hash = fingerprint(adapter)
        model = PeftModel.from_pretrained(
            model, adapter, is_trainable=False, local_files_only=True
        )
    policy_hash = digest({"base": base_hash, "adapter": adapter_hash})
    if config.get("policy_hash") and config["policy_hash"] != policy_hash:
        raise ValueError("inference policy differs from frozen policy")
    policy = LocalPolicy(
        model.eval(),
        tokenizer,
        policy_hash,
        seed=config.get("seed", 0),
        max_new_tokens=config.get("max_new_tokens", 4096),
        temperature=config.get("temperature", 0.7),
    )
    return policy, tokenizer
