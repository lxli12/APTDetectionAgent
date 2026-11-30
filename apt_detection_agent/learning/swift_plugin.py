"""对接 ms-swift 的逐步 rollout、训练奖励和 DEC 优势，不复制训练循环。"""

import asyncio
import json
import os
import time
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev

import torch
from accelerate.utils import gather_object
from swift.infer_engine.protocol import RolloutInferRequest, RolloutOutput
from swift.rewards import ORM, orms
from swift.rlhf_trainers import GRPOTrainer
from swift.rollout import MultiTurnScheduler, multi_turns
from swift.trainers.trainer_factory import TrainerFactory
from swift.utils import to_device
from transformers import AutoConfig
from transformers import Trainer as TransformersTrainer

from apt_detection_agent.agent.factory import (
    get_agent,
    get_context_builder,
    get_environment,
)
from apt_detection_agent.agent.policy import (
    ModelResponse,
    StatelessPolicy,
    parse_generation,
)
from apt_detection_agent.agent.runner import AgentRunner
from apt_detection_agent.agent.trace import (
    assistant_text,
    investigation_completed,
    run_metadata_path,
)
from apt_detection_agent.environment.windows import EpisodeTask
from apt_detection_agent.learning.commands import training_paths
from apt_detection_agent.learning.reward import score_run, trace_credit
from apt_detection_agent.utils.configuration import context_settings, load_yaml
from apt_detection_agent.utils.storage import atomic_json


class SwiftInvestigationScheduler(MultiTurnScheduler):
    """每个采样运行一个窗口片段，将实际决策上下文独立交回框架训练。"""

    def __init__(self, *args, **kwargs):
        """一次加载训练配置和模型容量信息，后续采样复用。"""
        super().__init__(*args, **kwargs)
        self.config = load_yaml(Path(os.environ["APT_SWIFT_CONFIG"]))
        self.model_config = AutoConfig.from_pretrained(
            self.config["model_path"], local_files_only=True
        )

    async def run(self, infer_request, request_config, **kwargs):
        """由工作线程执行同步 Agent，并在当前事件循环请求框架推理引擎。"""
        runtime = load_yaml(Path(infer_request.data_dict["episode_path"]))
        runtime["context"] = context_settings(runtime.get("context"))
        task = EpisodeTask.model_validate(
            {**runtime["task"], "run_id": infer_request.uuid}
        )
        runtime["task"] = task.model_dump()
        output = training_paths(self.config).runtime / "rollouts" / task.run_id
        policy = SwiftRolloutPolicy(
            self,
            infer_request,
            request_config,
            asyncio.get_running_loop(),
            runtime,
            kwargs,
        )
        builder = get_context_builder(runtime, self.tokenizer, self.model_config)
        env = await asyncio.to_thread(get_environment, runtime["environment"], task)
        agent = get_agent(
            runtime, env=env, policy=policy, output=output, builder=builder
        )
        run = await asyncio.to_thread(
            AgentRunner(agent).run,
            task,
            source_checkpoint=runtime.get("source_checkpoint"),
        )
        manifest = json.loads(run_metadata_path(output).read_text())
        if investigation_completed(manifest):
            reward = await asyncio.to_thread(
                score_run,
                output,
                self.config["label_metadata"],
                scope="segment_new_nodes",
            )
            credit = trace_credit(run, reward, **self.config["credit"])
        else:
            reward = {
                "terminal_reward": self.config["failure_reward"],
                "scope": "segment_new_nodes",
            }
            credit = {"normalized": [0.0] * len(policy.outputs)}
        atomic_json(
            output / "results/agent/reward.json", {"reward": reward, "credit": credit}
        )
        for index, item in enumerate(policy.outputs):
            item.rollout_infos.update(
                terminal_reward=reward["terminal_reward"],
                step_credit=credit["normalized"][index],
                episode_id=task.episode_id,
                run_path=str(output.resolve()),
                step_index=index + 1,
            )
        return policy.outputs


class SwiftRolloutPolicy(StatelessPolicy):
    """将既有同步策略接口桥接到框架异步生成，保留精确采样 token。"""

    def __init__(self, scheduler, request, request_config, loop, runtime, infer_kwargs):
        """为一次采样绑定独立请求、运行配置和生成记录。"""
        self.scheduler, self.request, self.loop = scheduler, request, loop
        self.request_config = request_config
        self.runtime, self.infer_kwargs = runtime, infer_kwargs
        self.policy_ref = request.data_dict["policy_ref"]
        self.outputs = []
        self.last_raw_response = None

    def act(self, context):
        """发送当步真实输入，训练目标仅记录调查响应，压缩调用仍保存原始产物。"""
        request = RolloutInferRequest(
            messages=deepcopy(context["messages"]),
            uuid=self.request.uuid,
            chat_template_kwargs={
                **self.runtime["context"]["tokenizer"]["chat_template_kwargs"],
                **(
                    {"enable_thinking": context["enable_thinking"]}
                    if "enable_thinking" in context
                    else {}
                ),
            },
        )
        config = deepcopy(self.request_config)
        config.max_tokens = context.get(
            "max_output_tokens", self.runtime["context"]["max_output_tokens"]
        )
        response = asyncio.run_coroutine_threadsafe(
            self.scheduler.infer_engine.infer_async(
                request, config, **self.infer_kwargs
            ),
            self.loop,
        ).result()
        choice = response.choices[0]
        provider_response_id = response.id
        response.id = self.request.uuid
        text = self.scheduler.tokenizer.decode(
            choice.token_ids, skip_special_tokens=True
        )
        raw = {"text": text}
        self.last_raw_response = raw
        if context.get("purpose") != "history_compaction":
            ids, mask = self.scheduler.get_response_token_data(request, choice)
            self.outputs.append(
                RolloutOutput(
                    response=response,
                    messages=request.messages
                    + [{"role": "assistant", "content": assistant_text(raw)}],
                    response_token_ids=[ids],
                    response_loss_mask=[mask],
                    rollout_infos={"num_turns": 1},
                )
            )
        usage = asdict(response.usage)
        return ModelResponse(
            decision=parse_generation(
                text,
                thinking=request.chat_template_kwargs["enable_thinking"],
                limit_reached=choice.finish_reason == "length",
            ),
            raw_response=raw,
            token_trace={
                "input_ids": response.prompt_token_ids,
                "output_ids": choice.token_ids,
                "rollout_logprobs": (
                    [item["logprob"] for item in choice.logprobs["content"]]
                    if choice.logprobs is not None
                    else None
                ),
            },
            usage={
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            },
            provider_metadata={
                "finish_reason": choice.finish_reason,
                "provider_response_id": provider_response_id,
            },
        )


class InvestigationReward(ORM):
    """向原生 GRPO 提供每次完整窗口片段的终局奖励。"""

    def __call__(self, completions, rollout_infos, **kwargs):
        """同一采样的每步共用终局奖励，逐步信用由 DEC 扩展单独合入。"""
        return [info["terminal_reward"] for info in rollout_infos]


class InvestigationGRPOTrainer(GRPOTrainer):
    """扩展原生逐步训练，管理微批累积、策略来源和可选 DEC 优势。"""

    def __init__(self, *args, **kwargs):
        """一次读取算法配置，其余初始化交由原生训练器。"""
        self.investigation_config = load_yaml(Path(os.environ["APT_SWIFT_CONFIG"]))
        self._training_microbatch = None
        self._microbatch_weight = 1.0
        kwargs["args"].disable_dropout = self.investigation_config["disable_dropout"]
        super().__init__(*args, **kwargs)

    def samples2requests(self, samples):
        """在原生请求上关联本次采样策略的训练配置路径和优化步数。"""
        requests = super().samples2requests(samples)
        reference = {
            "training_config": str(Path(os.environ["APT_SWIFT_CONFIG"]).resolve()),
            "optimizer_step": self.state.global_step,
        }
        for request in requests:
            request.data_dict["policy_ref"] = reference
        return requests

    def training_step(self, model, inputs, num_items_in_batch=None):
        """逐微批调用官方前反向，梯度累积和参数更新仍由原生训练循环管理。"""
        started = time.perf_counter()
        prepared = super()._prepare_inputs(inputs)
        size = prepared["grpo_batch"].seq_lengths.shape[0]
        limit = self.args.per_device_train_batch_size
        chunks = max((count + limit - 1) // limit for count in gather_object([size]))
        width = (size + chunks - 1) // chunks
        step_scale = (
            prepared.get(
                "_dec_step_scale", 1 / (size * self.current_gradient_accumulation_steps)
            )
            * self.current_gradient_accumulation_steps
        )
        total_loss = torch.zeros((), device=self.accelerator.device)
        try:
            for index in range(chunks):
                start, end = index * width, min((index + 1) * width, size)
                count = max(0, end - start)
                model_inputs, grpo_batch = self.get_chunked_inputs(
                    prepared["model_inputs"],
                    prepared["grpo_batch"],
                    start if count else size - 1,
                    end if count else size,
                    prepared.get("_origin_data"),
                )
                self._training_microbatch = {
                    "model_inputs": model_inputs,
                    "grpo_batch": grpo_batch,
                }
                self._microbatch_weight = count * step_scale
                total_loss += TransformersTrainer.training_step(
                    self, model, self._training_microbatch, num_items_in_batch
                )
        finally:
            self._training_microbatch = None
            self._microbatch_weight = 1.0
        self._step += 1
        self._current_train_step_time += time.perf_counter() - started
        if self._step % self.current_gradient_accumulation_steps == 0:
            self._metrics["train"]["step_time"].append(self._current_train_step_time)
            self._current_train_step_time = 0.0
        return total_loss

    def _prepare_inputs(self, inputs):
        """微批复用已完成的采样和编码，外层训练步才推进原生 rollout 缓冲。"""
        if self._training_microbatch is not None:
            return self._training_microbatch
        return super()._prepare_inputs(inputs)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        """缩放原生 GRPO 损失；DEC 在整个采样组内对调查步骤等权。"""
        loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        return loss * self._microbatch_weight

    def get_chunked_inputs(
        self, model_inputs, grpo_batch, start_idx, end_idx, origin_data=None
    ):
        """复用调查文本的已编码输入，由官方 collator 重建微批和 Qwen 位置。"""
        inputs, batch = super().get_chunked_inputs(
            model_inputs, grpo_batch, start_idx, end_idx
        )
        if self.is_multimodal and origin_data is not None:
            with self._template_context(self.template):
                encoded = [
                    dict(sample.encoded) for sample in origin_data[start_idx:end_idx]
                ]
                collated = self.template.data_collator(
                    encoded, padding_to=model_inputs["input_ids"].shape[1]
                )
            inputs.update(to_device(collated, self.accelerator.device))
            inputs.pop("labels", None)
        return inputs, batch

    def _postprocess_batch(self, samples, batch_encoded_inputs):
        """复用原生优势写入，并为 DEC 保存跨卡全组的步骤归一化系数。"""
        super()._postprocess_batch(samples, batch_encoded_inputs)
        if self.investigation_config["algorithm"] == "dec_grpo":
            scale = self.accelerator.num_processes / self._dec_sample_count
            for batch in batch_encoded_inputs:
                batch["_dec_step_scale"] = scale

    def _compute_advantages(self, samples, rewards_per_func, batch_encoded_inputs):
        """按独立采样等权归一化终局奖励，再加入已有 DEC 逐步信用。"""
        config = self.investigation_config
        if config["algorithm"] == "grpo":
            return super()._compute_advantages(
                samples, rewards_per_func, batch_encoded_inputs
            )
        rows = gather_object(
            [
                (
                    sample.prompt_id,
                    sample.request_id,
                    sample.rollout_infos["terminal_reward"],
                    sample.rollout_infos["step_credit"],
                )
                for sample in samples
            ]
        )
        groups = defaultdict(dict)
        self._dec_sample_count = len(rows)
        for prompt, request, reward, _ in rows:
            groups[prompt][request] = reward
        statistics = {
            prompt: (mean(group.values()), pstdev(group.values()))
            for prompt, group in groups.items()
        }
        mode = "train" if self.model.training else "eval"
        rewards = [reward for group in groups.values() for reward in group.values()]
        self._metrics[mode]["reward"].append(mean(rewards))
        self._metrics[mode]["reward_std"].append(
            mean(sd for _, sd in statistics.values())
        )
        self._metrics[mode]["frac_reward_zero_std"].append(
            mean(float(sd == 0) for _, sd in statistics.values())
        )
        self._logs["rewards"]["apt_investigation"].extend(
            reward for _, _, reward, _ in rows
        )
        values = [
            (reward - statistics[prompt][0]) / (statistics[prompt][1] + 1e-8)
            + config["lambda_dec"] * credit
            for prompt, _, reward, credit in rows
        ]
        return torch.tensor(values, device=self.accelerator.device, dtype=torch.float32)


multi_turns["apt_investigation"] = SwiftInvestigationScheduler
orms["apt_investigation"] = InvestigationReward
TrainerFactory.TRAINER_MAPPING["grpo"] = (
    "apt_detection_agent.learning.swift_plugin.InvestigationGRPOTrainer"
)
