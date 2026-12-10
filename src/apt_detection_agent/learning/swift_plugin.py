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

from apt_detection_agent.agent.factory import get_agent, get_context_builder, get_environment
from apt_detection_agent.agent.policy import ModelResponse, StatelessPolicy
from apt_detection_agent.agent.runner import AgentRunner
from apt_detection_agent.models.messages import CONTEXT_PROTOCOL, INVESTIGATION_PROTOCOL, parse_model_message, tools_for_context
from apt_detection_agent.models.templates import GenerationMetrics, training_messages, template_messages, template_options, generation_stops
from apt_detection_agent.models.qwen import native_tool_parser, native_reasoning_parser, native_tool_message
from apt_detection_agent.agent.trace import investigation_completed, run_metadata_path
from apt_detection_agent.environment.windows import EpisodeTask
from apt_detection_agent.learning.commands import training_paths
from apt_detection_agent.learning.reward import score_run, trace_credit
from apt_detection_agent.utils.configuration import context_settings, context_budgets, load_yaml, model_registry
from apt_detection_agent.utils.storage import atomic_json


class SwiftInvestigationScheduler(MultiTurnScheduler):
    """每个采样运行一个窗口片段，将实际决策上下文独立交回框架训练。"""

    def __init__(self, *args, **kwargs):
        """一次加载训练配置和模型容量信息，后续采样复用。"""
        super().__init__(*args, **kwargs)
        self.config = load_yaml(Path(os.environ["APT_SWIFT_CONFIG"]))
        self.model_config = AutoConfig.from_pretrained(self.config["model_path"], local_files_only=True)
        _, self.stop_words = generation_stops(self.tokenizer, self.model_config)
        parsers = model_registry()["local"]["policy"]["vllm"]
        self.tool_parser = native_tool_parser(parsers["tool_call_parser"], self.tokenizer)
        self.reasoning_parser = native_reasoning_parser(parsers["reasoning_parser"], self.tokenizer)

    async def run(self, infer_request, request_config, **kwargs):
        """由工作线程执行同步 Agent，并在当前事件循环请求框架推理引擎。"""
        runtime = load_yaml(Path(infer_request.data_dict["episode_path"]))
        runtime["context"] = context_budgets(context_settings(runtime.get("context")))
        task = EpisodeTask.model_validate({**runtime["task"], "run_id": infer_request.uuid})
        runtime["task"] = task.model_dump()
        output = training_paths(self.config).runtime / "rollouts" / task.run_id
        builder = get_context_builder(runtime, self.tokenizer, self.model_config)
        runtime["context"]["max_output_tokens"] = builder.model_context["max_output_tokens"]
        policy = SwiftRolloutPolicy(self, infer_request, request_config, asyncio.get_running_loop(), runtime, kwargs)
        env = await asyncio.to_thread(get_environment, runtime["environment"], task)
        agent = await asyncio.to_thread(get_agent, runtime, env=env, policy=policy, output=output, builder=builder, filter_agent_gpu=self.config.get("filter_agent_gpu"))
        run = await asyncio.to_thread(AgentRunner(agent).run, task)
        manifest = json.loads(run_metadata_path(output).read_text())
        if investigation_completed(manifest):
            reward = await asyncio.to_thread(score_run, output, self.config["label_metadata"], scope="segment_new_nodes")
            credit = trace_credit(run, reward, **self.config["credit"])
        else:
            reward = {"terminal_reward": self.config["failure_reward"], "scope": "segment_new_nodes"}
            credit = {"normalized": [0.0] * len(policy.outputs)}
        atomic_json(output / "results/agent/reward.json", {"reward": reward, "credit": credit})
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
        thinking = runtime["context"]["tokenizer"]["chat_template_kwargs"]["enable_thinking"]
        self.thinking_end_ids = scheduler.tokenizer.encode("</think>", add_special_tokens=False) if thinking else ()

    def act(self, context):
        """发送真实输入，训练仅监督调查响应，摘要和复核独立留痕。"""
        self.last_raw_response = None
        request = RolloutInferRequest(
            messages=template_messages(context["messages"]),
            uuid=self.request.uuid,
            tools=tools_for_context(context),
            chat_template_kwargs=template_options(self.runtime["context"]["tokenizer"]["chat_template_kwargs"], context.get("thinking")),
        )
        config = deepcopy(self.request_config)
        config.max_tokens = context.get("max_output_tokens", self.runtime["context"]["max_output_tokens"])
        config.stop = list(dict.fromkeys([*(config.stop or []), *self.scheduler.stop_words]))
        config.return_details = True
        response = asyncio.run_coroutine_threadsafe(
            self.scheduler.infer_engine.infer_async(request, config, **self.infer_kwargs), self.loop
        ).result()
        choice = response.choices[0]
        provider_response_id = response.id
        raw = asdict(response)
        self.last_raw_response = raw
        message = raw["choices"][0]["message"]
        message = native_tool_message(
            self.scheduler.tool_parser,
            message,
            request.tools,
            reasoning_parser=self.scheduler.reasoning_parser if request.chat_template_kwargs["enable_thinking"] else None,
            finish_reason=choice.finish_reason,
        )
        response.id = self.request.uuid
        ids = None
        if request.tools is not None:
            ids, mask = self.scheduler.get_response_token_data(request, choice)
            self.outputs.append(
                RolloutOutput(
                    response=response,
                    messages=training_messages(request.messages, raw, response_token_ids=ids),
                    response_token_ids=[ids],
                    response_loss_mask=[mask],
                    rollout_infos={"num_turns": 1, "tools": request.tools, "chat_template_kwargs": request.chat_template_kwargs},
                )
            )
        usage = asdict(response.usage)
        metrics = GenerationMetrics(request.chat_template_kwargs["enable_thinking"], self.thinking_end_ids)
        metrics.observe(choice.token_ids)
        return ModelResponse(
            decision=parse_model_message(
                message,
                choice.finish_reason,
                summary=request.tools is None,
            ),
            raw_response=raw,
            native_message=message,
            token_trace=({"response_prefix_ids": ids[:len(ids) - len(choice.token_ids)]} if ids is not None else None),
            usage={"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": len(choice.token_ids), **metrics.usage()},
            provider_metadata={"finish_reason": choice.finish_reason, "provider_response_id": provider_response_id},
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
        reference = {"investigation_protocol": INVESTIGATION_PROTOCOL, "context_protocol": CONTEXT_PROTOCOL, "training_config": str(Path(os.environ["APT_SWIFT_CONFIG"]).resolve()), "optimizer_step": self.state.global_step}
        for request in requests:
            request.data_dict["policy_ref"] = reference
        return requests

    def _postprocess_rollout_outputs(self, samples, outputs):
        """复用框架样本展开，再把逐步工具和模板选项交给原生训练编码。"""
        samples = super()._postprocess_rollout_outputs(samples, outputs)
        for sample in samples:
            sample.tools = sample.rollout_infos.pop("tools")
            sample.extra["chat_template_kwargs"] = sample.rollout_infos.pop("chat_template_kwargs")
        return samples

    def training_step(self, model, inputs, num_items_in_batch=None):
        """逐微批调用官方前反向，梯度累积和参数更新仍由原生训练循环管理。"""
        started = time.perf_counter()
        prepared = super()._prepare_inputs(inputs)
        size = prepared["grpo_batch"].seq_lengths.shape[0]
        limit = self.args.per_device_train_batch_size
        chunks = max((count + limit - 1) // limit for count in gather_object([size]))
        width = (size + chunks - 1) // chunks
        step_scale = (
            prepared.get("_dec_step_scale", 1 / (size * self.current_gradient_accumulation_steps))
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
                self._training_microbatch = {"model_inputs": model_inputs, "grpo_batch": grpo_batch}
                self._microbatch_weight = count * step_scale
                total_loss += TransformersTrainer.training_step(self, model, self._training_microbatch, num_items_in_batch)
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

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """缩放原生 GRPO 损失；DEC 在整个采样组内对调查步骤等权。"""
        loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        return loss * self._microbatch_weight

    def get_chunked_inputs(self, model_inputs, grpo_batch, start_idx, end_idx, origin_data=None):
        """复用调查文本的已编码输入，由官方 collator 重建微批和 Qwen 位置。"""
        inputs, batch = super().get_chunked_inputs(model_inputs, grpo_batch, start_idx, end_idx)
        if self.is_multimodal and origin_data is not None:
            with self._template_context(self.template):
                encoded = [dict(sample.encoded) for sample in origin_data[start_idx:end_idx]]
                collated = self.template.data_collator(encoded, padding_to=model_inputs["input_ids"].shape[1])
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
            return super()._compute_advantages(samples, rewards_per_func, batch_encoded_inputs)
        rows = gather_object(
            [
                (sample.prompt_id, sample.request_id, sample.rollout_infos["terminal_reward"], sample.rollout_infos["step_credit"])
                for sample in samples
            ]
        )
        groups = defaultdict(dict)
        self._dec_sample_count = len(rows)
        for prompt, request, reward, _ in rows:
            groups[prompt][request] = reward
        statistics = {prompt: (mean(group.values()), pstdev(group.values())) for prompt, group in groups.items()}
        mode = "train" if self.model.training else "eval"
        rewards = [reward for group in groups.values() for reward in group.values()]
        self._metrics[mode]["reward"].append(mean(rewards))
        self._metrics[mode]["reward_std"].append(mean(sd for _, sd in statistics.values()))
        self._metrics[mode]["frac_reward_zero_std"].append(mean(float(sd == 0) for _, sd in statistics.values()))
        self._logs["rewards"]["apt_investigation"].extend(reward for _, _, reward, _ in rows)
        values = [
            (reward - statistics[prompt][0]) / (statistics[prompt][1] + config["advantage_epsilon"]) + config["lambda_dec"] * credit
            for prompt, _, reward, credit in rows
        ]
        return torch.tensor(values, device=self.accelerator.device, dtype=torch.float32)


multi_turns["apt_investigation"] = SwiftInvestigationScheduler
orms["apt_investigation"] = InvestigationReward
TrainerFactory.TRAINER_MAPPING["grpo"] = "apt_detection_agent.learning.swift_plugin.InvestigationGRPOTrainer"
