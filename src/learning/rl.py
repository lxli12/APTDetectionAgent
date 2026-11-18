"""基于调查反馈执行强化学习训练。"""

# 模块关系：训练链路：任务／轨迹输入 → 本模块的生成、筛选、分词或优化 → 可恢复训练产物；复用同一调查接口，标签评价与模型输入分开。

from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json
import math
import subprocess
import time

import torch
import yaml

from apt_agent.factory import get_agent, get_environment, get_model
from apt_agent.loop import AgentRunner
from env.schemas import EpisodeTask
from learning.dec_grpo import advantages, trace_credit
from learning.training_state import (
    archive_incomplete_group,
    optimizer_options,
    prepare_training,
    publish_checkpoint,
    training_identity,
    validate_final_checkpoint,
)
from runtime_metrics import (
    append_metrics,
    finite_loss,
    plot_metrics,
    record_run,
    resume_metrics,
)
from storage import atomic_json, file_hash, load_tensor_artifact

# 根据独立评估信号计算证据信用、组内优势和裁剪优化目标。


# ── 常规策略优化目标 ──
# 用途：计算带令牌掩码、概率比裁剪及参考策略约束的损失。
# 输入：logprobs：当前策略、采样旧策略和参考策略的 token 对数概率。
#       old_logprobs：当前策略、采样旧策略和参考策略的 token 对数概率。
#       reference_logprobs：当前策略、采样旧策略和参考策略的 token 对数概率。
#       advantage：当前样本的优势值。
#       mask：选择有效行或边的布尔掩码。
#       clip_epsilon：策略概率比率裁剪范围；默认 0.2。
#       beta：原生损失中的加权系数；默认 0.01。
# 返回：-((torch.minimum(unclipped, clipped) - beta * kl) * selected).sum() /
# selected.sum()。
def clipped_objective(
    logprobs,
    old_logprobs,
    reference_logprobs,
    advantage,
    mask,
    clip_epsilon=0.2,
    beta=0.01,
):

    ratio = torch.exp(logprobs - old_logprobs)
    unclipped = ratio * advantage
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantage
    # 用参考与当前策略的对数概率差构造非负采样惩罚。
    log_ratio = reference_logprobs - logprobs
    kl = torch.exp(log_ratio) - log_ratio - 1
    selected = mask.to(logprobs.dtype)
    if selected.sum() == 0:
        raise ValueError("no trainable assistant tokens")
    return (
        -((torch.minimum(unclipped, clipped) - beta * kl) * selected).sum()
        / selected.sum()
    )


# 执行真实在线采样、独立奖励评估与 DEC-GRPO LoRA 优化。


# 用途：计算模型对已采样输出令牌的条件对数概率。
# 输入：model：神经网络模型或服务端模型标识；具体类型由当前适配器决定。
#       call：工具名与参数组成的调用对象。
# 返回：torch.log_softmax(logits.float(), dim=-1).gather(1, targets[:,
# None]).squeeze(1)。
def token_logprobs(model, call):

    ids = torch.tensor([call["input_ids"] + call["output_ids"]], device=model.device)
    start = len(call["input_ids"]) - 1
    logits = model(input_ids=ids).logits[0, start:-1] / call["temperature"]
    targets = ids[0, start + 1 :]
    return (
        torch.log_softmax(logits.float(), dim=-1).gather(1, targets[:, None]).squeeze(1)
    )


# ── 采样任务计划 ──
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       episodes：训练或生成使用的任务配置序列。
# 返回：tasks。
# 调用关系：供调用方预先登记允许任务的辅助入口；train 自身按 episodes/epoch/generation 执行，不调用本函数。
def planned_worker_tasks(config, episodes):
    """训练前展开协调器允许的完整任务集合，执行时不动态改写任务。"""

    tasks = []
    for epoch in range(config.get("epochs", 2)):
        for index, episode in enumerate(episodes):
            for generation in range(config.get("num_generations", 4)):
                tasks.append(
                    EpisodeTask.model_validate(
                        {
                            **episode["task"],
                            "run_id": f"rl-e{epoch}-p{index}-g{generation}",
                            "seed": episode["task"].get("seed", 0),
                        }
                    ).model_dump()
                )
    return tasks


# 校验冻结训练输入后执行采样、奖励计算和策略更新。
# 用途：读取 RL 任务并核对训练任务。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：episodes。
def _load_training_episodes(config):
    episodes = json.loads(Path(config["episode_manifest"]).read_text())
    if (
        not episodes
        or not (Path(config["sft_checkpoint"]) / "training_manifest.json").is_file()
    ):
        raise ValueError("RL requires episodes and a completed SFT training manifest")
    return episodes


# ── RL 采样、DEC 优势与优化更新 ──
# 用途：数据完成校验后装配模型、恢复检查点并执行训练。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：None；具体状态／文件更新见下方执行步骤。
def train(config):
    if {"context_tokens", "max_new_tokens"} & config.keys():
        raise ValueError(
            "configure RL token limits in context.max_input_tokens/max_output_tokens"
        )
    max_grad_norm = config.get("max_grad_norm", 1.0)
    if (
        isinstance(max_grad_norm, bool)
        or not isinstance(max_grad_norm, (int, float))
        or not math.isfinite(max_grad_norm)
        or max_grad_norm <= 0
    ):
        raise ValueError("max_grad_norm must be finite and positive")

    optimization = optimizer_options(config)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from peft import PeftModel

    if config["epochs"] < 1 or config["num_generations"] < 2:
        raise ValueError(
            "epochs must be positive and num_generations must be at least two"
        )
    if config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive")

    torch.manual_seed(config["seed"])

    identity = training_identity(
        config,
        files=("episode_manifest",),
        trees=("base_model_path", "sft_checkpoint"),
    )
    # 在创建模型之前验证全部输入身份与训练数据。
    episodes = _load_training_episodes(config)
    identity["source_checkpoints"] = {
        e["source_checkpoint"]: file_hash(e["source_checkpoint"])
        for e in episodes
        if e.get("source_checkpoint")
    }
    prepared = prepare_training(config, identity)
    output = prepared.output
    resume_path = prepared.resume_path
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model_path"],
        local_files_only=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        config["base_model_path"],
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(config.get("device", "cuda"))
    model = PeftModel.from_pretrained(
        base,
        resume_path or config["sft_checkpoint"],
        is_trainable=True,
    )
    # 参考策略固定为 SFT 权重，不参加优化，也不承担奖励评判。
    reference_base = AutoModelForCausalLM.from_pretrained(
        config["base_model_path"],
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(config.get("device", "cuda"))
    reference = PeftModel.from_pretrained(
        reference_base,
        config["sft_checkpoint"],
        is_trainable=False,
    ).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"],
        **optimization,
    )
    if not episodes:
        raise ValueError("empty episode manifest")
    if any(e["task"]["split_role"] != "agent_train" for e in episodes):
        raise ValueError("RL cannot use Agent-Test")
    atomic_json(
        output / "frozen_training_config.json",
        {
            **config,
            "world_size": 1,
            "total_episode_instances": config["epochs"] * len(episodes),
            "total_rollouts": config["epochs"]
            * config["num_generations"]
            * len(episodes),
            "optimization_steps": config["epochs"] * len(episodes),
        },
    )
    version = 0
    resume_version = 0
    if config.get("resume_from"):
        saved = load_tensor_artifact(
            resume_path / "optimizer_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        resume_version = saved["version"]
        if resume_version != prepared.resume_manifest[
            "step"
        ] or not 0 <= resume_version <= config["epochs"] * len(episodes):
            raise ValueError("optimizer generation mismatch")
        if torch.cuda.is_available() and saved.get("cuda_rng"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])

    record_run(
        output / "training",
        config,
        stage="dec_grpo",
        identity=identity,
        resolved={
            "optimizer": optimizer.defaults,
            "world_size": 1,
            "dtype": "bfloat16",
            "max_grad_norm": max_grad_norm,
            "clip_epsilon": config.get("clip_epsilon", 0.2),
            "beta": config.get("beta", 0.01),
            "temperature": config.get("temperature", 0.7),
            "context": config.get("context", {}),
        },
    )
    if resume_path is not None:
        resume_metrics(output / "training", resume_version)

    # 用途：为当前优化步发布可恢复的完整训练代际。
    # 输入：step：训练更新步或轮次。
    # 返回：publish_checkpoint(output, step, identity, save)。
    def save_generation(step):
        # 用途：保存当前状态或训练检查点，供后续恢复／发布消费。
        # 输入：path：待读取、写入或核验的路径。
        # 返回：None；具体状态／文件更新见下方执行步骤。
        def save(path):
            model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None
                    ),
                    "version": step,
                },
                path / "optimizer_state.pt",
            )

        plot_metrics(output / "training")
        return publish_checkpoint(output, step, identity, save)

    if resume_path is None:
        save_generation(0)
    final_checkpoint = resume_path
    # 按配置轮数顺序执行采样组、独立奖励与策略优化。
    for epoch in range(config.get("epochs", 2)):
        # 按预先确定的公开任务清单顺序训练；此处不读取测试标签。
        for episode_index, episode in enumerate(episodes):
            if version < resume_version:
                version += 1
                continue
            # 由实际可训练 LoRA 参数计算策略身份，避免仅依赖版本编号。

            h = hashlib.sha256()
            h.update(identity["trees"]["base_model_path"].encode())
            for name, param in model.named_parameters():
                if param.requires_grad:
                    h.update(name.encode())
                    h.update(param.detach().float().cpu().numpy().tobytes())
            policy_hash = "sha256:" + h.hexdigest()
            with (output / "policy_versions.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "version": version,
                            "policy_hash": policy_hash,
                            "epoch": epoch,
                            "episode_index": episode_index,
                        }
                    )
                    + "\n"
                )
            archive_incomplete_group(
                output,
                [
                    f"rl-e{epoch}-p{episode_index}-g{g}"
                    for g in range(config.get("num_generations", 4))
                ],
                policy_hash,
            )
            runs = []
            calls = []
            rewards = []
            credits = []
            for generation in range(config.get("num_generations", 4)):
                task = EpisodeTask.model_validate(
                    {
                        **episode["task"],
                        "run_id": f"rl-e{epoch}-p{episode_index}-g{generation}",
                        "seed": episode["task"].get("seed", 0),
                    }
                )
                runtime = {
                    **config,
                    "policy": {
                        "kind": "local",
                        "seed": config["seed"]
                        + version * config["num_generations"]
                        + generation,
                        "temperature": config.get("temperature", 0.7),
                    },
                }
                policy, builder = get_model(
                    runtime, resources=(model, tokenizer, policy_hash)
                )
                env = get_environment(episode["environment"], task)
                run_dir = output / "rollouts" / task.run_id
                agent = get_agent(
                    runtime, env=env, policy=policy, output=run_dir, builder=builder
                )
                run = AgentRunner(agent=agent).run(
                    task, source_checkpoint=episode.get("source_checkpoint")
                )
                # 独立评价进程接收轨迹产物；训练器通过已配置的 RPC 命令
                # 获取奖励，不导入私有标签加载器或直接读取标签文件。
                reward_path = run_dir / "hidden_reward.json"
                command = config["evaluator_command"]
                if (
                    "evaluation" not in command
                    or "client" not in command
                    or "--socket" not in command
                    or "--evaluator-uid" not in command
                ):
                    raise ValueError(
                        "trainer must use the isolated evaluator RPC client"
                    )
                subprocess.run(
                    command + ["--run", str(run_dir), "--output", str(reward_path)],
                    check=True,
                )
                reward = json.loads(reward_path.read_text())
                if (
                    reward.get("run_id") != task.run_id
                    or reward.get("policy_hash") != policy_hash
                ):
                    raise ValueError("reward resource mismatch")
                credit = trace_credit(
                    run,
                    reward,
                    **{
                        key: config[key]
                        for key in ("H", "kappa", "alpha", "gamma", "credit_clip")
                    },
                )
                runs.append(run)
                calls.append(policy.calls)
                rewards.append(reward["terminal_reward"])
                credits.append(credit["normalized"])
                atomic_json(
                    run_dir / "rewards_and_credits.json",
                    {"reward": reward, "credit": credit, "policy_hash": policy_hash},
                )
            call_advantages = advantages(
                rewards,
                credits,
                lambda_dec=config["lambda_dec"],
            )
            started = time.perf_counter()
            optimizer.zero_grad()
            model.eval()  # 关闭随机失活，使新旧策略概率比可比较。
            call_count = sum(len(c) for c in calls)
            if not call_count:
                raise ValueError("rollout group contains no trainable assistant calls")
            total_loss = 0.0
            for group, advs in zip(calls, call_advantages):
                if len(group) != len(advs):
                    raise ValueError("generation/action alignment mismatch")
                for call, adv in zip(group, advs):
                    if call["policy_hash"] != policy_hash:
                        raise ValueError("off-policy rollout reuse")
                    current = token_logprobs(model, call)
                    with torch.no_grad():
                        ref = token_logprobs(reference, call)
                    old = torch.tensor(call["old_logprobs"], device=current.device)
                    loss = (
                        clipped_objective(
                            current,
                            old,
                            ref,
                            adv,
                            torch.ones_like(current),
                            config.get("clip_epsilon", 0.2),
                            config.get("beta", 0.01),
                        )
                        / call_count
                    )
                    total_loss += finite_loss(loss)
                    loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_grad_norm,
                error_if_nonfinite=True,
            )
            optimizer.step()
            version += 1
            append_metrics(
                output / "training",
                {
                    "algorithm": "dec_grpo",
                    "epoch": epoch,
                    "step": version,
                    "episode_index": episode_index,
                    "loss": total_loss,
                    "gradient_norm": float(grad_norm),
                    "assistant_calls": call_count,
                    "reward_mean": sum(rewards) / len(rewards),
                    "reward_min": min(rewards),
                    "reward_max": max(rewards),
                    "nonzero_credit_calls": sum(
                        c != 0 for group in credits for c in group
                    ),
                    "nonzero_advantage_calls": sum(
                        a != 0 for group in call_advantages for a in group
                    ),
                    "optimizer_wall_seconds": time.perf_counter() - started,
                    "rollout_policy_hash": policy_hash,
                },
            )
            final_checkpoint = save_generation(version)
            atomic_json(
                output / "training/state.json",
                {
                    "epoch": epoch,
                    "episode_index": episode_index,
                    "policy_version": version,
                    "optimizer_steps": version,
                },
            )
    plot_metrics(output / "training")
    validate_final_checkpoint(final_checkpoint)
    atomic_json(
        output / "training/summary.json",
        {
            "completed_epochs": config["epochs"],
            "checkpoint_selection": "last",
            "split_role": "agent_train",
            "optimization_steps": version,
            "planned_optimization_steps": config["epochs"] * len(episodes),
            "checkpoint_path": str(final_checkpoint.resolve()),
        },
    )


# 用途：读取 YAML 训练配置并启动 DEC-GRPO。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：None；具体状态／文件更新见下方执行步骤。
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()

    train(yaml.safe_load(Path(a.config).read_text()))


if __name__ == "__main__":
    main()
