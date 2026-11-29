"""基于调查反馈执行强化学习训练。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from apt_detection_agent.agent.factory import get_agent, get_environment, get_model
from apt_detection_agent.agent.runner import AgentRunner
from apt_detection_agent.environment.windows import EpisodeTask
from apt_detection_agent.learning.checkpoint import (
    archive_incomplete_group,
    optimizer_options,
    prepare_training,
    publish_checkpoint,
    run_training_cli,
    training_identity,
    validate_final_checkpoint,
)
from apt_detection_agent.learning.reward import advantages, score_run, trace_credit
from apt_detection_agent.utils.configuration import MethodPaths, SEED, context_settings
from apt_detection_agent.utils.runtime import (
    append_metrics,
    finite_loss,
    log_tqdm,
    plot_metrics,
    record_run,
    resume_metrics,
)
from apt_detection_agent.utils.storage import (
    atomic_json,
    file_hash,
    load_tensor_artifact,
)


def train(config):
    """复用调查循环采样，独立计算奖励并执行同策略 LoRA 更新。"""
    if {"context_tokens", "max_new_tokens"} & config.keys():
        raise ValueError(
            "所有模型的 context 预算统一配置在 configs/agent.yaml 的 defaults.context"
        )
    config["context"] = context_settings(config.get("context"))
    max_grad_norm = config.get("max_grad_norm", 1.0)
    if (
        isinstance(max_grad_norm, bool)
        or not isinstance(max_grad_norm, (int, float))
        or not math.isfinite(max_grad_norm)
        or max_grad_norm <= 0
    ):
        raise ValueError("max_grad_norm must be finite and positive")

    optimization = optimizer_options(config)

    if config["epochs"] < 1 or config["num_generations"] < 2:
        raise ValueError(
            "epochs must be positive and num_generations must be at least two"
        )
    if config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive")

    torch.manual_seed(SEED)

    identity = training_identity(
        config,
        files=("episode_manifest",),
        trees=("base_model_path", "sft_checkpoint"),
    )
    # 在创建模型之前验证全部输入身份与训练数据。
    episodes = [
        episode
        for episode in _load_training_episodes(config)
        if episode["task"]["partition"] == config["datasets_name"]
    ]
    identity["source_checkpoints"] = {
        e["source_checkpoint"]: file_hash(e["source_checkpoint"])
        for e in episodes
        if e.get("source_checkpoint")
    }
    prepared = prepare_training(config, identity)
    output = prepared.output
    paths = MethodPaths.from_method_directory(output)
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
        paths.results / "training_plan.json",
        {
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
        paths.results,
        stage="dec_grpo",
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
        resume_metrics(paths.logs, resume_version)

    def save_generation(step):
        """保存当前策略更新代际及训练曲线。"""

        def save(path):
            """写入适配器、分词器、优化器和随机状态。"""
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

        plot_metrics(paths.logs)
        return publish_checkpoint(output, step, identity, save)

    if resume_path is None:
        save_generation(0)
    final_checkpoint = resume_path
    # 按配置轮数顺序执行采样组、独立奖励与策略优化。
    for epoch in range(config.get("epochs", 2)):
        # 按预先确定的公开任务清单顺序训练；此处不读取测试标签。
        for episode_index, episode in enumerate(
            log_tqdm(episodes, f"RL epoch {epoch + 1} episodes", unit="episode")
        ):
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
                    }
                )
                runtime = {
                    **config,
                    "model_name": config.get(
                        "model_name", Path(config["base_model_path"]).name
                    ),
                    "policy": {
                        "kind": "local",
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

                reward = score_run(
                    run_dir, config["label_metadata"], episode["universe"]
                )
                atomic_json(run_dir / "hidden_reward.json", reward)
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
                paths.logs,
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
                output / "state.json",
                {
                    "epoch": epoch,
                    "episode_index": episode_index,
                    "policy_version": version,
                    "optimizer_steps": version,
                },
            )
    plot_metrics(paths.logs)
    validate_final_checkpoint(final_checkpoint)
    atomic_json(
        paths.results / "summary.json",
        {
            "completed_epochs": config["epochs"],
            "checkpoint_selection": "last",
            "split_role": "agent_train",
            "optimization_steps": version,
            "planned_optimization_steps": config["epochs"] * len(episodes),
            "checkpoint_path": str(final_checkpoint.resolve()),
        },
    )


def clipped_objective(
    logprobs,
    old_logprobs,
    reference_logprobs,
    advantage,
    mask,
    clip_epsilon=0.2,
    beta=0.01,
):
    """计算按有效输出 token 平均的裁剪策略目标及参考策略惩罚。"""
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


def token_logprobs(model, call):
    """用采样温度计算实际输出 token 的条件对数概率。"""
    ids = torch.tensor([call["input_ids"] + call["output_ids"]], device=model.device)
    start = len(call["input_ids"]) - 1
    logits = model(input_ids=ids).logits[0, start:-1] / call["temperature"]
    targets = ids[0, start + 1 :]
    return (
        torch.log_softmax(logits.float(), dim=-1).gather(1, targets[:, None]).squeeze(1)
    )


def _load_training_episodes(config):
    """读取训练任务并要求具备完整 SFT 检查点。"""
    episodes = json.loads(Path(config["episode_manifest"]).read_text())
    if (
        not episodes
        or not (Path(config["sft_checkpoint"]) / "training_manifest.json").is_file()
    ):
        raise ValueError("RL requires episodes and a completed SFT training manifest")
    return episodes


def main():
    """解析配置并启动强化学习。"""
    run_training_cli(train, "rl")


if __name__ == "__main__":
    main()
