"""监督微调的数据加载、训练和模型保存。"""

# 模块关系：训练链路：任务／轨迹输入 → 本模块的生成、筛选、分词或优化 → 可恢复训练产物；复用同一调查接口，标签评价与模型输入分开。

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse
import json
import math
import random
import time

import yaml

from learning.sft_dataset import tokenize_target
from learning.training_state import (
    optimizer_options,
    prepare_training,
    publish_checkpoint,
    training_identity,
    validate_final_checkpoint,
)
from learning.trajectory_generation.filter import verify_corpus_review
from runtime_metrics import (
    append_metrics,
    finite_loss,
    plot_metrics,
    record_run,
    resume_metrics,
)
from storage import atomic_json, file_hash, load_tensor_artifact

# 以原子代际检查点保存模型、优化器状态和固定训练身份。


# 用途：按数据来源均衡排列训练样本索引，避免单一来源连续占满训练。
# 输入：samples：待处理训练样本或统计测量值集合。
#       seed：实验随机种子。
# 返回：output。
def balanced_order(samples, seed):
    rng = random.Random(seed)
    hierarchy = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample in samples:
        hierarchy[sample["primary_type"]][sample["task_family_id"]][
            sample["trajectory_id"]
        ].append(sample)
    # 依次平衡类别、任务族、轨迹和决策；每轮抽样数等于语料决策数。
    output = []
    for _ in range(len(samples)):
        primary = rng.choice(sorted(hierarchy))
        family = rng.choice(sorted(hierarchy[primary]))
        trajectory = rng.choice(sorted(hierarchy[primary][family]))
        output.append(rng.choice(hierarchy[primary][family][trajectory]))
    return output


# 校验语料和冻结配置，执行 SFT 并发布最后检查点。
# 用途：读取已发布 SFT 样本并核对语料、划分与知识身份。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：samples。
def _load_training_samples(config):
    corpus = json.loads(Path(config["corpus_manifest"]).read_text())

    verify_corpus_review(corpus)
    if (
        not corpus.get("complete")
        or not corpus.get("all_programmatically_verified")
        or corpus.get("split_roles") != ["agent_train"]
    ):
        raise ValueError("corpus is not released for training")
    if corpus.get("decisions_hash") != file_hash(config["dataset"]):
        raise ValueError("decision dataset differs from released corpus")
    if config.get("corpus_manifest_hash") and config[
        "corpus_manifest_hash"
    ] != file_hash(config["corpus_manifest"]):
        raise ValueError("corpus manifest changed")
    samples = [
        json.loads(line) for line in Path(config["dataset"]).read_text().splitlines()
    ]
    if not samples or not all(s.get("verified") for s in samples):
        raise ValueError("SFT requires accepted verified decision samples")
    return samples


# ── SFT 模型装配与优化 ──
# 用途：数据完成校验后装配模型、恢复检查点并执行训练。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：None；具体状态／文件更新见下方执行步骤。
def train(config):
    max_grad_norm = config.get("max_grad_norm", 1.0)
    if (
        isinstance(max_grad_norm, bool)
        or not isinstance(max_grad_norm, (int, float))
        or not math.isfinite(max_grad_norm)
        or max_grad_norm <= 0
    ):
        raise ValueError("max_grad_norm must be finite and positive")

    optimization = optimizer_options(config)

    import torch

    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    from peft import LoraConfig, get_peft_model, PeftModel

    if config["epochs"] < 1 or config["learning_rate"] <= 0:
        raise ValueError("epochs and learning_rate must be positive")
    if config.get("eval_dataset") is not None:
        raise ValueError(
            "this SFT trainer does not implement validation dataset evaluation"
        )
    # 初始化随机数状态；目标为 random。
    random.seed(config["seed"])
    # 设置张量采样种子；目标为 torch。
    torch.manual_seed(config["seed"])
    # 在创建模型之前验证全部输入身份与训练数据。
    samples = _load_training_samples(config)

    identity = training_identity(
        config,
        files=("dataset", "corpus_manifest"),
        trees=("model_path",),
    )
    prepared = prepare_training(config, identity)
    out = prepared.output
    resume_path = prepared.resume_path
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_path"],
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config["model_path"],
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(config.get("device", "cuda"))
    if config.get("resume_from"):
        model = PeftModel.from_pretrained(model, resume_path, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=config["lora_rank"],
                lora_alpha=config["lora_alpha"],
                target_modules=config["target_modules"],
                task_type="CAUSAL_LM",
            ),
        )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    lengths = []
    for s in samples:
        row = tokenize_target(s, tokenizer, 10**9)
        lengths.append(len(row["input_ids"]))
    sequence_length = min(
        sorted(lengths)[
            max(0, math.ceil(config.get("length_quantile", 0.99) * len(lengths)) - 1)
        ],
        config.get("max_sequence_length", 32768),
    )
    eligible = [s for s, n in zip(samples, lengths) if n <= sequence_length]
    if not eligible:
        raise ValueError("no full-prefix samples fit")
    batch = config.get("effective_global_batch_size", 16)
    if type(batch) is not int or batch < 1:
        raise ValueError("effective_global_batch_size must be a positive integer")
    total_steps = config["epochs"] * math.ceil(len(eligible) / batch)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], **optimization
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.get("warmup_steps", 0),
        num_training_steps=total_steps,
    )
    atomic_json(
        out / "training_manifest.json",
        {
            "samples": len(samples),
            "eligible_samples": len(eligible),
            "excluded_over_p99": len(samples) - len(eligible),
            "sequence_length": sequence_length,
            "epochs": config["epochs"],
            "optimizer_steps": total_steps,
            "warmup_steps": config.get("warmup_steps", 0),
            "world_size": 1,
            "gradient_accumulation": batch,
            "seed": config["seed"],
            "dataset_hash": file_hash(config["dataset"]),
            "corpus_manifest_hash": file_hash(config["corpus_manifest"]),
            "checkpoint_selection": "last",
        },
    )
    step = 0
    resume_step = 0
    if config.get("resume_from"):
        saved = load_tensor_artifact(
            resume_path / "optimizer_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        if torch.cuda.is_available() and saved.get("cuda_rng"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        resume_step = saved["step"]
        if (
            resume_step != prepared.resume_manifest["step"]
            or not 0 <= resume_step <= total_steps
        ):
            raise ValueError("optimizer generation mismatch")

    record_run(
        out / "training",
        config,
        stage="sft",
        identity=identity,
        resolved={
            "optimizer": optimizer.defaults,
            "world_size": 1,
            "dtype": "bfloat16",
            "gradient_checkpointing": True,
            "max_grad_norm": max_grad_norm,
            "effective_global_batch_size": batch,
            "sequence_length": sequence_length,
            "scheduler": "linear",
            "warmup_steps": config.get("warmup_steps", 0),
            "total_steps": total_steps,
        },
    )
    if resume_path is not None:
        resume_metrics(out / "training", resume_step)

    # 用途：为当前 SFT 优化步发布完整恢复检查点。
    # 输入：step：训练更新步或轮次。
    # 返回：publish_checkpoint(out, step, identity, save)。
    def save_generation(step):
        # 用途：保存当前状态或训练检查点，供后续恢复／发布消费。
        # 输入：path：待读取、写入或核验的路径。
        # 返回：None；具体状态／文件更新见下方执行步骤。
        def save(path):
            model.save_pretrained(path)
            atomic_json(
                path / "training_manifest.json",
                json.loads((out / "training_manifest.json").read_text()),
            )
            tokenizer.save_pretrained(path)
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": step,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None
                    ),
                },
                path / "optimizer_state.pt",
            )

        plot_metrics(out / "training")
        return publish_checkpoint(out, step, identity, save)

    if resume_path is None:
        save_generation(0)
    final_checkpoint = resume_path
    model.train()
    # 按配置轮数平衡采样训练，并在更新后保存恢复状态。
    for epoch in range(config["epochs"]):
        order = balanced_order(eligible, config["seed"] + epoch)
        for begin in range(0, len(order), batch):
            if step < resume_step:
                step += 1
                continue
            group = order[begin : begin + batch]
            started = time.perf_counter()
            optimizer.zero_grad()
            weight_sum = sum(s["weight"] for s in group)
            if not math.isfinite(weight_sum) or any(
                not math.isfinite(s["weight"]) or s["weight"] <= 0 for s in group
            ):
                raise ValueError("SFT sample weights must be positive and finite")
            weighted_loss = 0.0
            target_tokens = 0
            for sample in group:
                row = tokenize_target(sample, tokenizer, sequence_length)
                ids = torch.tensor([row["input_ids"]], device=model.device)
                labels = torch.tensor([row["labels"]], device=model.device)
                loss = model(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    labels=labels,
                ).loss
                weighted_loss += finite_loss(loss) * sample["weight"] / weight_sum
                target_tokens += sum(label != -100 for label in row["labels"][1:])
                (loss * sample["weight"] / weight_sum).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_grad_norm,
                error_if_nonfinite=True,
            )
            learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            step += 1
            append_metrics(
                out / "training",
                {
                    "algorithm": "sft",
                    "epoch": epoch,
                    "step": step,
                    "weighted_loss": weighted_loss,
                    "gradient_norm": float(grad_norm),
                    "learning_rate": learning_rate,
                    "samples": len(group),
                    "target_tokens": target_tokens,
                    "wall_seconds": time.perf_counter() - started,
                },
            )
            atomic_json(
                out / "training/state.json",
                {"epoch": epoch, "step": step, "total_steps": total_steps},
            )
            if step % config.get("checkpoint_interval", 100) == 0:
                final_checkpoint = save_generation(step)
        # 续跑可能跳过完整的早期轮次；仅在本次真正更新后发布新代际，
        # 避免把较新模型和优化器写到较早步号，即使输出目录是新建的。

        if step > resume_step or resume_path is None:
            final_checkpoint = save_generation(step)
    plot_metrics(out / "training")
    validate_final_checkpoint(final_checkpoint)
    atomic_json(
        out / "training/summary.json",
        {
            "completed_epochs": config["epochs"],
            "checkpoint_selection": "last",
            "split_role": "agent_train",
            "optimization_steps": step,
            "planned_optimization_steps": total_steps,
            "checkpoint_path": str(final_checkpoint.resolve()),
        },
    )


# 用途：读取 YAML 训练配置并启动 SFT。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：None；具体状态／文件更新见下方执行步骤。
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()

    train(yaml.safe_load(Path(a.config).read_text()))


if __name__ == "__main__":
    main()
