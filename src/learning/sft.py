"""监督微调的数据加载、训练和模型保存。"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse
import json
import math
import os
import random
import shutil
import tempfile
import time
import uuid

import yaml

from runtime_metrics import (
    append_metrics,
    finite_loss,
    plot_metrics,
    record_run,
    resume_metrics,
)
from storage import atomic_json, digest, file_hash, load_tensor_artifact

# 以原子代际检查点保存模型、优化器状态和固定训练身份。


# 计算非空资源目录内全部文件的联合指纹。
def tree_identity(root):
    root = Path(root).resolve()
    files = {
        str(p.relative_to(root)): file_hash(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    if not files:
        raise ValueError("empty training resource tree")
    return digest(files)


# 计算排除输出与恢复路径后的训练输入身份。
def training_identity(config, files=(), trees=()):
    fixed = {k: v for k, v in config.items() if k not in {"resume_from", "output"}}
    return {
        "config_hash": digest(fixed),
        "files": {key: file_hash(config[key]) for key in files},
        "trees": {key: tree_identity(config[key]) for key in trees},
    }


# 将输出目录绑定到固定输入并拒绝错误的重复启动。
def bind_output(output, identity, resuming):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "training_identity.json"
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError("training inputs changed")
    if not resuming and (
        (root / "recovery.json").exists()
        or (root / "rollouts").exists()
        or any((root / "checkpoints").glob("step-*/READY"))
    ):
        raise ValueError(
            "existing training requires an explicit verified resume checkpoint"
        )
    atomic_json(path, identity)
    return root


# 校验恢复指针、完整代际清单及训练身份。
def verify_checkpoint(path, identity):
    path = Path(path)
    if path.is_file():
        pointer = json.loads(path.read_text())
        path = Path(pointer["path"])
        if file_hash(path / "checkpoint_manifest.json") != pointer["manifest_hash"]:
            raise ValueError("recovery pointer changed")
        # A crash may commit a generation before publishing its pointer.
        # Completed sibling generations are authoritative; pending dirs are ignored.
        completed = []
        for candidate in path.parent.glob("step-*"):
            if (candidate / "READY").is_file():
                verified, meta = verify_checkpoint(candidate, identity)
                completed.append((meta["step"], verified))
        if completed:
            path = max(completed, key=lambda item: item[0])[1]
    manifest = json.loads((path / "checkpoint_manifest.json").read_text())
    if not (path / "READY").is_file() or manifest["identity"] != identity:
        raise ValueError("checkpoint identity or completion mismatch")
    actual = {
        str(p.relative_to(path)): file_hash(p)
        for p in path.rglob("*")
        if p.is_file() and p.name not in {"checkpoint_manifest.json", "READY"}
    }
    if actual != manifest["checksums"]:
        raise ValueError("checkpoint files changed or incomplete")
    return path, manifest


# 保存临时代际并原子发布检查点和恢复指针。
def publish_checkpoint(output, step, identity, save):
    root = Path(output).resolve()
    directory = root / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"step-{step:08d}"
    # 复用已校验代际，或在临时目录完整保存后发布新代际。
    if target.exists():
        verify_checkpoint(target, identity)
    else:
        temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=directory))
        try:
            save(temporary)
            checksums = {
                str(p.relative_to(temporary)): file_hash(p)
                for p in temporary.rglob("*")
                if p.is_file()
            }
            if not checksums:
                raise ValueError("empty checkpoint")
            atomic_json(
                temporary / "checkpoint_manifest.json",
                {"step": step, "identity": identity, "checksums": checksums},
            )
            (temporary / "READY").write_text("complete\n")
            for p in temporary.rglob("*"):
                if p.is_file():
                    with p.open("rb") as f:
                        os.fsync(f.fileno())
            handle = os.open(temporary, os.O_RDONLY)
            try:
                os.fsync(handle)
            finally:
                os.close(handle)
            os.replace(temporary, target)
            handle = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(handle)
            finally:
                os.close(handle)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    atomic_json(
        root / "recovery.json",
        {
            "path": str(target),
            "manifest_hash": file_hash(target / "checkpoint_manifest.json"),
        },
    )
    return target


# 归档未完成的采样组，保留中断尝试来源。
def archive_incomplete_group(output, run_ids, policy_hash):
    root = Path(output)
    existing = [
        root / "rollouts" / name
        for name in run_ids
        if (root / "rollouts" / name).exists()
    ]
    if not existing:
        return None
    archive = root / "aborted_groups" / uuid.uuid4().hex
    archive.mkdir(parents=True)
    atomic_json(
        archive / "reason.json",
        {
            "reason": "optimizer generation was not committed; entire group will be resampled",
            "next_policy_hash": policy_hash,
            "run_ids": run_ids,
        },
    )
    for path in existing:
        os.replace(path, archive / path.name)
    return archive


# 原子更新指向最终检查点的符号链接。
def publish_final(output, checkpoint):
    """检查选中检查点；实际路径由 training/summary.json 记录，不另建 final。"""
    if checkpoint is None or not Path(checkpoint).is_dir():
        raise ValueError("training did not produce a checkpoint")


# 拒绝恢复到比已提交最新代际更早的检查点。
def require_latest_generation(output, entry, identity):
    if entry is None:
        return
    for candidate in (Path(output) / "checkpoints").glob("step-*"):
        if (candidate / "READY").is_file():
            _, manifest = verify_checkpoint(candidate, identity)
            if manifest["step"] > entry[1]["step"]:
                raise ValueError(
                    "resume must use latest committed generation; use recovery.json"
                )


# 按固定两轮协议执行仅监督决策输出的 LoRA SFT。


# 按调查类型、任务族和轨迹分层生成平衡采样顺序。
def balanced_order(samples, seed):
    rng = random.Random(seed)
    hierarchy = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample in samples:
        hierarchy[sample["primary_type"]][sample["task_family_id"]][
            sample["trajectory_id"]
        ].append(sample)
    # Four-level balanced draws. Each epoch has exactly corpus decision count.
    output = []
    for _ in range(len(samples)):
        primary = rng.choice(sorted(hierarchy))
        family = rng.choice(sorted(hierarchy[primary]))
        trajectory = rng.choice(sorted(hierarchy[primary][family]))
        output.append(rng.choice(hierarchy[primary][family][trajectory]))
    return output


# 校验语料和冻结配置，执行 SFT 并发布最后检查点。
def train(config):
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )
    from peft import LoraConfig, get_peft_model, PeftModel
    from learning.sft_dataset import tokenize_target

    if config["epochs"] < 1 or config["learning_rate"] <= 0:
        raise ValueError("epochs and learning_rate must be positive")
    if config.get("eval_dataset") is not None:
        raise ValueError(
            "this SFT trainer does not implement validation dataset evaluation"
        )
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    corpus = json.loads(Path(config["corpus_manifest"]).read_text())
    from learning.trajectory_generation.filter import verify_corpus_review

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
    knowledge_hash = corpus.get("knowledge_manifest_hash")
    if not knowledge_hash or any(
        s.get("knowledge_manifest_hash") != knowledge_hash for s in samples
    ):
        raise ValueError("SFT requires one frozen knowledge manifest for every sample")
    if config.get("knowledge_manifest_hash") != knowledge_hash:
        raise ValueError("SFT configuration knowledge identity differs from corpus")
    if not samples or not all(s.get("verified") for s in samples):
        raise ValueError("SFT requires accepted verified decision samples")

    identity = training_identity(
        config, files=("dataset", "corpus_manifest"), trees=("model_path",)
    )
    out = bind_output(config["output"], identity, bool(config.get("resume_from")))
    (out / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    )
    resume_entry = (
        verify_checkpoint(config["resume_from"], identity)
        if config.get("resume_from")
        else None
    )
    require_latest_generation(config["output"], resume_entry, identity)
    resume_path = resume_entry[0] if resume_entry else None
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_path"], local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        config["model_path"], torch_dtype=torch.bfloat16, local_files_only=True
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.get("warmup_steps", 0),
        num_training_steps=total_steps,
    )
    atomic_json(
        out / "training_manifest.json",
        {
            "knowledge_manifest_hash": knowledge_hash,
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
            resume_path / "optimizer_state.pt", map_location="cpu", weights_only=False
        )
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        if torch.cuda.is_available() and saved.get("cuda_rng"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        resume_step = saved["step"]
        if (
            resume_step != resume_entry[1]["step"]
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
            "max_grad_norm": 1.0,
            "effective_global_batch_size": batch,
            "sequence_length": sequence_length,
            "scheduler": "linear",
            "warmup_steps": config.get("warmup_steps", 0),
            "total_steps": total_steps,
        },
    )
    if resume_path is not None:
        resume_metrics(out / "training", resume_step)

    # 为当前 SFT 优化步发布完整恢复检查点。
    def save_generation(step):
        # 保存模型、分词器、调度器及优化器状态。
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
    # 按固定两轮平衡采样训练，并在更新后保存恢复状态。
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
                    input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels
                ).loss
                weighted_loss += finite_loss(loss) * sample["weight"] / weight_sum
                target_tokens += sum(label != -100 for label in row["labels"][1:])
                (loss * sample["weight"] / weight_sum).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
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
        # A resumed run may skip an entire earlier epoch. Do not publish its
        # later model/optimizer under that earlier epoch's step number, including
        # when the user resumes into a fresh output directory.
        if step > resume_step or resume_path is None:
            final_checkpoint = save_generation(step)
    plot_metrics(out / "training")
    publish_final(out, final_checkpoint)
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


# 读取 YAML 训练配置并启动 SFT。
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()

    train(yaml.safe_load(Path(a.config).read_text()))


if __name__ == "__main__":
    main()
