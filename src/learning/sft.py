"""监督微调的数据加载、训练和模型保存。"""

# 延迟解析类型标注，避免类型声明造成运行时循环依赖。
from __future__ import annotations

# 引入 defaultdict，供本模块下面的接口使用。
from collections import defaultdict

# 以路径对象处理资源和产物位置。
from pathlib import Path

# 解析公开命令参数。
import argparse

# 读写结构化配置和轨迹记录。
import json

# 执行数值和长度边界计算。
import math

# 读取环境变量及执行文件系统原子操作。
import os

# 控制本模块的可复现采样。
import random

# 处理检查点目录复制与清理。
import shutil

# 创建待提交的临时检查点目录。
import tempfile

# 使用单调时钟记录实际耗时。
import time

# 为未完成采样组生成互不冲突的目录名。
import uuid

# 加载和保存有效实验配置。
import yaml

# 引入 append_metrics, finite_loss, plot_metrics, record_run, resume_metrics，供本模块下面的接口使用。
from runtime_metrics import (
    # 追加原始训练指标。
    append_metrics,
    # 拒绝非有限损失，避免污染优化状态。
    finite_loss,
    # 从原始记录生成训练曲线。
    plot_metrics,
    # 保存本次训练配置、种子和资源来源。
    record_run,
    # 恢复到已提交优化步对应的指标前缀。
    resume_metrics,
)

# 引入 atomic_json, digest, file_hash, load_tensor_artifact，供本模块下面的接口使用。
from storage import atomic_json, digest, file_hash, load_tensor_artifact

# 引入 learning.sft_dataset 的共享接口，避免在业务分支中重复导入。
from learning.sft_dataset import tokenize_target

# 引入 learning.trajectory_generation.filter 的共享接口，避免在业务分支中重复导入。
from learning.trajectory_generation.filter import verify_corpus_review

# 以原子代际检查点保存模型、优化器状态和固定训练身份。


# 计算非空资源目录内全部文件的联合指纹。
def tree_identity(root):
    # 将产物根目录设为Path(root).resolve 的返回值。
    root = Path(root).resolve()
    # 将资源文件清单设为按以下迭代与筛选条件收集的结果。
    files = {
        # 取值：p.relative_to 的返回值的文本。
        str(p.relative_to(root)): file_hash(p)
        # 继续限定当前结果的迭代或筛选条件：for p in sorted(root.rglob("*"))。
        for p in sorted(root.rglob("*"))
        # 继续限定当前结果的迭代或筛选条件：if p.is_file()。
        if p.is_file()
    }
    # 满足以下条件时处理该分支：不满足（资源文件清单）。
    if not files:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("empty training resource tree")
    # 返回资源文件清单的内容指纹。
    return digest(files)


# ── 训练身份与输出目录 ──
# 计算排除输出与恢复路径后的训练输入身份。
def training_identity(config, files=(), trees=()):
    # 将排除恢复输出路径的配置设为按以下迭代与筛选条件收集的结果。
    fixed = {k: v for k, v in config.items() if k not in {"resume_from", "output"}}
    # 返回按字段组织的记录。
    return {
        # 字段 config_hash：记录 排除恢复输出路径的配置的内容指纹。
        "config_hash": digest(fixed),
        # 字段 files：记录 按以下迭代与筛选条件收集的结果。
        "files": {key: file_hash(config[key]) for key in files},
        # 字段 trees：记录 按以下迭代与筛选条件收集的结果。
        "trees": {key: tree_identity(config[key]) for key in trees},
    }


# 将输出目录绑定到固定输入并拒绝错误的重复启动。
def bind_output(output, identity, resuming):
    # 将产物根目录设为Path 的返回值。
    root = Path(output)
    # 建立所需输出目录；目标为 产物根目录。
    root.mkdir(parents=True, exist_ok=True)
    # 将path设为产物根目录 除以 'training_identity.json'。
    path = root / "training_identity.json"
    # 满足以下条件时处理该分支：path.exists 的返回值 且 json.loads 的返回值 不同于 identity。
    if path.exists() and json.loads(path.read_text()) != identity:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("training inputs changed")
    # 按下面的完整表达式计算或检查该状态。
    if not resuming and (
        # 取值：(root / 'recovery.json').exists 的返回值。
        (root / "recovery.json").exists()
        # 继续限定当前结果的迭代或筛选条件：or (root / "rollouts").exists()。
        or (root / "rollouts").exists()
        # 继续限定当前结果的迭代或筛选条件：or any((root / "checkpoints").glob("step-*/READY"))。
        or any((root / "checkpoints").glob("step-*/READY"))
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'existing training requires an explicit verified resume checkpoint'。
            "existing training requires an explicit verified resume checkpoint"
        )
    # 调用 atomic_json。
    atomic_json(path, identity)
    # 返回产物根目录。
    return root


# ── 检查点校验与发布 ──
# 校验恢复指针、完整代际清单及训练身份。
def verify_checkpoint(path, identity):
    # 将path设为Path 的返回值。
    path = Path(path)
    # 满足以下条件时处理该分支：path.is_file 的返回值。
    if path.is_file():
        # 将恢复指针设为json.loads 的返回值。
        pointer = json.loads(path.read_text())
        # 将path设为Path 的返回值。
        path = Path(pointer["path"])
        # 满足以下条件时处理该分支：path 除以 'checkpoint_manifest.json'的文件指纹 不同于 恢复指针['manifest_hash']。
        if file_hash(path / "checkpoint_manifest.json") != pointer["manifest_hash"]:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("recovery pointer changed")
        # 进程可能在代际提交后、恢复指针发布前退出。
        # 恢复时以已完成的同级代际为准，忽略未提交目录。
        completed = []
        # 依次处理path.parent.glob 的返回值中的候选轨迹或检查点。
        for candidate in path.parent.glob("step-*"):
            # 满足以下条件时处理该分支：(candidate / 'READY').is_file 的返回值。
            if (candidate / "READY").is_file():
                # 将已通过核验的目录、来源元数据设为verify_checkpoint 的返回值。
                verified, meta = verify_checkpoint(candidate, identity)
                # 追加当前记录；目标为 已提交代际集合。
                completed.append((meta["step"], verified))
        # 满足以下条件时处理该分支：已提交代际集合。
        if completed:
            # 将path设为已提交代际集合的最大值[1]。
            path = max(completed, key=lambda item: item[0])[1]
    # 将manifest设为json.loads 的返回值。
    manifest = json.loads((path / "checkpoint_manifest.json").read_text())
    # 满足以下条件时处理该分支：不满足（(path / 'READY').is_file 的返回值） 或 manifest['identity'] 不同于 identity。
    if not (path / "READY").is_file() or manifest["identity"] != identity:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("checkpoint identity or completion mismatch")
    # 将实际计数或文件清单设为按以下迭代与筛选条件收集的结果。
    actual = {
        # 取值：p.relative_to 的返回值的文本。
        str(p.relative_to(path)): file_hash(p)
        # 继续限定当前结果的迭代或筛选条件：for p in path.rglob("*")。
        for p in path.rglob("*")
        # 继续限定当前结果的迭代或筛选条件：if p.is_file() and p.name not in {"checkpoint_manifest.json", "READY"}。
        if p.is_file() and p.name not in {"checkpoint_manifest.json", "READY"}
    }
    # 满足以下条件时处理该分支：实际计数或文件清单 不同于 manifest['checksums']。
    if actual != manifest["checksums"]:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("checkpoint files changed or incomplete")
    # 返回path、manifest。
    return path, manifest


# 保存临时代际并原子发布检查点和恢复指针。
def publish_checkpoint(output, step, identity, save):
    # 将产物根目录设为Path(output).resolve 的返回值。
    root = Path(output).resolve()
    # 将检查点父目录设为产物根目录 除以 'checkpoints'。
    directory = root / "checkpoints"
    # 建立所需输出目录；目标为 检查点父目录。
    directory.mkdir(parents=True, exist_ok=True)
    # 将当前代际最终目录设为检查点父目录 除以 f'step-{step:08d}'。
    target = directory / f"step-{step:08d}"
    # 复用已校验代际，或在临时目录完整保存后发布新代际。
    if target.exists():
        # 调用 verify_checkpoint。
        verify_checkpoint(target, identity)
    # 其余情况使用下面的替代路径。
    else:
        # 将未提交暂存目录设为Path 的返回值。
        temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=directory))
        # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
        try:
            # 调用 save。
            save(temporary)
            # 将文件内容校验清单设为按以下迭代与筛选条件收集的结果。
            checksums = {
                # 取值：p.relative_to 的返回值的文本。
                str(p.relative_to(temporary)): file_hash(p)
                # 继续限定当前结果的迭代或筛选条件：for p in temporary.rglob("*")。
                for p in temporary.rglob("*")
                # 继续限定当前结果的迭代或筛选条件：if p.is_file()。
                if p.is_file()
            }
            # 满足以下条件时处理该分支：不满足（文件内容校验清单）。
            if not checksums:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("empty checkpoint")
            # 调用 atomic_json。
            atomic_json(
                # 取值：未提交暂存目录 除以 'checkpoint_manifest.json'。
                temporary / "checkpoint_manifest.json",
                # 字段 step：记录 已完成优化步数。
                {"step": step, "identity": identity, "checksums": checksums},
            )
            # 保存文本；目标为 未提交暂存目录 除以 'READY'。
            (temporary / "READY").write_text("complete\n")
            # 依次处理temporary.rglob 的返回值中的p。
            for p in temporary.rglob("*"):
                # 满足以下条件时处理该分支：p.is_file 的返回值。
                if p.is_file():
                    # 在受控作用域中使用p.open('rb')。
                    with p.open("rb") as f:
                        # 调用 os.fsync；目标为 os。
                        os.fsync(f.fileno())
            # 将目录文件描述符设为os.open 的返回值。
            handle = os.open(temporary, os.O_RDONLY)
            # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
            try:
                # 调用 os.fsync；目标为 os。
                os.fsync(handle)
            # 无论成功或失败，都执行资源清理。
            finally:
                # 释放已打开资源；目标为 os。
                os.close(handle)
            # 调用 os.replace；目标为 os。
            os.replace(temporary, target)
            # 将目录文件描述符设为os.open 的返回值。
            handle = os.open(directory, os.O_RDONLY)
            # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
            try:
                # 调用 os.fsync；目标为 os。
                os.fsync(handle)
            # 无论成功或失败，都执行资源清理。
            finally:
                # 释放已打开资源；目标为 os。
                os.close(handle)
        # 无论成功或失败，都执行资源清理。
        finally:
            # 满足以下条件时处理该分支：temporary.exists 的返回值。
            if temporary.exists():
                # 调用 shutil.rmtree；目标为 shutil。
                shutil.rmtree(temporary)
    # 调用 atomic_json。
    atomic_json(
        # 取值：产物根目录 除以 'recovery.json'。
        root / "recovery.json",
        {
            # 字段 path：记录 当前代际最终目录的文本。
            "path": str(target),
            # 字段 manifest_hash：记录 当前代际最终目录 除以 'checkpoint_manifest.json'的文件指纹。
            "manifest_hash": file_hash(target / "checkpoint_manifest.json"),
        },
    )
    # 返回当前代际最终目录。
    return target


# 归档未完成的采样组，保留中断尝试来源。
def archive_incomplete_group(output, run_ids, policy_hash):
    # 将产物根目录设为Path 的返回值。
    root = Path(output)
    # 将已有未完成轨迹目录设为按以下迭代与筛选条件收集的结果。
    existing = [
        # 取值：产物根目录 除以 'rollouts' 除以 name。
        root / "rollouts" / name
        # 继续限定当前结果的迭代或筛选条件：for name in run_ids。
        for name in run_ids
        # 继续限定当前结果的迭代或筛选条件：if (root / "rollouts" / name).exists()。
        if (root / "rollouts" / name).exists()
    ]
    # 满足以下条件时处理该分支：不满足（已有未完成轨迹目录）。
    if not existing:
        # 返回空值。
        return None
    # 将中断采样组保存位置设为产物根目录 除以 'aborted_groups' 除以 uuid.uuid4 的返回值.hex。
    archive = root / "aborted_groups" / uuid.uuid4().hex
    # 建立所需输出目录；目标为 中断采样组保存位置。
    archive.mkdir(parents=True)
    # 调用 atomic_json。
    atomic_json(
        # 取值：中断采样组保存位置 除以 'reason.json'。
        archive / "reason.json",
        {
            # 字段 reason：记录 'optimizer generation was not committed; entire group will be resampled'。
            "reason": "optimizer generation was not committed; entire group will be resampled",
            # 字段 next_policy_hash：记录 实际策略内容身份。
            "next_policy_hash": policy_hash,
            # 字段 run_ids：记录 本组运行标识。
            "run_ids": run_ids,
        },
    )
    # 依次处理已有未完成轨迹目录中的path。
    for path in existing:
        # 调用 os.replace；目标为 os。
        os.replace(path, archive / path.name)
    # 返回中断采样组保存位置。
    return archive


# 检查最终权重目录存在；摘要保存真实路径，不生成符号链接。
def publish_final(output, checkpoint):
    """检查选中检查点；实际路径由 training/summary.json 记录，不另建 final。"""
    # 满足以下条件时处理该分支：checkpoint 是 空值 或 不满足（Path(checkpoint).is_dir 的返回值）。
    if checkpoint is None or not Path(checkpoint).is_dir():
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("training did not produce a checkpoint")


# 拒绝恢复到比已提交最新代际更早的检查点。
def require_latest_generation(output, entry, identity):
    # 满足以下条件时处理该分支：待恢复代际 是 空值。
    if entry is None:
        # 返回空值。
        return
    # 依次处理(Path(output) / 'checkpoints').glob 的返回值中的候选轨迹或检查点。
    for candidate in (Path(output) / "checkpoints").glob("step-*"):
        # 满足以下条件时处理该分支：(candidate / 'READY').is_file 的返回值。
        if (candidate / "READY").is_file():
            # 将_、manifest设为verify_checkpoint 的返回值。
            _, manifest = verify_checkpoint(candidate, identity)
            # 满足以下条件时处理该分支：manifest['step'] 大于 待恢复代际[1]['step']。
            if manifest["step"] > entry[1]["step"]:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError(
                    # 取值：'resume must use latest committed generation; use recovery.json'。
                    "resume must use latest committed generation; use recovery.json"
                )


# 按配置轮数协议执行仅监督决策输出的 LoRA SFT。


# ── 样本排序 ──
# 按调查类型、任务族和轨迹分层生成平衡采样顺序。
def balanced_order(samples, seed):
    # 将本次局部随机数生成器设为random.Random 的返回值。
    rng = random.Random(seed)
    # 将分层采样索引设为defaultdict 的返回值。
    hierarchy = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    # 依次处理监督样本集合中的单条监督样本。
    for sample in samples:
        # 追加当前记录；目标为 分层采样索引[单条监督样本['primary_type']][单条监督样本['task_family_id']][单条监督样本['trajectory_id']]。
        hierarchy[sample["primary_type"]][sample["task_family_id"]][
            # 取值：单条监督样本['trajectory_id']。
            sample["trajectory_id"]
            # 取值：单条监督样本。
        ].append(sample)
    # 依次平衡类别、任务族、轨迹和决策；每轮抽样数等于语料决策数。
    output = []
    # 依次处理指定边界内的序号范围中的_。
    for _ in range(len(samples)):
        # 将调查主类型设为rng.choice 的返回值。
        primary = rng.choice(sorted(hierarchy))
        # 将任务族标识设为rng.choice 的返回值。
        family = rng.choice(sorted(hierarchy[primary]))
        # 将执行轨迹设为rng.choice 的返回值。
        trajectory = rng.choice(sorted(hierarchy[primary][family]))
        # 追加当前记录；目标为 output。
        output.append(rng.choice(hierarchy[primary][family][trajectory]))
    # 返回output。
    return output


# 校验语料和冻结配置，执行 SFT 并发布最后检查点。
# 读取已发布 SFT 样本并核对语料、划分与知识身份。
def _load_training_samples(config):
    # 语料清单决定哪些样本允许进入训练。
    corpus = json.loads(Path(config["corpus_manifest"]).read_text())

    # 调用 verify_corpus_review。
    verify_corpus_review(corpus)
    # 按下面的完整表达式计算或检查该状态。
    if (
        # 取值：不满足（已放行训练语料中键'complete'的值或默认值）。
        not corpus.get("complete")
        # 继续限定当前结果的迭代或筛选条件：or not corpus.get("all_programmatically_verified")。
        or not corpus.get("all_programmatically_verified")
        # 继续限定当前结果的迭代或筛选条件：or corpus.get("split_roles") != ["agent_train"]。
        or corpus.get("split_roles") != ["agent_train"]
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("corpus is not released for training")
    # 满足以下条件时处理该分支：已放行训练语料中键'decisions_hash'的值或默认值 不同于 有效实验配置['dataset']的文件指纹。
    if corpus.get("decisions_hash") != file_hash(config["dataset"]):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("decision dataset differs from released corpus")
    # 按下面的完整表达式计算或检查该状态。
    if config.get("corpus_manifest_hash") and config[
        # 取值：'corpus_manifest_hash'。
        "corpus_manifest_hash"
        # 取值：有效实验配置['corpus_manifest']的文件指纹。
    ] != file_hash(config["corpus_manifest"]):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("corpus manifest changed")
    # 将监督样本集合设为按以下迭代与筛选条件收集的结果。
    samples = [
        # 取值：json.loads 的返回值。
        json.loads(line)
        # 逐项遍历下面的集合，保持结果与来源记录对齐。
        for line in Path(config["dataset"]).read_text().splitlines()
    ]
    # 将冻结知识快照指纹设为已放行训练语料中键'knowledge_manifest_hash'的值或默认值。
    knowledge_hash = corpus.get("knowledge_manifest_hash")
    # 满足以下条件时处理该分支：不满足（冻结知识快照指纹） 或 以下条件至少一项成立。
    if not knowledge_hash or any(
        # 取值：s中键'knowledge_manifest_hash'的值或默认值 不同于 冻结知识快照指纹。
        s.get("knowledge_manifest_hash") != knowledge_hash
        # 逐项遍历下面的集合，保持结果与来源记录对齐。
        for s in samples
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("SFT requires one frozen knowledge manifest for every sample")
    # 满足以下条件时处理该分支：有效实验配置中键'knowledge_manifest_hash'的值或默认值 不同于 冻结知识快照指纹。
    if config.get("knowledge_manifest_hash") != knowledge_hash:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("SFT configuration knowledge identity differs from corpus")
    # 满足以下条件时处理该分支：不满足（监督样本集合） 或 不满足（以下条件全部成立）。
    if not samples or not all(s.get("verified") for s in samples):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("SFT requires accepted verified decision samples")
    # 返回已校验的数据和跨训练阶段共享的知识身份。
    return samples, knowledge_hash


# ── SFT 模型装配与优化 ──
# 数据完成校验后装配模型、恢复检查点并执行训练。
def train(config):
    # 按需加载 torch，未使用该后端时无需初始化重依赖。
    import torch

    # 引入 AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup，供本模块下面的接口使用。
    from transformers import (
        # 加载用于生成决策的因果语言模型。
        AutoModelForCausalLM,
        # 加载与模型对应的分词器。
        AutoTokenizer,
        # 创建线性预热学习率调度器。
        get_linear_schedule_with_warmup,
    )

    # 按需加载 LoraConfig, get_peft_model, PeftModel，未使用该后端时无需初始化重依赖。
    from peft import LoraConfig, get_peft_model, PeftModel

    # 满足以下条件时处理该分支：有效实验配置['epochs'] 小于 1 或 有效实验配置['learning_rate'] 不大于 0。
    if config["epochs"] < 1 or config["learning_rate"] <= 0:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("epochs and learning_rate must be positive")
    # 满足以下条件时处理该分支：有效实验配置中键'eval_dataset'的值或默认值 不是 空值。
    if config.get("eval_dataset") is not None:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'this SFT trainer does not implement validation dataset evaluation'。
            "this SFT trainer does not implement validation dataset evaluation"
        )
    # 初始化随机数状态；目标为 random。
    random.seed(config["seed"])
    # 设置张量采样种子；目标为 torch。
    torch.manual_seed(config["seed"])
    # 将已放行训练语料设为json.loads 的返回值。
    # 在创建模型之前验证全部输入身份与训练数据。
    samples, knowledge_hash = _load_training_samples(config)

    # 将identity设为training_identity 的返回值。
    identity = training_identity(
        # 参数 files：资源文件清单。
        config,
        # 绑定监督样本文件和已经放行的语料说明。
        files=("dataset", "corpus_manifest"),
        # 绑定本次微调所用基础模型文件。
        trees=("model_path",),
    )
    # 将训练输出目录设为bind_output 的返回值。
    out = bind_output(config["output"], identity, bool(config.get("resume_from")))
    # 保存文本；目标为 训练输出目录 除以 'config.yaml'。
    (out / "config.yaml").write_text(
        # 参数 sort_keys：使用 假。
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    )
    # 将已验证的恢复代际设为条件成立时取 verify_checkpoint 的返回值，否则取 空值。
    resume_entry = (
        # 取值：verify_checkpoint 的返回值。
        verify_checkpoint(config["resume_from"], identity)
        # 继续限定当前结果的迭代或筛选条件：if config.get("resume_from")。
        if config.get("resume_from")
        # 取值：空值。
        else None
    )
    # 调用 require_latest_generation。
    require_latest_generation(config["output"], resume_entry, identity)
    # 将恢复权重目录设为条件成立时取 已验证的恢复代际[0]，否则取 空值。
    resume_path = resume_entry[0] if resume_entry else None
    # 将分词器设为AutoTokenizer.from_pretrained 的返回值。
    tokenizer = AutoTokenizer.from_pretrained(
        # 参数 local_files_only：使用 真。
        config["model_path"],
        # 只读取已准备的本地资源，不触发下载。
        local_files_only=True,
    )
    # 按下面的完整表达式计算或检查该状态。
    model = AutoModelForCausalLM.from_pretrained(
        # 参数 torch_dtype：使用 torch.bfloat16。
        config["model_path"],
        # 以该训练流程使用的 BF16 精度加载模型。
        torch_dtype=torch.bfloat16,
        # 只读取已准备的本地资源，不触发下载。
        local_files_only=True,
        # 取值：有效实验配置中键'device'的值或默认值。
    ).to(config.get("device", "cuda"))
    # 满足以下条件时处理该分支：有效实验配置中键'resume_from'的值或默认值。
    if config.get("resume_from"):
        # 将语言模型设为PeftModel.from_pretrained 的返回值。
        model = PeftModel.from_pretrained(model, resume_path, is_trainable=True)
    # 其余情况使用下面的替代路径。
    else:
        # 将语言模型设为get_peft_model 的返回值。
        model = get_peft_model(
            # 取值：语言模型。
            model,
            # 取值：LoraConfig。
            LoraConfig(
                # 参数 r：使用 有效实验配置['lora_rank']。
                r=config["lora_rank"],
                # 参数 lora_alpha：使用 有效实验配置['lora_alpha']。
                lora_alpha=config["lora_alpha"],
                # 参数 target_modules：使用 有效实验配置['target_modules']。
                target_modules=config["target_modules"],
                # 参数 task_type：使用 'CAUSAL_LM'。
                task_type="CAUSAL_LM",
            ),
        )
    # 调用 model.gradient_checkpointing_enable；目标为 语言模型。
    model.gradient_checkpointing_enable()
    # 调用 model.enable_input_require_grads；目标为 语言模型。
    model.enable_input_require_grads()
    # 将语言模型.有效实验配置.use_cache设为假。
    model.config.use_cache = False
    # 将完整样本长度设为空列表。
    lengths = []
    # 依次处理监督样本集合中的s。
    for s in samples:
        # 将row设为tokenize_target 的返回值。
        row = tokenize_target(s, tokenizer, 10**9)
        # 追加当前记录；目标为 完整样本长度。
        lengths.append(len(row["input_ids"]))
    # 将本次训练序列长度设为完整样本长度的有序结果[0的最大值]的最小值。
    sequence_length = min(
        # 取值：完整样本长度的有序结果。
        sorted(lengths)[
            # 取值：0的最大值。
            max(0, math.ceil(config.get("length_quantile", 0.99) * len(lengths)) - 1)
        ],
        # 取值：有效实验配置中键'max_sequence_length'的值或默认值。
        config.get("max_sequence_length", 32768),
    )
    # 将可选样本或信用时间范围设为按以下迭代与筛选条件收集的结果。
    eligible = [s for s, n in zip(samples, lengths) if n <= sequence_length]
    # 满足以下条件时处理该分支：不满足（可选样本或信用时间范围）。
    if not eligible:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("no full-prefix samples fit")
    # 将梯度累积的有效批量设为有效实验配置中键'effective_global_batch_size'的值或默认值。
    batch = config.get("effective_global_batch_size", 16)
    # 满足以下条件时处理该分支：梯度累积的有效批量的类型 不是 int 或 梯度累积的有效批量 小于 1。
    if type(batch) is not int or batch < 1:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("effective_global_batch_size must be a positive integer")
    # 将计划优化步数设为有效实验配置['epochs'] 乘以 math.ceil 的返回值。
    total_steps = config["epochs"] * math.ceil(len(eligible) / batch)
    # 将优化器设为torch.optim.AdamW 的返回值。
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    # 将学习率调度器设为get_linear_schedule_with_warmup 的返回值。
    scheduler = get_linear_schedule_with_warmup(
        # 取值：优化器。
        optimizer,
        # 参数 num_warmup_steps：使用 有效实验配置中键'warmup_steps'的值或默认值。
        num_warmup_steps=config.get("warmup_steps", 0),
        # 参数 num_training_steps：使用 计划优化步数。
        num_training_steps=total_steps,
    )
    # 调用 atomic_json。
    atomic_json(
        # 取值：训练输出目录 除以 'training_manifest.json'。
        out / "training_manifest.json",
        {
            # 字段 knowledge_manifest_hash：记录 冻结知识快照指纹。
            "knowledge_manifest_hash": knowledge_hash,
            # 字段 samples：记录 监督样本集合的数量。
            "samples": len(samples),
            # 字段 eligible_samples：记录 可选样本或信用时间范围的数量。
            "eligible_samples": len(eligible),
            # 字段 excluded_over_p99：记录 监督样本集合的数量 减去 可选样本或信用时间范围的数量。
            "excluded_over_p99": len(samples) - len(eligible),
            # 字段 sequence_length：记录 本次训练序列长度。
            "sequence_length": sequence_length,
            # 字段 epochs：记录 有效实验配置['epochs']。
            "epochs": config["epochs"],
            # 字段 optimizer_steps：记录 计划优化步数。
            "optimizer_steps": total_steps,
            # 字段 warmup_steps：记录 有效实验配置中键'warmup_steps'的值或默认值。
            "warmup_steps": config.get("warmup_steps", 0),
            # 字段 world_size：记录 1。
            "world_size": 1,
            # 字段 gradient_accumulation：记录 梯度累积的有效批量。
            "gradient_accumulation": batch,
            # 字段 seed：记录 有效实验配置['seed']。
            "seed": config["seed"],
            # 字段 dataset_hash：记录 有效实验配置['dataset']的文件指纹。
            "dataset_hash": file_hash(config["dataset"]),
            # 字段 corpus_manifest_hash：记录 有效实验配置['corpus_manifest']的文件指纹。
            "corpus_manifest_hash": file_hash(config["corpus_manifest"]),
            # 字段 checkpoint_selection：记录 'last'。
            "checkpoint_selection": "last",
        },
    )
    # 将已完成优化步数设为0。
    step = 0
    # 将已提交优化步数设为0。
    resume_step = 0
    # 满足以下条件时处理该分支：有效实验配置中键'resume_from'的值或默认值。
    if config.get("resume_from"):
        # 将已保存优化状态设为load_tensor_artifact 的返回值。
        saved = load_tensor_artifact(
            # 参数 map_location：使用 'cpu'。
            resume_path / "optimizer_state.pt",
            # 先把持久化张量恢复到 CPU。
            map_location="cpu",
            # 恢复受本地身份校验保护的优化器及随机状态。
            weights_only=False,
        )
        # 调用 optimizer.load_state_dict；目标为 优化器。
        optimizer.load_state_dict(saved["optimizer"])
        # 调用 scheduler.load_state_dict；目标为 学习率调度器。
        scheduler.load_state_dict(saved["scheduler"])
        # 调用 torch.set_rng_state；目标为 torch。
        torch.set_rng_state(saved["rng"])
        # 满足以下条件时处理该分支：torch.cuda.is_available 的返回值 且 已保存优化状态中键'cuda_rng'的值或默认值。
        if torch.cuda.is_available() and saved.get("cuda_rng"):
            # 调用 torch.cuda.set_rng_state_all；目标为 torch.cuda。
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        # 将已提交优化步数设为已保存优化状态['step']。
        resume_step = saved["step"]
        # 满足以下条件时处理该分支：已提交优化步数 不同于 已验证的恢复代际[1]['step'] 或 不满足（0 不大于 已提交优化步数 不大于 计划优化步数）。
        if (
            # 取值：已提交优化步数 不同于 已验证的恢复代际[1]['step']。
            resume_step != resume_entry[1]["step"]
            # 继续限定当前结果的迭代或筛选条件：or not 0 <= resume_step <= total_steps。
            or not 0 <= resume_step <= total_steps
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("optimizer generation mismatch")

    # 调用 record_run。
    record_run(
        # 取值：训练输出目录 除以 'training'。
        out / "training",
        # 取值：有效实验配置。
        config,
        # 参数 stage：执行阶段。
        stage="sft",
        # 参数 identity：使用 identity。
        identity=identity,
        # 参数 resolved：解析后的配置。
        resolved={
            # 字段 optimizer：记录 优化器.defaults。
            "optimizer": optimizer.defaults,
            # 字段 world_size：记录 1。
            "world_size": 1,
            # 字段 dtype：记录 'bfloat16'。
            "dtype": "bfloat16",
            # 字段 gradient_checkpointing：记录 真。
            "gradient_checkpointing": True,
            # 字段 max_grad_norm：记录 1.0。
            "max_grad_norm": 1.0,
            # 字段 effective_global_batch_size：记录 梯度累积的有效批量。
            "effective_global_batch_size": batch,
            # 字段 sequence_length：记录 本次训练序列长度。
            "sequence_length": sequence_length,
            # 字段 scheduler：记录 'linear'。
            "scheduler": "linear",
            # 字段 warmup_steps：记录 有效实验配置中键'warmup_steps'的值或默认值。
            "warmup_steps": config.get("warmup_steps", 0),
            # 字段 total_steps：记录 计划优化步数。
            "total_steps": total_steps,
        },
    )
    # 满足以下条件时处理该分支：恢复权重目录 不是 空值。
    if resume_path is not None:
        # 调用 resume_metrics。
        resume_metrics(out / "training", resume_step)

    # 为当前 SFT 优化步发布完整恢复检查点。
    def save_generation(step):
        # 保存模型、分词器、调度器及优化器状态。
        def save(path):
            # 调用 model.save_pretrained；目标为 语言模型。
            model.save_pretrained(path)
            # 调用 atomic_json。
            atomic_json(
                # 取值：path 除以 'training_manifest.json'。
                path / "training_manifest.json",
                # 取值：json.loads 的返回值。
                json.loads((out / "training_manifest.json").read_text()),
            )
            # 调用 tokenizer.save_pretrained；目标为 分词器。
            tokenizer.save_pretrained(path)
            # 调用 torch.save；目标为 torch。
            torch.save(
                {
                    # 字段 optimizer：记录 optimizer.state_dict 的返回值。
                    "optimizer": optimizer.state_dict(),
                    # 字段 scheduler：记录 scheduler.state_dict 的返回值。
                    "scheduler": scheduler.state_dict(),
                    # 字段 step：记录 已完成优化步数。
                    "step": step,
                    # 字段 rng：记录 torch.get_rng_state 的返回值。
                    "rng": torch.get_rng_state(),
                    # 字段 cuda_rng：记录 条件成立时取 torch.cuda.get_rng_state_all 的返回值，否则取 空值。
                    "cuda_rng": (
                        # 取值：torch.cuda.get_rng_state_all 的返回值。
                        torch.cuda.get_rng_state_all()
                        # 继续限定当前结果的迭代或筛选条件：if torch.cuda.is_available()。
                        if torch.cuda.is_available()
                        # 取值：空值。
                        else None
                    ),
                },
                # 取值：path 除以 'optimizer_state.pt'。
                path / "optimizer_state.pt",
            )

        # 调用 plot_metrics。
        plot_metrics(out / "training")
        # 返回publish_checkpoint 的返回值。
        return publish_checkpoint(out, step, identity, save)

    # 满足以下条件时处理该分支：恢复权重目录 是 空值。
    if resume_path is None:
        # 调用 save_generation。
        save_generation(0)
    # 将最终有效检查点设为恢复权重目录。
    final_checkpoint = resume_path
    # 调用 model.train；目标为 语言模型。
    model.train()
    # 按配置轮数平衡采样训练，并在更新后保存恢复状态。
    for epoch in range(config["epochs"]):
        # 将本轮平衡采样顺序设为balanced_order 的返回值。
        order = balanced_order(eligible, config["seed"] + epoch)
        # 依次处理指定边界内的序号范围中的当前批次起点。
        for begin in range(0, len(order), batch):
            # 满足以下条件时处理该分支：已完成优化步数 小于 已提交优化步数。
            if step < resume_step:
                # 把 1 累计到 已完成优化步数。
                step += 1
                # 跳过当前项，继续处理下一项。
                continue
            # 将当前梯度累积样本组设为本轮平衡采样顺序[begin:begin + batch]。
            group = order[begin : begin + batch]
            # 将计时起点设为time.perf_counter 的返回值。
            started = time.perf_counter()
            # 清空上一优化步的梯度；目标为 优化器。
            optimizer.zero_grad()
            # 将当前批次样本权重和设为按以下迭代与筛选条件收集的结果的总和。
            weight_sum = sum(s["weight"] for s in group)
            # 满足以下条件时处理该分支：不满足（math.isfinite 的返回值） 或 以下条件至少一项成立。
            if not math.isfinite(weight_sum) or any(
                # 取值：不满足（math.isfinite 的返回值） 或 s['weight'] 不大于 0。
                not math.isfinite(s["weight"]) or s["weight"] <= 0
                # 逐项遍历下面的集合，保持结果与来源记录对齐。
                for s in group
            ):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("SFT sample weights must be positive and finite")
            # 将按样本权重归一的损失设为0.0。
            weighted_loss = 0.0
            # 将参与监督的输出令牌数设为0。
            target_tokens = 0
            # 依次处理当前梯度累积样本组中的单条监督样本。
            for sample in group:
                # 将row设为tokenize_target 的返回值。
                row = tokenize_target(sample, tokenizer, sequence_length)
                # 将当前可引用标识或模型令牌设为torch.tensor 的返回值。
                ids = torch.tensor([row["input_ids"]], device=model.device)
                # 将损失目标与屏蔽标记设为torch.tensor 的返回值。
                labels = torch.tensor([row["labels"]], device=model.device)
                # 将当前训练损失设为model 的返回值.当前训练损失。
                loss = model(
                    # 参数 input_ids：使用 当前可引用标识或模型令牌。
                    input_ids=ids,
                    # 当前样本未填充，全部输入位置都可被注意力访问。
                    attention_mask=torch.ones_like(ids),
                    # 只对未被标为 -100 的输出令牌计算损失。
                    labels=labels,
                    # 取值：loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss。
                ).loss
                # 把 finite_loss 的返回值 乘以 单条监督样本['weight'] 除以 当前批次样本权重和 累计到 按样本权重归一的损失。
                weighted_loss += finite_loss(loss) * sample["weight"] / weight_sum
                # 把 按以下迭代与筛选条件收集的结果的总和 累计到 参与监督的输出令牌数。
                target_tokens += sum(label != -100 for label in row["labels"][1:])
                # 反向传播当前加权损失；目标为 当前训练损失 乘以 单条监督样本['weight'] 除以 当前批次样本权重和。
                (loss * sample["weight"] / weight_sum).backward()
            # 将裁剪前梯度范数设为torch.nn.utils.clip_grad_norm_ 的返回值。
            grad_norm = torch.nn.utils.clip_grad_norm_(
                # 参数 error_if_nonfinite：使用 真。
                model.parameters(),
                # 此训练流程的梯度范数裁剪上限。
                1.0,
                # 梯度范数非有限时立即报错。
                error_if_nonfinite=True,
            )
            # 将本次更新学习率设为优化器.param_groups[0]['lr']。
            learning_rate = optimizer.param_groups[0]["lr"]
            # 提交本次优化或调度更新；目标为 优化器。
            optimizer.step()
            # 提交本次优化或调度更新；目标为 学习率调度器。
            scheduler.step()
            # 把 1 累计到 已完成优化步数。
            step += 1
            # 调用 append_metrics。
            append_metrics(
                # 取值：训练输出目录 除以 'training'。
                out / "training",
                {
                    # 字段 algorithm：记录 'sft'。
                    "algorithm": "sft",
                    # 字段 epoch：记录 训练轮次。
                    "epoch": epoch,
                    # 字段 step：记录 已完成优化步数。
                    "step": step,
                    # 字段 weighted_loss：记录 按样本权重归一的损失。
                    "weighted_loss": weighted_loss,
                    # 字段 gradient_norm：记录 裁剪前梯度范数的浮点数。
                    "gradient_norm": float(grad_norm),
                    # 字段 learning_rate：记录 本次更新学习率。
                    "learning_rate": learning_rate,
                    # 字段 samples：记录 当前梯度累积样本组的数量。
                    "samples": len(group),
                    # 字段 target_tokens：记录 参与监督的输出令牌数。
                    "target_tokens": target_tokens,
                    # 字段 wall_seconds：记录 time.perf_counter 的返回值 减去 计时起点。
                    "wall_seconds": time.perf_counter() - started,
                },
            )
            # 调用 atomic_json。
            atomic_json(
                # 取值：训练输出目录 除以 'training/state.json'。
                out / "training/state.json",
                # 字段 epoch：记录 训练轮次。
                {"epoch": epoch, "step": step, "total_steps": total_steps},
            )
            # 满足以下条件时处理该分支：已完成优化步数 取余 有效实验配置中键'checkpoint_interval'的值或默认值 等于 0。
            if step % config.get("checkpoint_interval", 100) == 0:
                # 将最终有效检查点设为save_generation 的返回值。
                final_checkpoint = save_generation(step)
        # 续跑可能跳过完整的早期轮次；仅在本次真正更新后发布新代际，
        # 避免把较新模型和优化器写到较早步号，即使输出目录是新建的。

        # 满足以下条件时处理该分支：已完成优化步数 大于 已提交优化步数 或 恢复权重目录 是 空值。
        if step > resume_step or resume_path is None:
            # 将最终有效检查点设为save_generation 的返回值。
            final_checkpoint = save_generation(step)
    # 调用 plot_metrics。
    plot_metrics(out / "training")
    # 调用 publish_final。
    publish_final(out, final_checkpoint)
    # 调用 atomic_json。
    atomic_json(
        # 取值：训练输出目录 除以 'training/summary.json'。
        out / "training/summary.json",
        {
            # 字段 completed_epochs：记录 有效实验配置['epochs']。
            "completed_epochs": config["epochs"],
            # 字段 checkpoint_selection：记录 'last'。
            "checkpoint_selection": "last",
            # 字段 split_role：记录 'agent_train'。
            "split_role": "agent_train",
            # 字段 optimization_steps：记录 已完成优化步数。
            "optimization_steps": step,
            # 字段 planned_optimization_steps：记录 计划优化步数。
            "planned_optimization_steps": total_steps,
            # 字段 checkpoint_path：记录 final_checkpoint.resolve 的返回值的文本。
            "checkpoint_path": str(final_checkpoint.resolve()),
        },
    )


# 读取 YAML 训练配置并启动 SFT。
def main():
    # 将p设为argparse.ArgumentParser 的返回值。
    p = argparse.ArgumentParser()
    # 调用 p.add_argument；目标为 p。
    p.add_argument("--config", required=True)
    # 将a设为p.parse_args 的返回值。
    a = p.parse_args()

    # 调用 train。
    train(yaml.safe_load(Path(a.config).read_text()))


# 满足以下条件时处理该分支：__name__ 等于 '__main__'。
if __name__ == "__main__":
    # 调用 main。
    main()
