"""基于调查反馈执行强化学习训练。"""

# 延迟解析类型标注，避免类型声明造成运行时循环依赖。
from __future__ import annotations

# 以路径对象处理资源和产物位置。
from pathlib import Path

# 解析公开命令参数。
import argparse

# 计算实际权重内容的摘要。
import hashlib

# 读写结构化配置和轨迹记录。
import json

# 调用配置指定的独立评价命令。
import subprocess

# 使用单调时钟记录实际耗时。
import time

# 加载和保存有效实验配置。
import yaml

# 引入 advantages, trace_credit，供本模块下面的接口使用。
from learning.dec_grpo import advantages, trace_credit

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

# 引入 atomic_json, file_hash, load_tensor_artifact，供本模块下面的接口使用。
from storage import atomic_json, file_hash, load_tensor_artifact

# 引入 apt_agent.context 的共享接口，避免在业务分支中重复导入。
from apt_agent.context import resolve_context

# 引入 env.schemas 的共享接口，避免在业务分支中重复导入。
from env.schemas import EpisodeTask

# 引入 learning.sft 的共享接口，避免在业务分支中重复导入。
from learning.sft import (
    # 隔离未提交的采样组，恢复时重新采样。
    archive_incomplete_group,
    # 将输出路径绑定到训练输入身份。
    bind_output,
    # 原子发布完整优化代际。
    publish_checkpoint,
    # 检查最终权重目录有效。
    publish_final,
    # 拒绝从落后的已提交代际恢复。
    require_latest_generation,
    # 计算配置与训练输入的身份。
    training_identity,
    # 核验恢复检查点的完整性。
    verify_checkpoint,
)

# 根据独立评估信号计算证据信用、组内优势和裁剪优化目标。


# ── 常规策略优化目标 ──
# 计算带令牌掩码、概率比裁剪及参考策略约束的损失。
def clipped_objective(
    # 参数 logprobs：当前策略对数概率。
    logprobs,
    # 参数 old_logprobs：采样策略对数概率。
    old_logprobs,
    # 参数 reference_logprobs：固定参考策略对数概率。
    reference_logprobs,
    # 参数 advantage：决策优势。
    advantage,
    # 参数 mask：输出令牌掩码。
    mask,
    # 参数 clip_epsilon：概率比裁剪幅度。
    clip_epsilon=0.2,
    # 参数 beta：参考策略惩罚系数。
    beta=0.01,
):
    # 按需加载 torch，未使用该后端时无需初始化重依赖。
    import torch

    # 将概率比或有效步骤比例设为torch.exp 的返回值。
    ratio = torch.exp(logprobs - old_logprobs)
    # 将未裁剪代理目标设为概率比或有效步骤比例 乘以 决策优势。
    unclipped = ratio * advantage
    # 将裁剪后的代理目标设为ratio.clamp 的返回值 乘以 决策优势。
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantage
    # 用参考与当前策略的对数概率差构造非负采样惩罚。
    # 将参考与当前策略对数概率差设为固定参考策略对数概率 减去 当前策略对数概率。
    log_ratio = reference_logprobs - logprobs
    # 将采样 KL 惩罚设为torch.exp 的返回值 减去 参考与当前策略对数概率差 减去 1。
    kl = torch.exp(log_ratio) - log_ratio - 1
    # 将参与损失计算的令牌掩码设为mask.to 的返回值。
    selected = mask.to(logprobs.dtype)
    # 满足以下条件时处理该分支：selected.sum 的返回值 等于 0。
    if selected.sum() == 0:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("no trainable assistant tokens")
    # 返回-((torch.minimum(unclipped, clipped) - beta * kl) * selected).sum() 除以 selected.sum 的返回值。
    return (
        # 取值：-((torch.minimum(unclipped, clipped) - beta * kl) * selected).sum()。
        -((torch.minimum(unclipped, clipped) - beta * kl) * selected).sum()
        # 取值：selected.sum 的返回值。
        / selected.sum()
    )


# 执行真实在线采样、独立奖励评估与 DEC-GRPO LoRA 优化。


# 计算模型对已采样输出令牌的条件对数概率。
def token_logprobs(model, call):
    # 按需加载 torch，未使用该后端时无需初始化重依赖。
    import torch

    # 将当前可引用标识或模型令牌设为torch.tensor 的返回值。
    ids = torch.tensor([call["input_ids"] + call["output_ids"]], device=model.device)
    # 将输出首令牌的前驱位置设为单次模型调用['input_ids']的数量 减去 1。
    start = len(call["input_ids"]) - 1
    # 将按采样温度缩放的预测值设为model 的返回值.按采样温度缩放的预测值[0、start:-1] 除以 单次模型调用['temperature']。
    logits = model(input_ids=ids).logits[0, start:-1] / call["temperature"]
    # 将targets设为当前可引用标识或模型令牌[0、start + 1:]。
    targets = ids[0, start + 1 :]
    # 返回torch.log_softmax(logits.float(), dim=-1).gather(1, targets[:, None]).squeeze 的返回值。
    return (
        # 参数 dim：使用 -1。
        torch.log_softmax(logits.float(), dim=-1)
        # 只取得实际生成令牌对应的对数概率。
        .gather(1, targets[:, None])
        # 移除索引产生的单元素维度，保留逐令牌向量。
        .squeeze(1)
    )


# ── 采样任务计划 ──
# 预先展开固定轮次和采样组的精确任务白名单。
def planned_worker_tasks(config, episodes):
    """训练前展开协调器允许的完整任务集合，执行时不动态改写任务。"""

    # 将允许的任务列表设为空列表。
    tasks = []
    # 依次处理指定边界内的序号范围中的训练轮次。
    for epoch in range(config.get("epochs", 2)):
        # 依次处理公开训练任务清单及对应序号中的index、当前训练任务。
        for index, episode in enumerate(episodes):
            # 依次处理指定边界内的序号范围中的组内采样编号。
            for generation in range(config.get("num_generations", 4)):
                # 追加当前记录；目标为 允许的任务列表。
                tasks.append(
                    # 取值：EpisodeTask.model_validate。
                    EpisodeTask.model_validate(
                        {
                            # 取值：当前训练任务['task']。
                            **episode["task"],
                            # 字段 run_id：记录 f'rl-e{epoch}-p{index}-g{generation}'。
                            "run_id": f"rl-e{epoch}-p{index}-g{generation}",
                            # 字段 seed：记录 当前训练任务['task']中键'seed'的值或默认值。
                            "seed": episode["task"].get("seed", 0),
                        }
                        # 取值：EpisodeTask.model_validate 的返回值的结构化字段。
                    ).model_dump()
                )
    # 返回允许的任务列表。
    return tasks


# 校验冻结训练输入后执行采样、奖励计算和策略更新。
# 读取 RL 任务并核对 SFT 与采样任务的知识身份。
def _load_training_episodes(config):
    # 任务清单与 SFT 训练使用相同知识来源。
    episodes = json.loads(Path(config["episode_manifest"]).read_text())
    # 将冻结知识快照指纹设为有效实验配置中键'knowledge_manifest_hash'的值或默认值。
    knowledge_hash = config.get("knowledge_manifest_hash")
    # 满足以下条件时处理该分支：不满足（冻结知识快照指纹） 或 以下条件至少一项成立。
    if not knowledge_hash or any(
        # 取值：e['task']['resource_hashes']中键'knowledge_manifest_hash'的值或默认值 不同于 冻结知识快照指纹。
        e["task"]["resource_hashes"].get("knowledge_manifest_hash") != knowledge_hash
        # 继续限定当前结果的迭代或筛选条件：for e in episodes。
        for e in episodes
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("RL episodes must use the frozen training knowledge manifest")
    # 将SFT 训练来源记录设为Path 的返回值 除以 'training_manifest.json'。
    sft_manifest = Path(config["sft_checkpoint"]) / "training_manifest.json"
    # 满足以下条件时处理该分支：不满足（sft_manifest.is_file 的返回值） 或 json.loads 的返回值中键'knowledge_manifest_hash'的值或默认值 不同于 冻结知识快照指纹。
    if (
        # 取值：不满足（sft_manifest.is_file 的返回值）。
        not sft_manifest.is_file()
        # 继续限定当前结果的迭代或筛选条件：or json.loads(sft_manifest.read_text()).get("knowledge_manifest_hash")。
        or json.loads(sft_manifest.read_text()).get("knowledge_manifest_hash")
        # 取值：冻结知识快照指纹。
        != knowledge_hash
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("RL knowledge manifest differs from SFT")
    # 返回已校验的数据和跨训练阶段共享的知识身份。
    return episodes, knowledge_hash


# ── RL 采样、DEC 优势与优化更新 ──
# 数据完成校验后装配模型、恢复检查点并执行训练。
def train(config):
    # 按需加载 torch，未使用该后端时无需初始化重依赖。
    import torch

    # 引入 AutoModelForCausalLM, AutoTokenizer，供本模块下面的接口使用。
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 引入 PeftModel，供本模块下面的接口使用。
    from peft import PeftModel

    # 引入 create_environment，供本模块下面的接口使用。
    from env.environment import create_environment as build_environment

    # 引入 LocalPolicy，供本模块下面的接口使用。
    from apt_agent.policy import LocalPolicy

    # 引入 AgentRunner，供本模块下面的接口使用。
    from apt_agent.loop import AgentRunner

    # 满足以下条件时处理该分支：有效实验配置['epochs'] 小于 1 或 有效实验配置['num_generations'] 小于 2。
    if config["epochs"] < 1 or config["num_generations"] < 2:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'epochs must be positive and num_generations must be at least two'。
            "epochs must be positive and num_generations must be at least two"
        )
    # 满足以下条件时处理该分支：有效实验配置['learning_rate'] 不大于 0。
    if config["learning_rate"] <= 0:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("learning_rate must be positive")

    # 将identity设为training_identity 的返回值。
    identity = training_identity(
        # 参数 files：资源文件清单。
        config,
        # 把任务清单内容纳入训练身份。
        files=("episode_manifest",),
        # 同时绑定基础模型与固定 SFT 来源权重。
        trees=("base_model_path", "sft_checkpoint"),
    )
    # 将公开训练任务清单设为json.loads 的返回值。
    # 在创建模型之前验证全部输入身份与训练数据。
    episodes, knowledge_hash = _load_training_episodes(config)
    # 将identity['knowledge_manifest_hash']设为冻结知识快照指纹。
    identity["knowledge_manifest_hash"] = knowledge_hash
    # 将identity['source_checkpoints']设为按以下迭代与筛选条件收集的结果。
    identity["source_checkpoints"] = {
        # 取值：e['source_checkpoint']。
        e["source_checkpoint"]: file_hash(e["source_checkpoint"])
        # 继续限定当前结果的迭代或筛选条件：for e in episodes。
        for e in episodes
        # 继续限定当前结果的迭代或筛选条件：if e.get("source_checkpoint")。
        if e.get("source_checkpoint")
    }
    # 将output设为bind_output 的返回值。
    output = bind_output(config["output"], identity, bool(config.get("resume_from")))
    # 保存文本；目标为 output 除以 'config.yaml'。
    (output / "config.yaml").write_text(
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
        config["base_model_path"],
        # 只读取已准备的本地资源，不触发下载。
        local_files_only=True,
    )
    # 按下面的完整表达式计算或检查该状态。
    base = AutoModelForCausalLM.from_pretrained(
        # 参数 torch_dtype：使用 torch.bfloat16。
        config["base_model_path"],
        # 以该训练流程使用的 BF16 精度加载模型。
        torch_dtype=torch.bfloat16,
        # 只读取已准备的本地资源，不触发下载。
        local_files_only=True,
        # 取值：有效实验配置中键'device'的值或默认值。
    ).to(config.get("device", "cuda"))
    # 将语言模型设为PeftModel.from_pretrained 的返回值。
    model = PeftModel.from_pretrained(
        # 参数 is_trainable：使用 真。
        base,
        # 优先恢复已提交权重，否则从 SFT 权重开始。
        resume_path or config["sft_checkpoint"],
        # 启用适配器参数的梯度更新。
        is_trainable=True,
    )
    # 参考策略固定为 SFT 权重，不参加优化，也不承担奖励评判。
    reference_base = AutoModelForCausalLM.from_pretrained(
        # 参数 torch_dtype：使用 torch.bfloat16。
        config["base_model_path"],
        # 以该训练流程使用的 BF16 精度加载模型。
        torch_dtype=torch.bfloat16,
        # 只读取已准备的本地资源，不触发下载。
        local_files_only=True,
        # 取值：有效实验配置中键'device'的值或默认值。
    ).to(config.get("device", "cuda"))
    # 将reference设为PeftModel.from_pretrained(reference_base, config['sft_checkpoint'], is_trainable=False).eval 的返回值。
    reference = PeftModel.from_pretrained(
        # 参数 is_trainable：使用 假。
        reference_base,
        # 参考策略始终使用固定的 SFT 权重。
        config["sft_checkpoint"],
        # 加载的适配器只用于推理，不开启参数训练。
        is_trainable=False,
        # 取值：reference = PeftModel.from_pretrained(reference_base, config['sft_checkpoint'], is_trainable=False).eval()。
    ).eval()
    # 依次处理reference.parameters 的返回值中的p。
    for p in reference.parameters():
        # 调用 p.requires_grad_；目标为 p。
        p.requires_grad_(False)
    # 将优化器设为torch.optim.AdamW 的返回值。
    optimizer = torch.optim.AdamW(
        # 参数 lr：使用 有效实验配置['learning_rate']。
        [p for p in model.parameters() if p.requires_grad],
        # 优化器学习率来自实验配置。
        lr=config["learning_rate"],
    )
    # 满足以下条件时处理该分支：不满足（公开训练任务清单）。
    if not episodes:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("empty episode manifest")
    # 满足以下条件时处理该分支：以下条件至少一项成立。
    if any(e["task"]["split_role"] != "agent_train" for e in episodes):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("RL cannot use Agent-Test")
    # 调用 atomic_json。
    atomic_json(
        # 取值：output 除以 'frozen_training_config.json'。
        output / "frozen_training_config.json",
        {
            # 取值：有效实验配置。
            **config,
            # 字段 world_size：记录 1。
            "world_size": 1,
            # 字段 total_episode_instances：记录 有效实验配置['epochs'] 乘以 公开训练任务清单的数量。
            "total_episode_instances": config["epochs"] * len(episodes),
            # 字段 total_rollouts：记录 有效实验配置['epochs'] 乘以 有效实验配置['num_generations'] 乘以 公开训练任务清单的数量。
            "total_rollouts": config["epochs"]
            # 取值：有效实验配置['num_generations']。
            * config["num_generations"]
            # 取值：公开训练任务清单的数量。
            * len(episodes),
            # 字段 optimization_steps：记录 有效实验配置['epochs'] 乘以 公开训练任务清单的数量。
            "optimization_steps": config["epochs"] * len(episodes),
        },
    )
    # 将已完成优化步数设为0。
    version = 0
    # 将恢复优化步号设为0。
    resume_version = 0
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
        # 调用 torch.set_rng_state；目标为 torch。
        torch.set_rng_state(saved["torch_rng"])
        # 将恢复优化步号设为已保存优化状态['version']。
        resume_version = saved["version"]
        # 满足以下条件时处理该分支：恢复优化步号 不同于 已验证的恢复代际[1]['step'] 或 不满足（0 不大于 恢复优化步号 不大于 有效实验配置['epochs'] 乘以 公开训练任务清单的数量）。
        if resume_version != resume_entry[1][
            # 取值：'step'。
            "step"
            # 取值：不满足（0 不大于 恢复优化步号 不大于 有效实验配置['epochs'] 乘以 公开训练任务清单的数量）。
        ] or not 0 <= resume_version <= config["epochs"] * len(episodes):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("optimizer generation mismatch")
        # 满足以下条件时处理该分支：torch.cuda.is_available 的返回值 且 已保存优化状态中键'cuda_rng'的值或默认值。
        if torch.cuda.is_available() and saved.get("cuda_rng"):
            # 调用 torch.cuda.set_rng_state_all；目标为 torch.cuda。
            torch.cuda.set_rng_state_all(saved["cuda_rng"])

    # 调用 record_run。
    record_run(
        # 取值：output 除以 'training'。
        output / "training",
        # 取值：有效实验配置。
        config,
        # 参数 stage：执行阶段。
        stage="dec_grpo",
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
            # 字段 max_grad_norm：记录 1.0。
            "max_grad_norm": 1.0,
            # 字段 clip_epsilon：记录 有效实验配置中键'clip_epsilon'的值或默认值。
            "clip_epsilon": config.get("clip_epsilon", 0.2),
            # 字段 beta：记录 有效实验配置中键'beta'的值或默认值。
            "beta": config.get("beta", 0.01),
            # 字段 temperature：记录 有效实验配置中键'temperature'的值或默认值。
            "temperature": config.get("temperature", 0.7),
            # 字段 context_tokens：记录 有效实验配置中键'context_tokens'的值或默认值。
            "context_tokens": config.get("context_tokens", 16384),
        },
    )
    # 满足以下条件时处理该分支：恢复权重目录 不是 空值。
    if resume_path is not None:
        # 调用 resume_metrics。
        resume_metrics(output / "training", resume_version)

    # 为当前优化步发布可恢复的完整训练代际。
    def save_generation(step):
        # 保存策略权重、分词器、优化器及随机状态。
        def save(path):
            # 调用 model.save_pretrained；目标为 语言模型。
            model.save_pretrained(path)
            # 调用 tokenizer.save_pretrained；目标为 分词器。
            tokenizer.save_pretrained(path)
            # 调用 torch.save；目标为 torch。
            torch.save(
                {
                    # 字段 optimizer：记录 optimizer.state_dict 的返回值。
                    "optimizer": optimizer.state_dict(),
                    # 字段 torch_rng：记录 torch.get_rng_state 的返回值。
                    "torch_rng": torch.get_rng_state(),
                    # 字段 cuda_rng：记录 条件成立时取 torch.cuda.get_rng_state_all 的返回值，否则取 空值。
                    "cuda_rng": (
                        # 取值：torch.cuda.get_rng_state_all 的返回值。
                        torch.cuda.get_rng_state_all()
                        # 继续限定当前结果的迭代或筛选条件：if torch.cuda.is_available()。
                        if torch.cuda.is_available()
                        # 取值：空值。
                        else None
                    ),
                    # 字段 version：记录 优化步号。
                    "version": step,
                },
                # 取值：path 除以 'optimizer_state.pt'。
                path / "optimizer_state.pt",
            )

        # 调用 plot_metrics。
        plot_metrics(output / "training")
        # 返回publish_checkpoint 的返回值。
        return publish_checkpoint(output, step, identity, save)

    # 满足以下条件时处理该分支：恢复权重目录 是 空值。
    if resume_path is None:
        # 调用 save_generation。
        save_generation(0)
    # 将最终有效检查点设为恢复权重目录。
    final_checkpoint = resume_path
    # 按配置轮数顺序执行采样组、独立奖励与策略优化。
    for epoch in range(config.get("epochs", 2)):
        # 按预先确定的公开任务清单顺序训练；此处不读取测试标签。
        for episode_index, episode in enumerate(episodes):
            # 满足以下条件时处理该分支：已完成优化步数 小于 恢复优化步号。
            if version < resume_version:
                # 把 1 累计到 已完成优化步数。
                version += 1
                # 跳过当前项，继续处理下一项。
                continue
            # 由实际可训练 LoRA 参数计算策略身份，避免仅依赖版本编号。

            # 将h设为hashlib.sha256 的返回值。
            h = hashlib.sha256()
            # 合并当前状态；目标为 h。
            h.update(identity["trees"]["base_model_path"].encode())
            # 依次处理model.named_parameters 的返回值中的name、param。
            for name, param in model.named_parameters():
                # 满足以下条件时处理该分支：param.requires_grad。
                if param.requires_grad:
                    # 合并当前状态；目标为 h。
                    h.update(name.encode())
                    # 合并当前状态；目标为 h。
                    h.update(param.detach().float().cpu().numpy().tobytes())
            # 将实际策略内容身份设为'sha256:' 加上 h.hexdigest 的返回值。
            policy_hash = "sha256:" + h.hexdigest()
            # 在受控作用域中使用(output / 'policy_versions.jsonl').open('a')。
            with (output / "policy_versions.jsonl").open("a") as f:
                # 写入当前产物；目标为 f。
                f.write(
                    # 取值：json.dumps。
                    json.dumps(
                        {
                            # 字段 version：记录 已完成优化步数。
                            "version": version,
                            # 字段 policy_hash：记录 实际策略内容身份。
                            "policy_hash": policy_hash,
                            # 字段 epoch：记录 训练轮次。
                            "epoch": epoch,
                            # 字段 episode_index：记录 训练任务序号。
                            "episode_index": episode_index,
                        }
                    )
                    # 取值：'\n'。
                    + "\n"
                )
            # 调用 archive_incomplete_group。
            archive_incomplete_group(
                # 取值：output。
                output,
                [
                    # 取值：f'rl-e{epoch}-p{episode_index}-g{g}'。
                    f"rl-e{epoch}-p{episode_index}-g{g}"
                    # 继续限定当前结果的迭代或筛选条件：for g in range(config.get("num_generations", 4))。
                    for g in range(config.get("num_generations", 4))
                ],
                # 取值：实际策略内容身份。
                policy_hash,
            )
            # 将当前采样组调查结果设为空列表。
            runs = []
            # 将调用轨迹设为空列表。
            calls = []
            # 将组内终局奖励设为空列表。
            rewards = []
            # 将逐决策信用设为空列表。
            credits = []
            # 依次处理指定边界内的序号范围中的组内采样编号。
            for generation in range(config.get("num_generations", 4)):
                # 将调查任务设为EpisodeTask.model_validate 的返回值。
                task = EpisodeTask.model_validate(
                    {
                        # 取值：当前训练任务['task']。
                        **episode["task"],
                        # 字段 run_id：记录 f'rl-e{epoch}-p{episode_index}-g{generation}'。
                        "run_id": f"rl-e{epoch}-p{episode_index}-g{generation}",
                        # 字段 seed：记录 当前训练任务['task']中键'seed'的值或默认值。
                        "seed": episode["task"].get("seed", 0),
                    }
                )
                # 将交互环境设为build_environment 的返回值。
                env = build_environment(episode["environment"], task)
                # 将策略模型设为LocalPolicy 的返回值。
                policy = LocalPolicy(
                    # 取值：语言模型。
                    model,
                    # 取值：分词器。
                    tokenizer,
                    # 取值：实际策略内容身份。
                    policy_hash,
                    # 参数 seed：随机种子。
                    seed=config["seed"]
                    # 取值：已完成优化步数 乘以 有效实验配置['num_generations']。
                    + version * config["num_generations"]
                    # 取值：组内采样编号。
                    + generation,
                    # 参数 temperature：使用 有效实验配置中键'temperature'的值或默认值。
                    temperature=config.get("temperature", 0.7),
                )
                # 将builder、实际输出令牌上限设为resolve_context 的返回值。
                builder, output_limit = resolve_context(
                    # 字段 context_budget：记录 有效实验配置中键'context_tokens'的值或默认值。
                    {**config, "context_budget": config.get("context_tokens", 16384)},
                    # 字段 max_new_tokens：记录 有效实验配置中键'max_new_tokens'的值或默认值。
                    {"max_new_tokens": config.get("max_new_tokens", 4096)},
                    # 取值：分词器。
                    tokenizer,
                    # 取值：语言模型。
                    model,
                )
                # 将策略模型.新增令牌上限设为实际输出令牌上限。
                policy.max_new_tokens = output_limit
                # 将本次调查产物目录设为output 除以 'rollouts' 除以 调查任务.运行标识。
                run_dir = output / "rollouts" / task.run_id
                # 将已执行调查设为AgentRunner(env, policy, run_dir, builder).run 的返回值。
                run = AgentRunner(
                    # 取值：交互环境。
                    env,
                    # 取值：策略模型。
                    policy,
                    # 取值：本次调查产物目录。
                    run_dir,
                    # 取值：builder。
                    builder,
                    # 参数 source_checkpoint：使用 当前训练任务中键'source_checkpoint'的值或默认值。
                ).run(task, source_checkpoint=episode.get("source_checkpoint"))
                # 释放已打开资源；目标为 交互环境.适配器。
                env.adapter.close()
                # 独立评价进程接收轨迹产物；训练器通过已配置的 RPC 命令
                # 获取奖励，不导入私有标签加载器或直接读取标签文件。
                reward_path = run_dir / "hidden_reward.json"
                # 将待执行的公开命令设为有效实验配置['evaluator_command']。
                command = config["evaluator_command"]
                # 按下面的完整表达式计算或检查该状态。
                if (
                    # 取值：'evaluation.system_metrics' 不属于 待执行的公开命令。
                    "evaluation.system_metrics" not in command
                    # 继续限定当前结果的迭代或筛选条件：or "client" not in command。
                    or "client" not in command
                    # 继续限定当前结果的迭代或筛选条件：or "--socket" not in command。
                    or "--socket" not in command
                    # 继续限定当前结果的迭代或筛选条件：or "--evaluator-uid" not in command。
                    or "--evaluator-uid" not in command
                ):
                    # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                    raise ValueError(
                        # 取值：'trainer must use the isolated evaluator RPC client'。
                        "trainer must use the isolated evaluator RPC client"
                    )
                # 调用 subprocess.run；目标为 subprocess。
                subprocess.run(
                    # 取值：待执行的公开命令 加上 '--run'、本次调查产物目录的文本、'--output'、独立奖励文件的文本。
                    command + ["--run", str(run_dir), "--output", str(reward_path)],
                    # 参数 check：使用 真。
                    check=True,
                )
                # 将独立评价奖励设为json.loads 的返回值。
                reward = json.loads(reward_path.read_text())
                # 满足以下条件时处理该分支：独立评价奖励中键'run_id'的值或默认值 不同于 调查任务.运行标识 或 独立评价奖励中键'policy_hash'的值或默认值 不同于 实际策略内容身份。
                if (
                    # 取值：独立评价奖励中键'run_id'的值或默认值 不同于 调查任务.运行标识。
                    reward.get("run_id") != task.run_id
                    # 继续限定当前结果的迭代或筛选条件：or reward.get("policy_hash") != policy_hash。
                    or reward.get("policy_hash") != policy_hash
                ):
                    # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                    raise ValueError("reward resource mismatch")
                # 将本条轨迹的证据信用设为trace_credit 的返回值。
                credit = trace_credit(
                    # 取值：已执行调查。
                    run,
                    # 取值：独立评价奖励。
                    reward,
                    **{
                        # 取值：key。
                        key: config[key]
                        # 继续限定当前结果的迭代或筛选条件：for key in ("H", "kappa", "alpha", "gamma", "credit_clip")。
                        for key in ("H", "kappa", "alpha", "gamma", "credit_clip")
                    },
                )
                # 追加当前记录；目标为 当前采样组调查结果。
                runs.append(run)
                # 追加当前记录；目标为 调用轨迹。
                calls.append(policy.calls)
                # 追加当前记录；目标为 组内终局奖励。
                rewards.append(reward["terminal_reward"])
                # 追加当前记录；目标为 逐决策信用。
                credits.append(credit["normalized"])
                # 调用 atomic_json。
                atomic_json(
                    # 取值：本次调查产物目录 除以 'rewards_and_credits.json'。
                    run_dir / "rewards_and_credits.json",
                    # 字段 reward：记录 独立评价奖励。
                    {"reward": reward, "credit": credit, "policy_hash": policy_hash},
                )
            # 将逐调用优势设为advantages 的返回值。
            call_advantages = advantages(
                # 参数 lambda_dec：决策信用的优势权重。
                rewards,
                # 传入每条轨迹的逐决策信用。
                credits,
                # 由配置控制决策信用对优势的贡献。
                lambda_dec=config["lambda_dec"],
            )
            # 将计时起点设为time.perf_counter 的返回值。
            started = time.perf_counter()
            # 清空上一优化步的梯度；目标为 优化器。
            optimizer.zero_grad()
            model.eval()  # 关闭随机失活，使新旧策略概率比可比较。
            # 将本组可训练调用数设为按以下迭代与筛选条件收集的结果的总和。
            call_count = sum(len(c) for c in calls)
            # 满足以下条件时处理该分支：不满足（本组可训练调用数）。
            if not call_count:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("rollout group contains no trainable assistant calls")
            # 将本组累计损失设为0.0。
            total_loss = 0.0
            # 依次处理逐项对齐的调用轨迹、逐调用优势中的group、对应决策优势。
            for group, advs in zip(calls, call_advantages):
                # 满足以下条件时处理该分支：group的数量 不同于 对应决策优势的数量。
                if len(group) != len(advs):
                    # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                    raise ValueError("generation/action alignment mismatch")
                # 依次处理逐项对齐的group、对应决策优势中的单次模型调用、当前决策优势。
                for call, adv in zip(group, advs):
                    # 满足以下条件时处理该分支：单次模型调用['policy_hash'] 不同于 实际策略内容身份。
                    if call["policy_hash"] != policy_hash:
                        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                        raise ValueError("off-policy rollout reuse")
                    # 将当前策略对数概率设为token_logprobs 的返回值。
                    current = token_logprobs(model, call)
                    # 在受控作用域中使用torch.no_grad()。
                    with torch.no_grad():
                        # 将固定参考策略对数概率设为token_logprobs 的返回值。
                        ref = token_logprobs(reference, call)
                    # 将采样时的行为对数概率设为torch.tensor 的返回值。
                    old = torch.tensor(call["old_logprobs"], device=current.device)
                    # 将当前训练损失设为clipped_objective 的返回值 除以 本组可训练调用数。
                    loss = (
                        # 取值：clipped_objective。
                        clipped_objective(
                            # 取值：当前策略对数概率。
                            current,
                            # 取值：采样时的行为对数概率。
                            old,
                            # 取值：固定参考策略对数概率。
                            ref,
                            # 取值：当前决策优势。
                            adv,
                            # 取值：torch.ones_like 的返回值。
                            torch.ones_like(current),
                            # 取值：有效实验配置中键'clip_epsilon'的值或默认值。
                            config.get("clip_epsilon", 0.2),
                            # 取值：有效实验配置中键'beta'的值或默认值。
                            config.get("beta", 0.01),
                        )
                        # 取值：本组可训练调用数。
                        / call_count
                    )
                    # 把 finite_loss 的返回值 累计到 本组累计损失。
                    total_loss += finite_loss(loss)
                    # 反向传播当前加权损失；目标为 当前训练损失。
                    loss.backward()
            # 将裁剪前梯度范数设为torch.nn.utils.clip_grad_norm_ 的返回值。
            grad_norm = torch.nn.utils.clip_grad_norm_(
                # 参数 error_if_nonfinite：使用 真。
                model.parameters(),
                # 此训练流程的梯度范数裁剪上限。
                1.0,
                # 梯度范数非有限时立即报错。
                error_if_nonfinite=True,
            )
            # 提交本次优化或调度更新；目标为 优化器。
            optimizer.step()
            # 把 1 累计到 已完成优化步数。
            version += 1
            # 调用 append_metrics。
            append_metrics(
                # 取值：output 除以 'training'。
                output / "training",
                {
                    # 字段 algorithm：记录 'dec_grpo'。
                    "algorithm": "dec_grpo",
                    # 字段 epoch：记录 训练轮次。
                    "epoch": epoch,
                    # 字段 step：记录 已完成优化步数。
                    "step": version,
                    # 字段 episode_index：记录 训练任务序号。
                    "episode_index": episode_index,
                    # 字段 loss：记录 本组累计损失。
                    "loss": total_loss,
                    # 字段 gradient_norm：记录 裁剪前梯度范数的浮点数。
                    "gradient_norm": float(grad_norm),
                    # 字段 assistant_calls：记录 本组可训练调用数。
                    "assistant_calls": call_count,
                    # 字段 reward_mean：记录 组内终局奖励的总和 除以 组内终局奖励的数量。
                    "reward_mean": sum(rewards) / len(rewards),
                    # 字段 reward_min：记录 组内终局奖励的最小值。
                    "reward_min": min(rewards),
                    # 字段 reward_max：记录 组内终局奖励的最大值。
                    "reward_max": max(rewards),
                    # 字段 nonzero_credit_calls：记录 按以下迭代与筛选条件收集的结果的总和。
                    "nonzero_credit_calls": sum(
                        # 取值：c 不同于 0。
                        c != 0
                        # 逐项遍历下面的集合，保持结果与来源记录对齐。
                        for group in credits
                        # 逐项遍历下面的集合，保持结果与来源记录对齐。
                        for c in group
                    ),
                    # 字段 nonzero_advantage_calls：记录 按以下迭代与筛选条件收集的结果的总和。
                    "nonzero_advantage_calls": sum(
                        # 取值：a 不同于 0。
                        a != 0
                        # 逐项遍历下面的集合，保持结果与来源记录对齐。
                        for group in call_advantages
                        # 逐项遍历下面的集合，保持结果与来源记录对齐。
                        for a in group
                    ),
                    # 字段 optimizer_wall_seconds：记录 time.perf_counter 的返回值 减去 计时起点。
                    "optimizer_wall_seconds": time.perf_counter() - started,
                    # 字段 rollout_policy_hash：记录 实际策略内容身份。
                    "rollout_policy_hash": policy_hash,
                },
            )
            # 将最终有效检查点设为save_generation 的返回值。
            final_checkpoint = save_generation(version)
            # 调用 atomic_json。
            atomic_json(
                # 取值：output 除以 'training/state.json'。
                output / "training/state.json",
                {
                    # 字段 epoch：记录 训练轮次。
                    "epoch": epoch,
                    # 字段 episode_index：记录 训练任务序号。
                    "episode_index": episode_index,
                    # 字段 policy_version：记录 已完成优化步数。
                    "policy_version": version,
                    # 字段 optimizer_steps：记录 已完成优化步数。
                    "optimizer_steps": version,
                },
            )
    # 调用 plot_metrics。
    plot_metrics(output / "training")
    # 调用 publish_final。
    publish_final(output, final_checkpoint)
    # 调用 atomic_json。
    atomic_json(
        # 取值：output 除以 'training/summary.json'。
        output / "training/summary.json",
        {
            # 字段 completed_epochs：记录 有效实验配置['epochs']。
            "completed_epochs": config["epochs"],
            # 字段 checkpoint_selection：记录 'last'。
            "checkpoint_selection": "last",
            # 字段 split_role：记录 'agent_train'。
            "split_role": "agent_train",
            # 字段 optimization_steps：记录 已完成优化步数。
            "optimization_steps": version,
            # 字段 planned_optimization_steps：记录 有效实验配置['epochs'] 乘以 公开训练任务清单的数量。
            "planned_optimization_steps": config["epochs"] * len(episodes),
            # 字段 checkpoint_path：记录 final_checkpoint.resolve 的返回值的文本。
            "checkpoint_path": str(final_checkpoint.resolve()),
        },
    )


# 读取 YAML 训练配置并启动 DEC-GRPO。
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
