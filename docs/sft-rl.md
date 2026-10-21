# SFT 与 DEC-GRPO：数据、训练和隔离

核对日期：2026-10-22。本页说明已有训练代码及目标协议，不宣称训练已执行或指标已复现。参数按用户确认与现有 YAML 对齐。训练超参保持原 YAML。

## 1. 共用合同

教师生成、SFT 样本构造、RL rollout 和正式推理共用工具、Memory、时间门控和消息格式。新版五类 Memory 操作见 [memory.md](memory.md)。旧轨迹按历史合同只读，不能重新解释为新动作。

训练侧只能使用 Agent-Train；最终 Agent-Test 不参与选择提示、阈值、规则、checkpoint 或消融参数。基础 detector 的正常训练/验证划分与 Agent 层 Train/Test 是两层协议。没有额外 Agent-level validation set，不使用 DPO，不跨主机拼接调查。

## 2. 教师轨迹与任务族

当前入口为 [trajectory_generation](../src/learning/trajectory_generation/)，教师协议为 [teacher.yaml](../configs/learning/teacher.yaml)。协议配置 Qwen3.5 与 DeepSeek 两个教师，按完整 attempt 混合，各权重 0.5，同任务族配对；这是配置声明，不代表当前服务可用性或已生成样本数。

TaskFamily 标识独立任务来源。同一家族的多个教师、seed 或重试不能计成多个独立任务族。任务构造使用公开时间范围与合法起始状态；数据中的攻击描述和标签不能进入教师上下文。候选轨迹保存教师实际回执、任务族、seed、资源与协议身份。

```bash
apt-trajectories generate --config /path/to/task.yaml --output /path/to/run
apt-trajectories batch --protocol configs/learning/teacher.yaml --episodes /path/to/tasks.json --output /path/to/batch
apt-trajectories select --help
```

batch 默认计划，执行需显式选项。续跑核对已保存计划、资源和检查点；真实动作修改后必须重新执行，不能给编辑过的响应配造工具结果。

滚动 API 别名不等于固定权重。APIClient 保存原始响应正文、响应模型、ID、可用 fingerprint、usage 和请求/响应 hash；响应和实际消息按 Episode 独立存储。记录协议见[开发实验流程](development.md)。

## 3. 轨迹筛选与 SFT 样本

完整运行轨迹包含失败、重试、调试与恢复记录，不能直接整体当作 SFT 数据。生成后按协议做合法性、完整性、去重、覆盖与质量筛选；审核包绑定真实候选身份，区分人工与助手审核。

[学习数据适配器](../src/learning/sft_dataset.py)从实际执行轨迹恢复当轮 messages 和对应 assistant 决策，保持训练/推理格式一致。运行时补齐的路由字段与模型原提议分开；模型目标不包含自动维护日志或工具观察。非法动作不能作为正常正确操作目标。筛选及终止步骤的纳入以适配器与冻结质量规则为准。

分阶段扩充语料应先检查有效任务族、调查能力覆盖与质量，而不是只追求调用次数。原方案的 500→1000→1500+ 是建设计划，不是已完成实验统计。跨数据集采样比例、筛选阈值与训练预算在训练前冻结并存入 manifest。

## 4. SFT 当前默认参数

来源：[sft.yaml](../configs/learning/sft.yaml)，执行：[sft.py](../src/learning/sft.py)。占位路径和 manifest hash 必须在正式准备时解析验证。

| 参数 | YAML 值 |
|---|---|
| base_model | Qwen/Qwen3-8B |
| epochs / learning_rate | 2 / 5e-6 |
| effective_global_batch_size | 16 |
| lora_rank / lora_alpha | 32 / 64 |
| target_modules | q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj |
| warmup_steps | 0 |
| max_sequence_length / length_quantile | 32768 / 0.99 |
| eval_dataset | null |
| checkpoint_interval | 100 |

旧方案的 2e-5、16/32 和 warmup_ratio 不再作为本项目当前默认。未在 YAML 声明的训练参数应查实际实现并写入最终有效配置，不从旧文本推定。本轮不改变优化算法和训练超参。

训练前记录样本量、优化步数、world size、累积步数和 seed。恢复 checkpoint 与模型选择分开；固定协议使用训练终点，不按最终测试表现选择模型。

## 5. DEC-GRPO 的信用分配

当前职责分开：[rl.py](../src/learning/rl.py)负责训练调度，[dec_grpo.py](../src/learning/dec_grpo.py)负责从真实轨迹提取信用与优势，独立评价服务提供奖励。

终局奖励采用项目内部匹配信号；它不是正式节点/攻击检测指标。中间 provisional 评估由 Agent 提交，评价端计算 potential 的变化。GT 和 reward 不回填调查 Memory。

`evidence_credit` 在 H 步回溯范围内，用 kappa 衰减分配三路信用：

- 时间信用：状态改善之前有界范围内的动作。
- Evidence 信用：改善实际引用的证据的生产动作。
- Anomaly lead 信用：异常生产动作经 basis_refs 引导取证，取回证据再被该改善引用。

混合为 `C = alpha × evidence + gamma × lead + (1-alpha-gamma) × temporal`，对可训练动作归一化并裁剪。组内终局奖励标准化后，每步优势为 `A = (R-mean(R))/(std(R)+epsilon) + lambda_dec × normalized_credit`。生产者由原始 ID 关系识别；重复 fetch 不冒充新生产，不以异常分数或知识相似度替代信用。

策略更新使用裁剪目标与参考策略约束。不同 RL 变体从同一 SFT 起点、相同训练协议和环境出发；标准 GRPO 与时间、证据、线索信用消融应独立记录配置。不能把工程 smoke test 当算法消融结果。

## 6. RL 当前默认参数

来源：[rl.yaml](../configs/learning/rl.yaml)。

| 参数 | YAML 值 |
|---|---|
| epochs / learning_rate | 2 / 5e-6 |
| num_generations | 4 |
| H / kappa | 4 / 0.8 |
| alpha / gamma / lambda_dec | 0.4 / 0.3 / 0.3 |
| credit_clip / clip_epsilon / beta | 3.0 / 0.2 / 0.01 |
| temperature | 0.7 |
| Context 输入 / 输出 / 安全余量 | 16384 / 4096 / 256 token |

当前训练循环按 generation 执行 rollout，产物按运行目录隔离；不能宣称已实现多 Worker 并行。目标并行时每个 Episode/Worker 独立事件文件，之后汇总。同组使用同一合法源状态，分叉后各自维护 Memory、Trigger、预算和事件序列。

## 7. 待改造与验收

- 新 Memory 操作、Retriever、Trigger 与 Formatter 完成后，教师/SFT/RL 一起升级合同；旧数据保留版本，不直接套新 schema。
- 新增量事件适配器还原真实模型输入与 assistant 输出，不能将调试日志当训练样本。
- 训练轨迹与研究日志共用身份/事件结构，存储、访问权限及质量规则分别管理。
- 验证参考完整性、组内起始状态一致、rollout 隔离、训练恢复和奖励隔离，再开始正式训练。
- 报告节点/攻击效果、延迟、成本与失败覆盖；不从训练奖励推断测试正确率。
