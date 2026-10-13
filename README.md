# APTDetectionAgent

面向流式溯源图的 APT 调查框架：结合基础检测器、证据驱动的 LLM Agent 与 DEC-GRPO 决策级信用分配，开展可追溯的攻击调查。

**论文：链接待公开。** 本仓库处于研究开发阶段，完整实验矩阵及最终结果尚未完成。

```mermaid
flowchart LR
    D[溯源事件] --> P[数据划分与特征处理]
    P --> M[Velox / ORTHRUS / OCR-APT / NODLINK]
    P --> E[交互环境与图查询工具]
    M --> E
    K[知识检索] --> E
    A[LLM Agent\n上下文与调查记忆] <--> E
    E --> T[交互轨迹与证据]
    T --> G[教师轨迹筛选 / SFT 数据]
    G --> S[SFT]
    S --> R[RL + DEC-GRPO]
    R --> A
    T --> V[检测效果 / 调查效果 / 耗时与资源评价]
    GT[隔离的真实标签] --> V
```

模块与数据目录的详细说明见 [架构说明](docs/architecture.md) 和 [存储说明](docs/storage-layout.md)。参考实现的版本及许可证见 [来源清单](docs/detector-source-manifest.json) 与 [第三方声明](THIRD_PARTY_NOTICES.md)。

## 1. 环境准备（Installation）

| 范围 | 版本与条件 |
|---|---|
| 基础环境与合成示例 | Python ≥ 3.10；本地工程检查使用 Python 3.12 |
| 基础检测器 | PyTorch 2.8.0、PyG ≥ 2.6 且 < 3；完整依赖见 `pyproject.toml` 的 `core` |
| SFT / RL | PyTorch 2.8.0、Transformers ≥ 5.2 且 < 5.3、PEFT ≥ 0.18 且 < 0.19 |
| 真实实验 | Linux、PostgreSQL 数据快照；GPU 训练另需兼容的 NVIDIA 驱动与 CUDA 版 PyTorch |

在仓库根目录，用选定的 Python 环境执行一条安装命令，即可运行下方合成示例及工程测试：

```bash
python -m pip install -e ".[dev]"
```

需要隔离环境时，可先运行 `python -m venv .venv`，再激活 `.venv/bin/activate`。真实模型实验还需要可选依赖：

```bash
python -m pip install -e ".[core,knowledge,runtime]"
```

`torch-scatter` 等扩展须与 PyTorch/CUDA 匹配。现有 AutoDL 环境安装脚本为 `ops/autodl/bootstrap_runtime.sh`，使用 CUDA 12.8 构建；它含服务器路径和下载操作，不用于本地快速开始。NODLINK 的文本依赖与真实数据输入仍须按方法说明预检，基础安装不代表四模型实验环境全部就绪。

## 2. 快速开始（Quick Start）

以下最小示例使用仓库内的合成图，调用真实的环境与工具接口；**不需要 GPU、数据库或 API 密钥，也不运行模型训练或衡量检测效果**。

在仓库根目录运行：

```bash
export PYTHONPATH="$PWD/src"
python -m scripts.demo --config configs/demo.yaml
```

示例读取三个合成事件，输出工具状态、观察到的节点数和证据卡片数；正常输出的 `status` 为 `ok`。可在 `configs/demo.yaml` 调整 `sample_size`。

真实运行的配置入口：

| 文件 | 用途 |
|---|---|
| `configs/paths.example.yaml` | 数据、缓存与结果路径说明；复制到本机配置后填写实际路径 |
| `configs/detectors/registry.yaml` | 检测器、数据分区、seed、早停、阈值和数据来源 |
| `configs/detectors/profiles/` | Velox / ORTHRUS 的参考模型参数 |
| `configs/detectors/queue.yaml` | 训练队列并发数与资源门槛 |
| `configs/agent.yaml` | Agent / 对比系统运行矩阵及每项运行配置位置 |
| `configs/learning/{teacher,sft,rl}.yaml` | 轨迹生成、SFT 和 RL 参数 |
| `prompts/agent.txt` | Agent 与教师共用的交互提示词 |

正式配置中的 `CONFIRMED_DATA_DISK`、`REPLACE_*` 等占位值必须替换为实际路径、数据快照和文件身份。配置文件不保存密码或 API 密钥；使用环境变量或受限凭据文件。`configs/paths.example.yaml` 是路径模板，不会自动覆盖其他 YAML。

SFT 输入位于 `/root/autodl-tmp/data/sft/<版本>/`，RL 任务输入位于 `/root/autodl-tmp/data/rl/<版本>/`。权重、日志和指标写入数据盘结果目录，不写入源码目录。

## 3. 主实验复现（Reproducing Results）

下面列出当前可用入口。真实数据、有效配置和模型依赖是前提；这些命令不表示完整论文实验已完成。所有命令在仓库根目录执行，沿用上面的 `PYTHONPATH` 设置。

### 基础检测器

准备单份已配置的 Agent-Train 检测器任务：

```bash
apt-detector --config /root/autodl-tmp/jobs/detectors/configurations/<任务配置>.json \
  --split agent_train prepare --output /root/autodl-tmp/result/<准备结果>.json
```

接续已有训练矩阵：

```bash
python -m scripts.run_detectors \
  --config configs/detectors/queue.yaml --resume --workers 2
```

矩阵入口读取配置数据根目录下的 `jobs/detectors/plan.json`，复用已完成产物，并逐项进行训练与效果评价。它要求计划及各任务配置已经存在，不会仅凭示例 YAML 自动生成数据快照。四种方法在八个 Agent-Train 数据集上使用五个 seed：`12、42、3407、2026、2027`；正常验证集早停默认 patience 为 5，恢复最佳验证权重，测试标签不参与选模。

结果：`/root/autodl-tmp/result/detectors/<数据集>/<方法>/seed-N/<实验名称>/`。检测效果与训练记录分开保存；尚未测量的推理耗时和实时性不填成 0。

### 轨迹生成、SFT 与 RL

先规划教师生成任务；检查实际输入后加 `--execute` 执行：

```bash
apt-trajectories batch \
  --protocol configs/learning/teacher.yaml \
  --episodes /root/autodl-tmp/data/sft/<版本>/episodes.json \
  --output /root/autodl-tmp/data/sft/<版本>/trajectories
```

轨迹筛选与转换参数由 `apt-trajectories select --help` 查看，质量检查和评价仍使用隔离的评价服务。将筛选后的数据路径填入 SFT 配置，将训练任务清单填入 RL 配置，然后执行：

```bash
bash scripts/train_sft.sh --config configs/learning/sft.yaml
bash scripts/train_rl.sh --config configs/learning/rl.yaml
```

`learning/rl.py` 执行普通采样和优化流程，调用 `learning/dec_grpo.py` 的证据信用与优势计算。结果位于 `/root/autodl-tmp/result/learning/{sft,rl}/<实验名称>/seed-N/`，保留有效配置、检查点、原始指标和 PNG 曲线。

### Agent 与对比实验

填入 `configs/agent.yaml` 引用的任务、模型、输入清单和角色启动配置；默认命令只输出计划：

```bash
python -m scripts.run_agent --config configs/agent.yaml
python -m scripts.run_agent --config configs/agent.yaml --execute
```

测试运行只核验声明的输入文件和当前配置，不再要求 A–L 阶段账本。创建或检查测试输入清单：

```bash
apt-control prepare-inputs --resources <资源名称到绝对路径的JSON> --output <输入清单.json>
apt-control check-inputs <输入清单.json>
```

`configs/agent.yaml` 中现有 `frozen_inventory` / `freeze_hash` 字段引用此清单及其输出哈希，不要求其他阶段完成。Agent 只能获取公开输入身份，标签仍由评价端单独读取。

Agent 评价参数和跨 seed 报告入口：

```bash
python -m evaluation.system_metrics --help
python -m evaluation.system_metrics report --help
```

结果目录为 `/root/autodl-tmp/result/test_env/<数据集>/<系统>/<实验名称>/seed-N/`。比较五个 seed 的完整结果，同时报告检测效果、误报、调查证据、TTD、时间及资源消耗；不以单个最佳 seed 代替全部结果。
