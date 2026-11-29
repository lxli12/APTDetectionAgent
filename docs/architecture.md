# Agent 总体设计

更新日期：2026-11-29。本文描述当前代码，不代表真实数据效果或服务器吞吐结论。操作步骤见 [开发与实验流程](development.md)。

## 阶段与职责

1. `scripts/data_process.sh` 独立准备数据集正常 train/validation 窗口和共享 SQLite 图。
2. `scripts/run_detectors.sh` 仅对指定方法做特征化、训练、正常校准和冻结发布。多个 tmux 可以分别训练不同方法，共享准备不在训练中隐式重建。
3. 独立 detector 测试每次指定一个方法和 GPU，与 Agent 复用相同的冻结窗口推理实现；Agent 每个窗口内按 `detector_inference.workers` 并发，单个 detector 跨窗口保持顺序。
4. Agent 调查当前可见窗口，保存决策、记忆和窗口检查点；标签只进入独立评价及学习奖励。

`preprocessing/dataset.py` 管公开元数据和 Parquet 查询，`events.py` 管窗口导出，`graphs.py` 管图存储，`featurization.py` 管共享准备和方法特征。`detectors/training.py` 管训练与校准，`native.py` 管常驻方法进程，`service.py` 管并发发布。`environment/apt_env.py` 管工具、回放和可见性；`agent/` 管模型、上下文、记忆、决策与恢复；`learning/` 和 `evaluation/` 分别负责学习与独立评价。

## 配置与运行资源

路径由 `configs/paths.yaml` 定义；种子、窗口长度和研究分区由 `configs/experiment.yaml` 定义；数据来源、方法和算法参数分别位于 `preprocessing.yaml`、`detectors.yaml` 和 `detectors/`。

训练命令必填数据集、方法、GPU 编号和实验名。`--gpu 6` 直接使用 `cuda:6`，训练脚本清除继承的 GPU 可见性映射。CPU 与词向量线程分别读取 `configs/execution.yaml` 的 `cpu_threads` 和 `embedding_workers`。训练选择不修改 Agent 推理设备或四路并发配置。

所有接入模型共用 `configs/agent.yaml` 的 context 预算：32768 总容量、23552 输入、8192 输出、1024 安全余量。模型通过 `models` 中的名称选择，不由教师或学生角色决定预算。

## 窗口、轨迹与恢复

窗口是事件时间的半开十五分钟区间；计算耗时不是窗口长度。下一窗预取不向模型公开未来线索。训练和调查所用数据范围遵循公开日期和当前窗口可见性。

一个窗口可以有多次决策。调查与历史压缩模型调用保存于 `traces/agent/decisions/win-000001/dec-000001.json` 等可读路径。历史压缩通过 `agent/context.py` 和 `agent/agent.py` 执行，记录与普通调查调用区分，不能说成不调用模型的确定性压缩。

窗口检查点另存于 `runtime/agent/checkpoints/win-000001.json`，表示该窗开始调查前的状态。`--source-run` 配合 `--from-window 10 --window-count 1` 只调查第 10 窗；detector 历史线索复用，未来缓存仍不可见。detector 最新续算状态与 Agent 各窗检查点分别保存。格式及模块职责见 [仓库结构](repository-layout.md)。
