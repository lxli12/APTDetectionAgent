# 流式 APT Agent 当前实现说明

更新日期：2026-12-04。本文是当前实现的导航；原设计和历史日志保存在本地 `archive/`，不作为现行命令或实验结论。

## 完整流程

数据与公开日期配置 → `scripts/data_process.sh` 共享正常窗口和图 → `scripts/run_detectors.sh` 指定方法特征化、训练和正常校准 → 冻结部署 → 独立 detector 测试或 Agent 窗口调查 → 独立评价。

共享阶段独立运行并复用；训练命令必须给出数据集、detector、GPU 和实验名。多个 tmux 可以训练不同方法；训练过程不隐式重建共享输入。Agent 工作时四个 detector 的并发推理由独立配置控制，不因训练拆分改变。

## 调查与可见性

环境以 UTC 对齐的十五分钟事件时间窗口发布数据。模型选择线索和调查动作，环境执行工具并返回可见证据。Memory 跨窗保存案件、任务、笔记、证据引用与告警；下一窗口预取不能扩大当前可见边界。标签仅用于独立评价与授权学习奖励。

所有模型按 `configs/models.yaml` 中的注册名称接入，共用 `configs/agent.yaml` 的统一 256K context 配置。`agent/model_adapter.py` 集中转换固定聊天消息、模型模板、供应商参数及训练响应。历史压缩是独立模型调用并记录轨迹，不是删除原始证据。工具合同、分页和反馈由环境统一处理，不另建调查循环。

## 轨迹与学习

决策按 `traces/agent/calls/win-000001/call-000001.json` 保存，普通调查与历史压缩可以区分。一个窗口有多轮决策。不保存 Agent 或 mini-agent 调查恢复检查点，窗口统计在边界和收尾保存。

每次完整输入、原始响应和解析对象保留；没有记忆操作时不产生空事务。API 网络重试在同一模型调用内部完成，等待、重试次数和退避由 Agent 通用配置控制，不新增调查 step，也不重复执行工具。

可以选择任意已注册模型，从第1窗开始调查并用window_count限定前N窗。detector历史线索可复用，未来缓存仍不可见。SFT/RL训练保留，调查中间窗口分支与断点恢复已删除。

## 文档导航

- [开发与实验流程](development.md)：数据准备、训练、tmux、测试和 Agent 分支命令。
- [仓库结构](repository-layout.md)：源码职责、配置和产物路径。
- [总体架构](architecture.md)：阶段关系、并发与运行状态。
- [Detector 协议](detector-experiment-protocol.md)：正常训练与校准边界。
- [Memory 与 Context](memory.md)、[工具设计](tools.md)：记忆、预算和工具职责。
- [SFT 与 RL](sft-rl.md)：实际轨迹与学习输入。

文档描述实现行为，不把小样本链路验证作为真实数据效果或持续吞吐的证据。
