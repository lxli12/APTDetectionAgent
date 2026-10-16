# 实验脚本

配置保存在根目录 `configs/`，源码在 `src/`，服务器部署和维护在 `ops/`。

- `python -m scripts.demo --config configs/demo.yaml`：运行不依赖数据库、GPU 或 API 的合成环境示例。
- `python -m scripts.run_detectors --config configs/detectors/queue.yaml --resume --workers 2`：执行已准备的检测器训练计划，复用有效结果。
- `python -m scripts.run_agent --config configs/agent.yaml`：检查配置并输出 Agent 实验计划；添加 `--execute` 执行。
- `bash scripts/train_sft.sh --config configs/learning/sft.yaml`：SFT 训练。
- `bash scripts/train_rl.sh --config configs/learning/rl.yaml`：RL 训练，调用 DEC-GRPO 实现。

实际训练前须配置数据、模型和服务地址。测试输入清单由 `apt-control prepare-inputs` 生成、`check-inputs` 校验；不需要阶段账本。完整准备条件和命令见根目录 README。

CADETS 流式 Agent 诊断使用 `configs/agent-cadets.yaml`。`python -m scripts.agent_train prepare --config configs/agent-cadets.yaml --job <任务目录> --knowledge <已构建知识索引> --tool-uid <工具用户UID>` 生成隔离运行配置；工具和策略分别由 `ops/autodl/launch.py` 启动。运行结束后，评价用户执行 `python -m scripts.agent_train evaluate --config configs/agent-cadets.yaml --output <结果目录>`，GT 不进入策略或工具进程。
