# 轨迹、SFT 与 RL

更新日期：2026-11-29。本文说明当前数据与执行关系，不宣称已完成真实数据训练或取得指标。具体学习超参数以 `configs/learning/sft.yaml`、`rl.yaml` 为准。

## 按模型名称生成轨迹

所有模型使用同一个 Agent 和 Runner，由 `configs/agent.yaml` 的模型名称选择；不按教师、学生另设调查流程或 context 预算。统一 32K：23552 输入、8192 输出、1024 安全余量。

先完整调查并保留某个源运行，再从不同窗口分支。第 x 窗检查点表示该窗开始调查前的状态；x=10、n=1 只调查第 10 窗，x=10、n=3 调查第 10、11、12 窗。用独立实验名选择另一模型，不转移源模型权重或采样状态。

```bash
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name glm_win10 --model glm-5.3 \
  --source-run outputs/theia_e3/agent/source_run --from-window 10 --window-count 1
bash scripts/run_agent.sh run --datasets_name theia_e3 --prepare_path 26112802 --exp_name glm_win10
```

`--source-run` 复用源检查点的调查状态及 detector 线索；`--reuse-detectors-from` 只复用线索，从新调查开始。线索无需重新推理，未来缓存仍不可见。源产物被分支引用时必须保留。

## 可读轨迹和恢复状态

`traces/agent/decisions/win-000010/dec-000001.json` 保存一轮调用及相关事件，包括实际模型输入、响应、反馈与关联信息；历史压缩也作为独立调用记录。一个窗口可以有多次调用。`runtime/agent/checkpoints/win-000010.json` 另保存窗口开始前的环境和记忆状态，不能把决策文件当作恢复检查点。

`agent/trace.py` 读取当前目录格式；`learning/trajectories.py` 复用 Agent 生成轨迹和窗口分支；`learning/dataset.py` 提取真实 messages 与 assistant 调查决策。旧 JSONL/正文 hash 存储格式不作为兼容输入。

批量构造入口：

```bash
python -m apt_detection_agent.learning.trajectories checkpoint --run outputs/theia_e3/agent/source_run --window 10 --output /tmp/win10.json
# 将选定检查点路径写为 JSON 数组 /tmp/paths.json，再生成窗口片段任务。
python -m apt_detection_agent.learning.trajectories construct --checkpoints /tmp/paths.json --window-count 3 --output /tmp/episodes.json
```

模型批次的计划与执行参数见同模块 `batch --help`。只有实际执行产生的响应和工具反馈才构成轨迹，不能给修改过的模型回答配造结果。

## SFT 与奖励边界

SFT 样本可以来自合法的窗口片段，不要求每条样本覆盖整个数据集。模型训练目标由真实调查决策构造；工具观察不是模型目标。历史压缩记录保留供查看与用量统计，不自动作为调查决策监督目标。

样本筛选和来源管理由 `learning/dataset.py` 负责；学习阶段的配置、模型与优化器恢复由 `learning/checkpoint.py` 管理。恢复与模型选择是不同概念。SFT、RL 都通过对应脚本要求显式数据集和实验名；先准备真实学习输入，再启动正式训练，不从文档推定未执行的样本量。

Agent-Train 与 detector 的 benign train/validation 是两层划分。RL 奖励可以读取 Agent-Train 标签，最终 Agent-Test 标签只供独立评价，不能回填模型上下文、工具或调查记忆。`learning/reward.py` 计算证据、线索和时间信用；具体公式及系数以其实现和 RL 配置为准，不从训练奖励推断测试正确率。

运行产物、工具错误和模型用量用于分析实际失败与成本；是否完成窗口片段和是否完成整个流分别由终止原因表示。启动成功、小样本验证和完整实验效果必须分别报告。
