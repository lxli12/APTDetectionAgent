# 代码架构

本地 `/Users/llliiix/APTDetectionAgent` 是修改源；服务器只接收检查过的版本。源码位于系统盘，输入数据与实验产物位于数据盘。本文件描述 2026-10-12 用户确认的目录，不表示实验已经完成。

```text
src/
  main.py                  命令入口
  config.py                配置校验、检测器能力和模型参数
  storage.py               可读产物路径、内容索引、原子发布与历史读取
  runtime_metrics.py       loss、时间与资源原始记录
  apt_agent/
    loop.py                Agent 调查循环
    policy.py              模型调用和动作解析
    context.py             上下文组装
    memory.py              调查记忆
  env/
    environment.py         时间推进和数据可见范围
    schemas.py             交互数据结构
    tools.py               工具执行
    tool_server.py         工具通信、进程隔离
    knowledge.py           知识访问
    trace.py               交互轨迹
  preprocessing/
    datasets.py            数据来源、划分、关系与日期映射
    graphs.py              图、时间批次和邻居
    features.py            各方法的特征处理
  detectors/
    models.py              四种模型及其必要计算层
    training.py            训练、验证、早停与准备
    inference.py           模型评分和阈值处理
    service.py             环境访问检测器的接口
  learning/
    trajectory_generation/
      generate.py          教师轨迹生成及命令入口
      filter.py            轨迹质量检查和筛选
    sft_dataset.py         轨迹转 SFT 样本
    sft.py                 SFT 训练
    rl.py                  RL 采样、优化与检查点
    dec_grpo.py             证据信用与决策优势计算
  evaluation/
    ground_truth.py        私有标签，禁止进入策略输入
    detection_metrics.py   检测效果与统计
    system_metrics.py      耗时、资源、实时性、Agent 与 TTD
```

`configs/` 保存可调参数；没有 `configs/experiments/`。`configs/agent.yaml` 由 Agent 流水线读取，检测器声明、参考模型参数和资源调度分别在 `configs/detectors/`。`configs/learning/` 保存教师、SFT、RL 配置。`prompts/agent.txt` 为教师和 Agent 共用的工具协议提示词，避免两份内容漂移。

`scripts/` 负责实验流水线，`ops/` 负责服务器安装、发布和维护。运行时不导入 scripts 或 ops。资源清单与内容校验放在 storage.py，轨迹筛选放在 learning/trajectory_generation/filter.py，进程隔离放在 env/tool_server.py；不设置阶段账本。测试在根目录 `tests/`，纳入版本控制。

## 依赖与接口

Agent 通过 environment/tools 与数据、检测器、知识交互；记忆属于 Agent 状态。工具服务只传输请求，不复制工具算法。轨迹由 env.trace 记录，评价模块读取轨迹计算指标。教师与 RL 使用同一 Agent/环境接口。DEC-GRPO 模块没有训练调度、模型加载和服务器操作。

四种模型位于 models.py。Velox 与 ORTHRUS 显式检查不同的编码器类型，共享边类型预测目标；OCR-APT 和 NODLINK 保留各自的网络及损失。普通导入统一置顶，可选 GPU/训练库按需加载。模型方法来自固定参考实现，不因目录调整自行修改文本特征或评价口径。

## 配置规则

SFT/RL 的轮数、学习率、批量/采样组和 DEC 参数由配置传入实际调用，恢复训练仍核验完整配置身份。检测器正常验证早停由 fit.early_stopping 控制，现有协议值保持不变。NODLINK 的批大小、学习率和权重衰减可配置，默认仍为参考值。队列磁盘、显存、内存、采样间隔位于 configs/detectors/queue.yaml，不是模型算法常量。

原始记录由 runtime_metrics 采集，评价函数计算指标。跨 seed 统计使用现有评价入口，不增加 summarize.py。不通过放宽身份/数据隔离检查让测试通过。

## 数据位置

SFT 输入：`/root/autodl-tmp/data/sft/<版本>/`；RL 任务输入：`/root/autodl-tmp/data/rl/<版本>/`。训练输出为 `/root/autodl-tmp/result/learning/{sft,rl}/<运行>/`。检测器结果沿用 `result/detectors/<数据集>/<方法>/seed-N/`，Agent 结果沿用 `result/test_env/<数据集>/<系统>/`。配置必须在使用前填入真实输入和身份信息，不因整理自动启动实验。

## 本地验证边界

产物路径调整后，本地完整工程回归 247 passed、26 skipped；跳过项含模型重依赖和数据库集成环境，不替代 GPU 实验。Black 检查通过；Pyflakes 仅保留参考 OCR-APT 的两处 TorchScript overload 重名提示。合成环境示例与命令入口已验证。服务器未同步，正式实验未启动。

产物新路径及复用关系以 [存储说明](storage-layout.md) 为准；本轮接口检查与尚缺实现见 [实现检查](implementation-review.md)。
