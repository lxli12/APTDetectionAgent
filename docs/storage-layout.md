# 实验产物与复用

本页描述当前本地代码的新写入规则；没有迁移服务器现有数据。所有路径均为真实目录，不通过软链接展示另一套目录。

## 数据盘

```text
/root/autodl-tmp/
  data/raw_datasets/                     原始数据，沿用服务器路径
  llm-models/                            基础语言模型，沿用服务器路径
  postgresql/                            数据库，沿用服务器路径
  data/processed/
    index.json                          共享产物身份、校验和与真实位置
    <数据集>/<处理类型>/<处理版本>/        图、来源与特征；只复用完整身份一致的产物
  data/sft/<版本>/                       教师轨迹、筛选结果与 decisions.jsonl
  data/rl/<版本>/                        RL 任务输入
  jobs/detectors/
    plan.json                           任务配置路径与 seed 清单
    status.json                         当前队列状态
    configurations/                     队列输入配置
    workers/                            并行任务状态
    logs/                               调度日志
  result/
    index.json                          已准备的检测器与测量状态
    detectors/<数据集>/<方法>/seed-N/<实验名称>/
      config.yaml                       实际执行配置，不链接到可变队列文件
      run.json                          状态、来源、校验和、产物路径、评价状态
      model/weights/                    最佳权重；其他实验可直接引用，不复制
      model/text/                       NODLINK 文本模型（仅需要时）
      model/calibration/                阈值及正常验证标定
      model/inference/                  推理必需的固定资源（仅需要时）
      training/                         loss 原记录、PNG、早停与资源采样
      scores/                           评分分片及读取信息
      evaluation/
        metrics.json                    唯一单次效果摘要，缩进保存
        false-positive-nodes.csv        误报节点明细
      performance/                      显式测量时写入，未测不建空目录
      logs/                             准备与评价日志
    learning/{sft,rl}/<实验名称>/seed-N/
      config.yaml                       实际训练参数
      checkpoints/step-N/                模型/LoRA、优化器状态及恢复校验
      recovery.json                     最新可恢复检查点的实际路径
      training/                         原始指标、PNG、summary.json 与状态
      rollouts/                         仅 RL 产生的调查轨迹、奖励与信用
    test_env/<数据集>/<系统>/<实验名称>/seed-N/
      config.yaml                       策略与任务参数
      traces/                           调查轨迹、告警、证据、恢复状态与使用量
      evaluation/                       由隔离评价命令 --output 指定 metrics.json
      logs/                             角色启动配置
```

方法目录统一为 `velox`、`orthrus`、`ocr_apt`、`nodlink`。检测器实验名称来自配置的 `experiment`；同名目录不允许悄悄覆盖不同参数或代码。SFT/RL 的 `output` 指定实验目录，检查点的真实路径记录在 `training/summary.json`，不生成 `final` 链接。

## 复用规则

- 图和特征只有数据快照、处理参数、方法依赖与 seed 身份一致时才复用，不把学习得到的特征误当所有 seed 的公共输入。
- 权重、标定、评分首次生成在所属实验目录；复用时 `run.json.artifacts` 直接记录原文件路径。不会复制模型，也不会建立指向另一模型的软链接。
- `data/processed/index.json` 是供程序查找和验证已有产物的索引，不是第二套数据。每个实验可通过 `run.json` 查看自身引用，无需理解内容哈希目录。
- 结果目录不生成 `coverage.csv`、覆盖曲线、重复的单次 `metrics.csv` 或 PDF；完整评分仍供后续评价复用。训练和资源明细使用 JSONL，不将大数组塞进指标摘要。
- 训练耗时、准备总耗时、报告生成耗时分别记录。推理/实时性未测时明确为 `not_measured`。
- 旧格式读取保留以保护有效历史产物；新控制器不再写入 `apt/cache`、`deployments`、`configuration` 或 `artifacts` 结果副本。服务器旧数据迁移是单独操作，本轮未执行。

数据目录不赋予 Agent 读取标签的权限。训练端、工具端和私有评价端仍按设计隔离；不能为了目录统一合并角色权限。
