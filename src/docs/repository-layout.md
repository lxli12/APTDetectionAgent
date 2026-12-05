# 仓库结构与产物职责

更新日期：2026-12-05。执行步骤见 [开发与实验流程](development.md)，算法边界见 [Detector 协议](detector-experiment-protocol.md)。

## mini-agent角色目录

[tool_route方案](tool-route-plan.md)沿用同一实验根outputs/<dataset>/agent/<exp_name>/，只将分类目录下的角色切换为mini-agent，例如traces/mini-agent、runtime/mini-agent、logs/mini-agent。共享environment不复制，主Agent正式告警仍在predictions/agent；mini-agent选择结果不是恶意节点预测。配置、检查和清理须覆盖两种角色，不扩大实验根删除范围。

## 发布目录与运行目录

仓库根目录保留 Git 管理文件、本地协作要求、环境和运行资源；所有可发布内容位于 `src/`，包括配置及默认值。服务器可以精确覆盖整个 src，而 `.venv`、`.env`、缓存、data/datasets 和 outputs 保持在外层。`configs/paths.yaml` 的 root 指向外层运行根目录，公开元数据位于 src/data/metadata。发布命令和容器启动方式见 development.md。

## 源码与配置

| 路径 | 职责 |
|---|---|
| `apt_detection_agent/__main__.py` | 包级命令分派。 |
| `preprocessing/dataset.py` | 公开日期、元数据及 Parquet 查询。 |
| `preprocessing/events.py` | 事件词表、正常窗口导出和来源读取。 |
| `preprocessing/graphs.py` | 正常窗口的共享 SQLite 图。 |
| `preprocessing/featurization.py` | 独立共享准备、四种方法特征化；训练阶段只复用共享图。 |
| `detectors/configuration.py`、`commands.py` | 方法与来源配置、训练/共享准备/状态命令。 |
| `detectors/training.py` | 单方法特征化、训练、校准和冻结发布。 |
| `detectors/features/`、`models/` | 方法特有特征和模型。 |
| `detectors/artifacts.py` | 部署配置引用、校准装载和评分流。 |
| `detectors/native.py`、`service.py` | 常驻推理进程、窗口并发与结果发布。 |
| `environment/apt_env.py`、`windows.py` | 调查环境、事件时间窗口、可见性与任务范围。 |
| `environment/event_store.py` | 决策记录、可读 detector 窗口及续算状态。 |
| `environment/tools/` | 工具合同、分派、取证和线索查询。 |
| `agent/` | 模型接入、预算、记忆、调查循环和轨迹。 |
| `baselines/<method>/`、`baselines/commands.py` | 每个系统 baseline 独立目录；方法模型、数据、作者流程和运行实现位于方法目录，共用命令入口位于外层。不调用项目 Agent 的调查循环。 |
| `agent/model_adapter.py` | 固定消息格式、供应商参数映射、官方聊天模板调用、响应解析与训练消息转换。 |
| `learning/` | 模型轨迹采样、样本筛选、ms-swift 原生训练入口与 rollout/DEC 扩展。 |
| `evaluation/` | 独立标签读取、detector 测试与 Agent 评价。 |
| `utils/` | 配置路径、原子发布、存储、日志和资源统计。 |
| `utils/pics.py` | 实验与论文离线可视化；`attack-timeline` 绘制单次攻击的分窗子图，`window-graph` 绘制真实溯源连接及节点状态，`window-nodes` 仅展示节点存在，`window-tsne` 为可选降维图。均复用标签和 NODLINK 异常结果并导出 PDF。使用方式见 [开发与实验流程](development.md#实验与论文可视化)。 |
| `apt_detection_agent/prompts/` | `system.txt` 与 `history_compaction.txt` 提示词。 |

表内省略了发布目录 `src/`；Python 模块还省略公共前缀 `apt_detection_agent/`。`baseline/` 只保留本地上游参考，正常训练和推理不依赖它；授权与固定来源见 `THIRD_PARTY_NOTICES.md`。

`configs/paths.yaml` 是路径来源；`experiment.yaml` 管种子与窗口；`preprocessing.yaml` 管数据来源；`detectors.yaml` 选方法；`detectors/` 管算法；`execution.yaml` 管数据读取线程和检测器运行资源。`agent.yaml` 管模型无关的调查、统一预算及 API 重试策略；`models.yaml` 管模型接入、分词器和实际容量元数据。学习配置位于 `configs/learning/`，不在文档重复维护数值默认值。

## 脚本

| 脚本 | 执行阶段 |
|---|---|
| `scripts/data_process.sh` | CPU 共享正常窗口和图准备；数据集、实验名必填。 |
| `scripts/run_detectors.sh` | 一个指定方法的特征化、训练和校准；数据集、方法、GPU、实验名必填。 |
| `scripts/eval_det_base.sh` | 指定一个已冻结 detector 的窗口推理和评价；数据集、方法、GPU、实验名必填。 |
| `scripts/run_agent.sh` | 按模型名准备任务、从头运行调查。 |
| `scripts/eval_agent.sh` | 读取已保存调查进行评价。 |
| `scripts/eval_base_llm.sh` | 指定系统 baseline、注册 LLM 和流式/离线协议；默认运行后独立评价，也可单独 train/run/evaluate。 |
| `scripts/train_sft.sh`、`scripts/train_rl.sh` | 独立策略学习阶段。 |

## 实验目录

```text
APTDetectionAgent/outputs/<datasets_name>/
├── pics/                        离线实验分析和论文可视化，不参与模型运行
│   └── <prepare_path>/<detector>/
│       ├── attack-timeline/<start>-<count>/<attack>/
│       │   ├── attack-timeline.pdf       虚线分窗的真实攻击子图，支持共享实体和连续紧凑排版
│       │   ├── attack-timeline.json      UUID、完整属性、逐窗状态、关系时间及实际排版参数
│       │   └── timeline-layout.json      定制示例的排版参数，可通过 --layout-json 复用
│       ├── window-graph/<start>-<count>/
│       │   ├── win-000008.pdf             完整窗口的真实有向连接与节点状态
│       │   ├── win-000008-nodes.csv       节点编号、UUID、类型、坐标和状态
│       │   ├── win-000008-relations.csv   有向端点和关系的聚合事件次数
│       │   ├── win-000008-events.csv      未截断的原始事件明细
│       │   └── counts.csv                节点、原始事件、类型关系及连接数量
│       ├── window-nodes/<start>-<count>/
│       │   ├── win-000008.pdf    每窗每节点一个点，无时间轴，坐标仅用于排版
│       │   ├── win-000008.csv    UUID、排版坐标、真实标签和节点异常预测
│       │   └── counts.csv       每窗去重节点数、标签数量及异常成员数
│       └── window-tsne/<start>-<count>/
│           ├── win-000008.pdf    可选的逐窗 t-SNE
│           └── win-000008.csv    对应 UUID、坐标、真实标签及异常成员
├── <prepare_path>/               共享准备、检测器训练和独立测试
│   ├── artifacts/
│   │   ├── shared/               原有事件、图、universe 和 index，内部布局不变
│   │   └── <detector>/           deployment.json、features/、model/、calibration.json
│   ├── results/<method>/         冻结配置、训练指标、资源统计和评价结果
│   ├── predictions/<detector>/   独立测试评分和节点明细
│   ├── logs/<method>/            准备、训练和独立测试日志
│   └── runtime/                  共享准备锁和检测器训练任务状态
└── agent/<exp_name>/             Agent 调查独立输出
    ├── results/agent/            config.yaml、资源统计和调查评价
    │   ├── node_comparison.json  首次发布/最终有效节点及指标、告警版本时间
    │   └── per_attack.json       官方攻击时段、首次正确检出与 Agent TTD
    ├── predictions/agent/investigation/
    │   ├── cases.json            案件最终工作状态
    │   └── alert_history/<alert_id>/
    │       └── version-000001.json 每个版本的完整告警
    ├── logs/agent/               调查日志
    ├── logs/<detector>/          本次调查的 detector 推理日志
    ├── traces/agent/calls/
    │   └── win-000001/call-000001.json
    └── runtime/
        ├── environment/windows/ 可读线索和最新 detector 续算状态
        └── agent/               最终运行信息及执行设备
```

事件时间 TTD、调查工作 TTD、静态覆盖及各方法结果目录统一见[评估比较协议](comparisons.md#评估结果的含义与位置)。

`run_agent.sh` 的 `--datasets_name`、`--prepare_path` 和 `--exp_name` 必填。`prepare_path` 只填写准备目录名，例如 `26112802`；图和 detector 产物从 `outputs/<datasets_name>/26112802/` 读取，不会在 Agent 目录下重新训练。

系统 baseline 调查位于同级的 `outputs/<dataset>/baselines/<exp_name>/`，内部仍使用 `artifacts/results/predictions/logs/traces/runtime/<method>` 分类；训练保持原准备实验布局。模型调用保存在 `traces/<method>/calls/win-*/call-*.json`，最终报告和结构化结果位于 `predictions/<method>/`，独立指标和 TP/FP/FN 清单位于 `results/<method>/`。详细配置、调用链和差异见 [comparisons.md](comparisons.md)。

`deployment.json` 引用 `results/<detector>/config.yaml` 中的冻结推理配置；阈值正文保存在校准产物，装载时读取。配置不复制到 OCR `fit.json`；训练和推理所需的实际资源仍保留。检测器元数据不包含源码审计清单、Git commit、特征 hash 或 SHA 任务编号。

## 决策与窗口缓存

一个窗口对应多轮决策，不是一窗一个决策。`calls/` 保存可读交互记录；Agent 与 mini-agent 不再保存调查恢复检查点。历史压缩也保存为调用记录；学习适配器只按其筛选规则提取调查决策。

`call_index` 在每个窗口内为调查与摘要调用共同编号，`step_index` 只编号调查决策尝试，失败尝试也计入；网络重试发生在同一次模型调用内部，不新增 call 或 step。每次完整输入、供应商原始响应和解析对象均保留。没有记忆操作时不保存空事务；固定工具配置保存在运行配置中。

Agent 从第1窗建立新调查；detector 已发布历史线索按窗口保存，最新续算二进制另存。模型可见性始终限制在当前及更早窗口。源运行目录是路径引用目标，分支仍依赖它时不能删除。

SFT/RL 使用同一实验分类：模型检查点在 `artifacts/{sft,rl}/`，配置和结果在 `results/`，窗口任务及 rollout 状态在 `runtime/`，训练恢复由 ms-swift 原生 checkpoint 管理。模型批次状态和候选索引分别在 `runtime/trajectories` 与 `results/trajectories`。

当前文档随 src 发布；外层 `docs/archive/` 保存本地历史设计与实验证据，不参与当前运行，也不上传 GitHub。

四种方法的选模规则和轮次统一在 `results/<method>/fit.json`。不再生成 `model-selection.json`，不搜索 `model_epoch_*`。ORTHRUS 的正常特征目录为 `features/train/` 和 `features/validation/`，文件名为 `win-000001.pt` 等。成功发布会清除任务状态里的旧 `error_type`。

独立测试每次只选择一个方法，`--gpu` 使用原始设备编号。四个 tmux 可以分别选择四种方法，评分位于各自 `predictions/<method>/`，评价及协调进程统计位于各自 `results/<method>/`；不再共同写 `runtime/resources.json`。测试不修改冻结配置、模型、校准或 Agent 推理设备。

学习环境和产物合同见 [SFT/RL](sft-rl.md)：`requirements-learning.txt` 引用基础依赖，检测器、Agent和学习共用外层`.venv`；训练 checkpoint 由 ms-swift 原生管理。

Agent 的检测效果、逐攻击明细、运行资源（含 mini-agent）、工具统计和逐窗时段分别落在 `results/agent/{metrics,per_attack,resources,tool_use,window_timings}.json`。window_timings 保存累计调查时钟、告警版本实际输出 UTC、窗口前置处理和阻塞等待，在窗口边界及收尾写出；resources 分别汇总 Agent 工作、前置工作和等待，不能直接相加。独立 evaluate 在 per_attack 保存首次正确告警的 agent_investigation_ttd_seconds，从官方攻击开始所在窗口开放起累计调查工作；最终节点覆盖仍使用最终有效告警。字段与计时边界见 [架构说明](architecture.md)。
