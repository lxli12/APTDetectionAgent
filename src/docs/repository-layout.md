# 仓库结构与产物职责

更新日期：2026-11-30。执行步骤见 [开发与实验流程](development.md)，算法边界见 [Detector 协议](detector-experiment-protocol.md)。

## mini-agent角色目录

[tool_route方案](tool-route-plan.md)沿用同一实验根outputs/<dataset>/agent/<exp_name>/，只将分类目录下的角色切换为mini-agent，例如traces/mini-agent、runtime/mini-agent、logs/mini-agent和results/mini-agent。共享environment不复制，主Agent正式告警仍在predictions/agent；mini-agent选择结果不是恶意节点预测。配置、检查、清理和恢复须覆盖两种角色，不扩大实验根删除范围。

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
| `detectors/features/`、`detectors/models/` | 方法特有特征和模型。 |
| `detectors/artifacts.py` | 部署配置引用、校准装载和评分流。 |
| `detectors/native.py`、`service.py` | 常驻推理进程、窗口并发与结果发布。 |
| `environment/apt_env.py`、`windows.py` | 调查环境、事件时间窗口、可见性与任务范围。 |
| `environment/event_store.py` | 决策记录、可读 detector 窗口及续算状态。 |
| `environment/tools/` | 工具合同、分派、取证和线索查询。 |
| `agent/` | 模型接入、预算、记忆、调查循环、轨迹和恢复。 |
| `models/messages.py` | 固定消息、工具合同投影与统一调用对象解析。 |
| `models/templates.py` | 模板编码、历史思考与训练转换、生成结束边界。 |
| `models/qwen.py` | 官方 Qwen 解析器适配及完整调用恢复。 |
| `models/vllm_plugin.py` | 由 vLLM 官方插件入口加载共享解析器。 |
| `models/providers.py` | 供应商请求映射、vLLM 流接收与用量字段。 |
| `models/configuration.py` | 模型思考开关及恢复配置边界。 |
| `baselines/model.py` | 固定 baseline 与作者框架的模型桥接。 |
| `learning/` | 模型轨迹采样、样本筛选、ms-swift 原生训练入口与 rollout/DEC 扩展。 |
| `evaluation/` | 独立标签读取、detector 测试与 Agent 评价。 |
| `utils/` | 配置路径、原子发布、存储、日志和资源统计。 |
| `apt_detection_agent/prompts/` | `system.txt`、`history_compaction.txt`、`alert_review.txt`、`case_disposition.txt` 与 `mini_agent.txt`，分别维护调查、历史压缩、告警复核、案件处置及 mini 筛选提示词。组件开关文本由 history_disabled、history_uncompacted、history_handoff、review_enabled、review_disabled 模板维护，状态协议、窗口续接、候选索引和连通性测试分别使用 state_protocol、window_resume、selection_index 和 check_model_summary 模板。统一通过 models.messages.load_prompt 缓存加载。 |

表内省略了发布目录 `src/`；Python 模块还省略公共前缀 `apt_detection_agent/`。`baseline/` 只保留本地上游参考，正常训练和推理不依赖它；授权与固定来源见 `THIRD_PARTY_NOTICES.md`。

`configs/paths.yaml` 是路径来源；`experiment.yaml` 管种子与窗口；`preprocessing.yaml` 管数据来源；`detectors.yaml` 选方法；`detectors/` 管算法；`execution.yaml` 管数据读取线程和检测器运行资源。`agent.yaml` 管模型无关的调查、统一预算及 API 重试策略；`models.yaml` 管模型接入、分词器和实际容量元数据。学习配置位于 `configs/learning/`，不在文档重复维护数值默认值。

## 脚本

| 脚本 | 执行阶段 |
|---|---|
| `scripts/data_process.sh` | CPU 共享正常窗口和图准备；数据集、实验名必填。 |
| `scripts/run_detectors.sh` | 一个指定方法的特征化、训练和校准；数据集、方法、GPU、实验名必填。 |
| `scripts/eval_det_base.sh` | 指定一个已冻结 detector 的窗口推理和评价；数据集、方法、GPU、实验名必填。 |
| `scripts/run_agent.sh` | 按模型名准备任务、运行与恢复调查。 |
| `scripts/eval_agent.sh` | 读取已保存调查进行评价。 |
| `scripts/train_sft.sh`、`scripts/train_rl.sh` | 独立策略学习阶段。 |

## 实验目录

```text
APTDetectionAgent/outputs/<datasets_name>/
├── <prepare_path>/               共享准备、检测器训练和独立测试
│   ├── artifacts/
│   │   ├── shared/               正常事件、图、统一测试 universe.json 和 index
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

`run_agent.sh` 的 `--datasets_name`、`--prepare_path` 和 `--exp_name` 必填。`prepare_path` 只填写准备目录名，例如 `26112802`；图和 detector 产物从 `outputs/<datasets_name>/26112802/` 读取，不会在 Agent 目录下重新训练。

`deployment.json` 引用 `results/<detector>/config.yaml` 中的冻结推理配置；阈值正文保存在校准产物，装载时读取。配置不复制到 OCR `fit.json`；训练和推理所需的实际资源仍保留。检测器元数据不包含源码审计清单、Git commit、特征 hash 或 SHA 任务编号。

## 决策记录与评价

每个窗口的调查决策和摘要均保存在 `traces/agent/calls/`，公共 system 消息和工具定义按引用存放在 `traces/agent/shared/`。用 `run_agent.sh inspect` 展开输入。每次新调查从 prepare 指定的实际窗口以空记忆开始，默认第 1 窗。轨迹沿用原窗口号，支持复用覆盖所选范围的 detector 缓存。

- `metrics.json` 汇总最终有效告警的节点指标、攻击覆盖与匹配。静态覆盖按提交节点与攻击真值的交集计算。
- `node_comparison.json` 分别给出首次发布和最终有效告警的预测节点及指标。
- `per_attack.json` 给出逐攻击覆盖和两种 TTD。事件时间以首个含合格攻击期证据的告警更新窗末端减攻击起点；调查耗时使用攻击起始窗开放至正确版本实际发布之间的累计调查秒数。
- `window_timings.json` 保存窗口计时与告警版本发布记录。`resources.json` 汇总资源和模型用量，`tool_use.json` 汇总工具使用情况。

SFT/RL 使用同一实验分类：模型检查点在 `artifacts/{sft,rl}/`，配置和结果在 `results/`，窗口任务及 rollout 状态在 `runtime/`，训练恢复由 ms-swift 原生 checkpoint 管理。模型批次状态和候选索引分别在 `runtime/trajectories` 与 `results/trajectories`。

当前文档随 src 发布；外层 `docs/archive/` 保存本地历史设计与实验证据，不参与当前运行，也不上传 GitHub。

四种方法的选模规则和轮次统一在 `results/<method>/fit.json`。不再生成 `model-selection.json`，不搜索 `model_epoch_*`。ORTHRUS 的正常特征目录为 `features/train/` 和 `features/validation/`，文件名为 `win-000001.pt` 等。成功发布会清除任务状态里的旧 `error_type`。

独立测试每次只选择一个方法，`--gpu` 使用原始设备编号。四个 tmux 可以分别选择四种方法，评分位于各自 `predictions/<method>/`，评价及协调进程统计位于各自 `results/<method>/`；不再共同写 `runtime/resources.json`。测试不修改冻结配置、模型、校准或 Agent 推理设备。

学习环境和产物合同见 [SFT/RL](sft-rl.md)：`requirements-learning.txt` 使用独立 Torch/vLLM 环境，`requirements-agent.txt` 维护共用依赖；训练 checkpoint 由 ms-swift 原生管理。

## 统一测试评价总体与系统 baseline（2026-12-07）

`utils/configuration.py::evaluation_universe_path` 从既有输出根和准备目录派生 `artifacts/shared/universe.json`，不新增绝对路径配置。`preprocessing/dataset.py::evaluation_nodes` 复用回放的事件过滤和双端点连接；共享准备阶段持锁并原子发布纯 UUID 数组。已有文件直接复用，`data_process.sh --universe-only` 仅补此产物。独立评价统一通过 `evaluation/labels.py::load_evaluation_universe` 读取，模型工具和训练流程不消费完整测试总体。

`baselines/` 按 ProvSeek、ProvAgent 和 OCR-APT 各自组织方法。训练权重与校准保存在 `outputs/<dataset>/<prepare_path>/artifacts/<baseline>/`，训练记录保存在同根 `results/<baseline>/`；训练入口不提供独立实验目录。调查、预测、轨迹及资源保存在 `outputs/<dataset>/baselines/<exp_name>/`，其下仍按 artifacts/results/predictions/traces/runtime/logs 分类。不再生成 baseline 专属 universe。

`detectors/features/provfusion.py`、`detectors/models/provfusion.py` 及对应配置接入已有特征化、训练、冻结部署和原生推理接口。`scripts/eval_base_llm.sh` 是系统 baseline 唯一脚本入口；模型适配集中复用 `models/`。项目 Agent 的窗口历史、邻居聚合、告警复核及恢复实现保留本目录版本。

## 取证执行模块

registry.py 只注册合同与执行器；interface.py 定义工具类型、分页与 ref 投影；graph.py 执行组合调查并冻结目录；read.py 分派精确引用读取及已存证据检索；detector.py 查询冻结线索。数据库过滤与批量聚合位于 preprocessing/dataset.py。mini 路由在 agent/tool_route.py，上下文分片与 reviewer 材料在 agent/context.py。已删除 tools/reference.py 及正常画像比较、专用参考生成入口。

独立复核与调查处置职责：`apt_detection_agent/agent/review_agent.py` 统一承接告警批量复核与案件处置复核（由 `no_alert_review` 与 `no_disposition_review` 独立控制）；`apt_detection_agent/agent/memory/ledger.py` 保存确定性覆盖与义务状态；`apt_detection_agent/prompts/alert_review.txt` 与 `case_disposition.txt` 维护复核提示词。调用顺序为实际交付记账 → 隔离预演 → 告警复核 → 处置门控/复核 → 普通记忆提交 → 工具执行/窗口推进。
