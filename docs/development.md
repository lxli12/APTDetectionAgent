# 开发与实验流程：配置、日志、产物和恢复

设计更新：2026-11-08。以下说明新版运行合同；工程验证与真实实验结果分别记录。

## 1. 当前公开入口与准备顺序

源代码、输入数据、运行环境和结果分别存放。主 Agent 运行及轨迹导出使用 Typer，prepare/detector/control 等既有入口保留 argparse；`scripts/run_agent.sh` 设置当前源码路径并转发到 `main agent-jobs`，公开实验不依赖私有 tests。

```bash
bash scripts/run_agent.sh --help
bash scripts/run_agent.sh prepare --help
bash scripts/run_agent.sh evaluate --help
bash scripts/run_agent.sh inspect /path/to/run/trace.json --record 142
```

inspect 的 record 为一基数组位置：新版对应 step，旧版对应 event；初始状态条目可能先于决策。读取不生成额外副本。

正式顺序：核对数据快照与 split → 准备/复用冻结 detector 和知识资源 → prepare 保存有效配置与任务身份 → 核验权限和模型配置 → 启动调查 → 独立评价 → 汇总。含占位路径的示例配置不能直接当成已准备实验。

[配置模块](../src/config.py)、[主入口](../src/main.py)、[部署辅助](../ops/autodl/README.md)分别负责配置解析、执行装配和部署，不应在部署脚本复制算法。

## 2. 配置管理与依赖装配

| 配置路径 | 作用 |
|---|---|
| configs/agent.yaml | 默认参数、模型、Context、预算与消融。 |
| configs/detectors/registry.yaml、profiles/ | detector 及数据资源、拟合/校准/评分与模型特征。 |
| configs/knowledge/ | 冻结知识与可观测映射。 |
| configs/learning/ | 教师、筛选、SFT 和 RL。 |
| configs/baselines.yaml | 外部完整 baseline。 |
| configs/paths.example.yaml | 路径示例，非隐式全局配置。 |

当前 `resolve_settings` 优先级：**defaults → 模型 profile → 按顺序的 --set → CLI partition/seed/run_id/data_root/detector 等选择及派生字段**。`config.merge` 对字典递归合并，其他值后者整体覆盖；--set 拒绝未知键。直接 Agent 运行还支持多个 --config 按顺序递归合并，--set 最后覆盖；通过 RuntimeConfig 校验后保存 effective_config.json。

prepare 的 `save_settings` 保存最终 config.yaml，同目录已有不同配置则拒绝覆盖。直接 agent 入口读取已准备配置。Pydantic 已用于 DetectorConfig、ExperimentConfig、EpisodeTask、Budgets；policy/context 仍包含字典和手工校验。

RuntimeConfig 使用 Pydantic 校验运行层，组件参数由其实现验证。get_model/get_environment/get_agent 负责装配并注入依赖；合并沿用 config.merge。配置只保存凭据环境变量名。

## 3. 循环上限与停止语义

| 超参 | 当前默认 | 行为 |
|---|---|---|
| max_consecutive_invalid | 3 | 连续三次拒绝触发局部让出；优先切换可调查案件，无其他案件时推进窗口。成功动作重置纠错计数。 |
| max_consecutive_phase_steps | 3 | 同阶段、案件和可见窗口连续三次成功动作后，由调度器让出当前案件；不再将第四次尝试拒绝并累计到全局终止。 |

成功切换阶段、案件或窗口开始新的阶段连续计数；拒绝不重置阶段计数。计数提供给模型并保存检查点。整体决策/工具预算仍限制阶段来回切换。阶段上限不自动结案或认定良性；没有其他可调查案件时允许调度推进窗口，开放案件与未解决问题保留。调度单独记录 local_recovery/recovery_result，不计为模型决策。

当前模型接口 schema 为 5、内部规范化合同为 4、事件 schema 为 3。恢复要核对真实配置/合同，不把两个版本号混为一谈。周期性强制背景采样已停用，模型可主动选择 read_audit_events。

工具单次 invalid/tool_error、协议停止、预算耗尽和数据流完成分别记录。只有 stream_exhausted、done、正常调查结束且独立评价成功、产物齐全才能报告完整实验完成。退出码 0、benign 结案或零告警都不证明检测正确。

## 4. 产物和提交顺序

```text
episode/
  config.yaml                    # prepare 阶段的实验配置
  effective_config.json          # 直接运行实际合并配置
  events.jsonl                   # 单写者、增量执行事件
  contexts/                      # 实际 ContextPackage/messages
  responses/                     # 模型原始响应和解析提议
  observations/                  # 实际 ToolResult
  records/                       # 工具生产的卡片对象
  state/checkpoint.json          # 最新已提交状态
  interrupted/                   # 恢复时保留的未提交事件尾部
  logs/debug.log                 # 独立调试日志，可轮转
  run.json
  investigation.json
  metrics.json
  trace.json                     # 按需导出，不是运行时重写文件
```

内容对象以 hash 寻址，先原子写对象，再 append 并 fsync 事件，最后原子发布检查点。重复调用保存独立事件，重复正文复用对象。每个 Episode 用独占写锁；不同 Worker 必须使用不同目录。

事件含 rollout_id、attempt_id、sequence_id、span_id、parent_span_id、kind 和 hash 链。决策父事件连接 Context、模型响应、事务、工具与完成记录。完整业务结果不会被节点数量替代。读取时校验引用路径、尺寸和 hash。

## 5. 可读导出、恢复和训练

新运行采用窗口级双提交协议。detector 完成窗口 n 后先保存评分与最小续算状态，再向 Agent 发布；Agent 调查 n 时后台只提前计算 n+1，完成后等待。`detector_workers` 控制同一窗口内四个检测器的并行数量（1 为串行），与提前一窗调度独立。

Agent 仅在当前窗口调查结束、载入下一窗口之前提交 Memory、预算、循环及策略状态和审计水位；初始化也保存可恢复起点。窗口内动作只写审计日志，不生成逐决策检查点。中断后恢复最后完成的 Agent 窗口，重新调查未完成窗口；已完整提交的 detector 结果复用，未提交推理从最近 detector 状态重做。两类提交先写组件并同步，再原子发布清单，不使用后台 readiness 轮询或 pending ticket。

评分按窗口独立存储，查询以 Agent 的可见边界过滤，后台完成位置不扩大可见范围。检查点不复制全部历史评分、原始事件、输入 ID 前缀、消息或冻结权重。ORTHRUS 保留有效邻居及所引用特征；VELOX 不保留原始历史图；OCR/NODLINK 保留必要随机状态，不保留已闭合窗口图。旧检查点仅由归档版本恢复，新协议不迁移旧运行。
```bash
python -m main agent --config prepared/agent.yaml --config override.yaml --output result/run --set context.limits.cards=8
python -m main export-trace result/run
```

导出按决策聚合事件为格式清晰的 trace.json；不改变原轨迹。学习与评价通过统一读取器还原 messages、模型提议和执行结果；SFT 仍须独立质量筛选。

Agent 检查点保存必要环境计数、Memory/Trigger、预算、循环及策略状态和已提交事件水位。恢复时验证静态运行身份与组件完整性，未提交事件尾部归档到 interrupted。查询缓存、临时索引和工作张量恢复时重建。

当前实现的中断恢复是单 Episode 文件协议，不承诺模型供应商请求天然幂等；超时后不能推断服务端没有完成推理。事件流保留完整历史，不用调试日志轮转机制删除研究轨迹。

## 6. 调试日志

工具服务的前台修改请求串行处理；detector 后台独占模型可变状态，前台只读已发布评分。RPC 保留身份、帧完整性、输入参数检查及长调用保活，掉线不自动重试可能已经执行的动作。检测窗口通过配置启用预计算，不再通过实验环境变量开启另一套保存路径。

检查集中在数据入口、LLM 工具参数、模型输出和提交/恢复边界。受控内部流程不重复排序、遍历历史集合或核验静态资源。一次性阶段探针、实验专用恢复入口和抓栈代码不属于正式运行路径。
apt_agent/logging.py 统一配置 named logger。控制台 INFO，文件 DEBUG；动态添加文件 Handler 时按路径去重，结束时关闭。文件使用 QueueHandler/QueueListener 和 RotatingFileHandler；脱敏覆盖凭据字段，业务函数不重复 basicConfig。

每个进程/实验使用独立文件，RL 多 Worker 不共写一个 JSONL。当前没有新增并行 RL 调度算法。共享文件的多进程日志聚合须由明确的协调进程提供，不能将本进程队列当成跨进程锁。

调试日志解释实现故障；调查事件记录研究行为；训练样本是经质量筛选后的派生数据。三者不混用。

## 7. 验证范围

公开 `checks/` 提供不依赖真实数据或模型的合同检查；私有 `tests/` 保留完整集成回归。正式服务器从精确 commit 生成独立只读源码发布目录，排除 checks、tests、development、调试夹具、缓存和运行产物；实际调查不导入这些开发内容。开发测试采用中文注释，合成结果不能充作真实实验结果。预算、工具限额、历史范围、生成参数和阶段目录来自配置，并写入任务/运行身份；固定 15 分钟窗口和单跳关系属于合同语义。

私有正式回归覆盖新版高层操作、事务回滚/幂等、投影重建、工具错误分类、同名调用正文复用、截断恢复、写锁、配置合并、跨窗口、RPC、SFT 读取和独立评价。Trigger 使用合成订阅/事件压力测试确定保守默认配额，真实全流资源增长仍需单独验证。

## 8. Detector、知识和存储复用

四个内部基础 detector 为 Velox、ORTHRUS-ano、OCR-APT detector、NODLINK。模型在 src/detectors/models/，处理在 src/preprocessing，服务加载冻结模型/特征/校准，随可见流实际推理；完整 OCR-APT 系统属于 baseline，不能等同于一个内部 detector。

实现来源以 [detector-source-manifest.json](detector-source-manifest.json) 和 [第三方声明](../THIRD_PARTY_NOTICES.md) 为准。来源 hash 证明资源身份，不证明论文指标复现。正常验证、阈值、数据范围与完整系统差异必须随比较披露。统计参考是辅助正常行为服务；比较特征为 event_count、fanout、rarity、destination_novelty，保留样本量、参考分位点、覆盖和完整性。

ATT&CK 来源与版本以 [attack.yaml](../configs/knowledge/attack.yaml) 为准；[可观测映射](../configs/knowledge/provenance_observable_map.yaml)是项目检索指引。KnowledgeCard 与本案 Evidence 分开，知识索引身份冻结。

```bash
apt-agent knowledge normalize --config configs/knowledge/attack.yaml
apt-agent knowledge index --config configs/knowledge/attack.yaml
apt-agent knowledge verify --config configs/knowledge/attack.yaml
```

数据处理产物位于 data/processed，SFT/RL 数据位于 data/sft、data/rl；detector 结果在 result/detectors，训练结果在 result/learning，完整 baseline 结果在 result/baseline。复用须核对快照、特征/模型配置和 seed 等依赖。模型由所属运行保存，其他运行引用真实路径；只读发布文件可验证后共享，不能原地修改。未测性能记 unavailable，不填写 0。

## 9. 部署、维护与文档验收

部署前核对运行环境、GPU/容器内存/磁盘及数据库。更新源码和安装副本前确认无活跃引用；同协议、同身份才恢复 checkpoint，不改资源 hash 强行续跑。此次 utc_fixed_900_v1 不迁移旧协议检查点或旧权重/阈值，旧运行保留原源码独立读取。Policy/Tool 分身份，GT 仅独立 Evaluator 可读。凭据从环境或受控文件注入。

本地改动验证 → Git 同步 → 无活跃引用时服务器更新 → 核对启动导入路径与安装副本 → 恢复/新建合法任务。实现问题与设计取舍分开处理，按实验授权执行；关机脚本默认检查，仅获授权时 --execute。

阶段验证放 Git 忽略的 tests；公开准备、调查和评价入口不得导入它。文档检查核对相对链接、配置值与实现引用；工程检查不代替实验结论。历史文本保存在忽略的 archive，当前六份文档是维护入口，不再引用归档作为公开运行依赖。

## 10. 基础 Detector 的实现范围

| 方法 | 当前实现要点 |
|---|---|
| Velox | 线性事件编码与边类型预测。 |
| ORTHRUS-ano | 时间邻居采样、图注意力、边类型预测与节点聚合；所选 profile 关闭模型记忆。 |
| OCR-APT detector | 关系度特征、OCRGCN 与冻结中心/半径。 |
| NODLINK | FastText、无向邻居求和编码与 VAE 节点特征重建。 |

NODLINK 文本字段按主体命令、文件路径、网络端点构造，采用 PIDSMaker 的分词/标点处理；正常训练标签去重后拟合 FastText，推理加载冻结资源。目标函数沿所选 PIDSMaker 实现，不混入 Sysdig 的固定位置清洗、IDF 或额外 KL 目标。具体逐文件来源保留在 JSON manifest 与源码声明中。

训练、校准、推理共享 UTC 对齐的 900 秒半开窗口，平台差异由数据适配层处理。Windows DARPA TC 与 OpTC 保留各自事件字段和关系映射，随后输出相同窗口接口；不把 Windows 原始 ETW 文件宣称为已支持的输入。1024 条仅为计算批大小，尾批当窗完成；空窗口不调用非空图模型。配置和 CLI 选择预处理入口，不在每个内部阶段重复检查窗口协议字符串。

2026-11-08 已确认的训练与阈值设计（下列已实现于本地代码，验证边界见文末）：

| Detector | 停止与选模 | 最终阈值 |
|---|---|---|
| VELOX | 固定 epoch，最后一轮 | benign val 最大评分 |
| ORTHRUS-ano | 固定 epoch，最后一轮，不引入完整系统 KMeans | benign val 最大评分 |
| NODLINK | PIDSMaker 图级 MSE；固定 epoch，最低训练损失模型 | benign val Q90，线性插值 |
| OCR-APT | 每类独立网络/中心/半径；逐图前向、累计梯度；benign val TNR 原始早停规则 | 每类 train Q99.9，固定 contamination=0.001 |

OCR 的 TNR 早停保留 patience=5、低 TNR/大幅回落时重置计数和最大 epoch，不恢复一个额外按验证损失选择的模型。每类模型在完整图上前向，只选择该类型节点计算目标。验证不更新中心和半径。测试标签不参与训练、选模及阈值；最终独立评价才读取。

阈值由所属 trainer 计算，preparation 只组织特征、训练、校准及发布，不重新计算或覆盖阈值。训练与运行共用评分函数；OCR 按类型保存阈值，不能压成一个全局阈值。准备产物保留复用所需特征、冻结模型/文本资源、校准和评分以及训练原始记录；删除只承载其他产物 hash 的中转产物，不每轮生成图片。

按实施顺序核查：配置与窗口接口 → preparation 职责和产物 → detector 训练/验证 → 窗口恢复与学习入口 → 终端显示 → 调用链验证。入口数据、LLM 参数及提交完整性保留必要校验，受控内部流程不重复校验配置派生常量。终端显示阶段和训练/评分进度，Agent 仅每窗调查结论及新告警（⚠️ 和模型原文），异常即时显示；逐动作详情写入审计。


### 接口迁移验证

CI 执行 Black 格式检查、Agent/Environment/Learning 及主入口的 Pyflakes 静态检查、编译与 CLI 检查。合同测试继续保存在 Git 忽略的 tests/，仅本地执行，不作为公开 CI 依赖。迁移回归覆盖统一工厂、ModelResponse、首次修订动作与委托恢复、Memory 焦点版本、公开环境关闭接口，以及已有事务和恢复约束。


### 窗口并发、存储与恢复

`execution.detector_prefetch: true`（默认）允许 Agent 调查 n 或回看历史时异步推理 n+1，完成后等待；false 在下一窗口开放时再计算。`execution.detector_workers: 1`（默认）控制同窗四个 detector 的线程数，可配置并行；不允许跨窗口乱序改变检测器状态。

Agent 初始状态及每个已结束窗口各有一次检查点，保存公开环境、Memory、策略/预算状态和事件提交水位。推进动作先提交当前窗口，再开放下一窗口；此时检查点中的 `pending_advance` 表示恢复后先开放下一窗。中断窗口的事件尾部归档，重新调查；成功落盘的检测窗口直接复用，不重新推理。初始检查点已引用 detector 第 1 窗，故第 1 窗中断也无需重算它。

工具私有目录中的 detector 存储按窗口保存评分、输入引用、回放计数及遥测；`latest.json` 最后原子发布完成水位。续算状态只保留最新完整窗口，旧评分保持可查询。ORTHRUS 保存有效邻居槽及它们引用的事件特征、节点缓存；不保存全部原始历史图。VELOX 无完整图历史；OCR-APT/NODLINK 保存必要随机状态与窗口位置。未完成检测窗口从最新完整状态重算。Agent 公开可见时间不随后台计算推进。

每个 detector 存储只有一个写入者。同运行恢复前必须关闭原执行者。显式派生后续任务复制独立存储，允许当前可恢复位置；只保存最新 detector 续算状态不提供任意旧窗口的模型状态回滚。旧历史评分仍能回查。查询不会为历史窗口重新运行或回退 detector。

窗口调查耗时从结果开放后计时，包括 Agent 与提交工作；detector 计算、结果发布等待和端到端墙钟时间分别记录。合成测试不能证明真实数据的吞吐、内存峰值或检测效果。

### 上游对照与本项目取舍

OCR 核心来源为 CoDS-GCS/OCR-APT `d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3`；PIDSMaker OCR 对照版本为 `15e5515c3dbc984d908afe2a00554b50f1d56c1d`。原始 OCR 支持 benign val TNR 早停，不能描述成必须使用攻击标签或只能改为 loss 早停。PIDSMaker OCR 早停阈值来自 train、最终评价阈值来自 val；本项目沿原始 train 阈值，不采用后一覆盖。

NODLINK 内部实现来源为 PIDSMaker `32602734bc9f896be5fc0f03f0a185c967cd6624`，使用邻居聚合、FastText 和重构 MSE，阈值为 benign val Q90。原始 NODLINK Sysdig/ETW 分支的 train Q80/Q90 不移植到这套评分方法。最低训练损失选模是本项目明确策略，不宣称为 PIDSMaker 原样行为。baseline/ 的完整上游系统保持独立。


## 11. 本轮本地实现与检查范围（2026-11-08）

- 配置/窗口：CLI 与配置选择输入和预处理路径；四个内部 detector 使用 UTC 900 秒窗口。源日期仍按公开数据集的本地日历选择，保留 PIDSMaker 日边界筛选；流内空窗口推进可见时间，但不调用非空图模型。Windows TC/OpTC 经现有数据映射进入相同窗口接口，不支持直接读取原始 ETL。
- 准备：训练和阈值属于 trainer；preparation 仅组织依赖、阶段及发布。移除候选阈值覆盖、只存 hash 的中转节点、无用的 core 早停分支和 OCR NeighborLoader 配置项；真实源视图和可复用特征仍保留。
- 恢复：Agent 只提交完整窗口；detector 独立保留完成窗口评分和最新续算状态。恢复初始化不先推理第一个窗口；教师、RL 和正式运行共用 AgentRunner。审阅分支复制到自己的 detector 存储，不能推进来源存储；隔离 RPC 运行仍需独立工具服务目录。
- 终端：准备阶段显示开始/完成/失败，交互终端显示训练和评分进度；非交互日志不刷进度条。Agent 每窗口输出模型摘要，成功告警以 ⚠️ 输出模型告警正文；逐动作记录仅进入审计和 DEBUG 文件，错误显示在终端。
- 检查：覆盖恢复/预计算、历史窗口可见性、可配置 detector 并行、学习分支、RPC、配置入口、原生阈值数值、OCR 类型网络保存重载、NODLINK 文本/模型准备和离线/在线评分一致性，以及独立评价调用。

这些是本地合成数据及调用链验证，不是论文指标复现或真实数据训练结果。服务器未连接；未执行真实全量重新训练、GPU 长时间运行、真实 Windows 数据库导出或 Linux UID 隔离部署。OCR/NODLINK 在示例 registry 中继续保留待资格验证状态，不把合成测试当成真实准入。旧实验与旧权重不跨新协议恢复。

最终本地检查：`PYTHONPATH=src .venv-core/bin/python -m pytest tests checks -q --disable-warnings --maxfail=5`：271 passed（71.02 秒）；含原有依赖警告，未将警告计作失败。另通过修改文件格式检查、编译检查、diff 空白检查、生产代码不导入开发测试的扫描，以及 CLI/跨平台配置装配检查。静态检查中 OCR 上游的两个 TorchScript overload 重定义提示保留，不删除其类型重载。Agent CLI 使用已安装项目依赖的 `.venv-dev` 验证，`.venv-core` 当前未安装 typer。


## 12. 单一当前合同与代码组织（2026-11-08）

当前代码只读写当前合同，不在主仓库识别或转换历史实验格式。删除 schema/format/window 协议版本标识和对应分支；保留后端 kind、业务记录修订号、模型供应商版本及用于确认真实输入/权重的内容身份。模型适配器返回 ModelResponse，公开模型提议只经过一次规范化，执行、学习与评价分别消费明确的公开提议或内部决策，不根据字段猜格式。

导入按标准库、第三方库、项目模块放在文件顶部；只有可选运行依赖及确实存在的循环依赖边界允许延迟加载，重复加载集中到该职责的入口。主流程按初始化、请求与校验、事务执行、记录、窗口提交/恢复、收尾组织；复用稳定步骤，不为每几行代码创建包装。Protocol 应反映真实调用，组件状态变更通过所属组件方法完成。

语言约定：仅 docs 中的设计文档及代码注释允许中文。其余仓库内容统一英文，包括 README、运行时消息、错误、日志、提示词、配置值及测试输入/断言；历史实验原始证据不翻译或改写。

### 本轮全仓核对范围与边界

逐模块盘点覆盖 `src` 的 73 个 Python 文件，并检查 `ops`、`scripts`、`configs`、`prompts`、发布检查及文档引用。`baseline` 中保存的完整上游系统与内部四个 detector 保持独立；历史实验、外部知识原文、上游来源身份不作为格式清理对象改写。

| 调用链 | 当前合同与本轮整理 |
| --- | --- |
| 配置 → 预处理 → 特征 | 配置选择数据路径，UTC 900 秒窗口由实现定义；不再写入或比对窗口协议编号。保留真实分区、可见时间和源数据身份边界。 |
| preparation → trainer → 部署 | adapter 必须提供输入身份方法，不再 `hasattr` 猜能力；删除中转别名和重复的实现文件清单。训练、选模、阈值仍由 detector 自己负责；`kind` 用于实际后端分派。 |
| 模型 → harness → Agent | API/本地模型返回 ModelResponse；模型只提交当前公开提议。harness 解析为内部决策，删除版本分支、补版本字段及旧结构转换。 |
| Memory → 工具 → 窗口提交 | RetrievalResult 明确命名返回字段；记忆事务成为独立业务步骤；环境配置和令牌累计经环境方法进行，本地和 RPC 共用预算语义。分页状态在初始化时建立，不重复探测属性是否存在。 |
| 事件 → 恢复 → 学习 → 评价 | 当前事件和可读导出各有确定结构；SFT 从 decision_start 引用取上下文、从 llm 事件取真实输出，不回退到旧内联结构或执行决策。完整窗口提交、detector 领先一窗和恢复复用保持原设计。 |
| CLI → 可选运行依赖 | 命令分派后才加载对应模块；无 torch 的基础安装可以查看 Agent、detector、control 和轨迹命令帮助。科学计算模块内部的重复导入归并到顶部。 |

保留的函数内导入有明确边界：可选 tensor/模型/分词/语义检索依赖、绘图与进度条装载，以及 `storage/config/graph_data`、环境与工具服务器、评价模块之间的循环依赖。LocalPolicy 在初始化时保存 tensor 后端，reset/snapshot/restore/act 不再各自导入。没有通过模块级捕获 ImportError 或引入全局惰性代理来隐藏依赖问题。

保留的检查针对实际外部输入或持久状态：模型参数、引用是否已可见、查询时间边界、真实文件内容身份、事务/告警修订次序、RPC 身份与错误分类。它们与已删除的固定格式编号检查不同。业务修订次数、优化步数、供应商模型版本、STIX 标准版本仍有实际用途。

语言扫描使用 AST 区分注释/docstring 与运行字符串；`src`、`ops`、`checks`、本地测试未发现中文非注释字符串。配置值、提示词、终端消息和 README 正文使用英文；指向中文设计文档的文件名及外部原始署名保持原文。

### 最终本地验证

本轮最终代码：`PYTHONPATH=src .venv-core/bin/python -m pytest tests checks -q --disable-warnings --tb=line`：**271 passed，75.48 秒**，255 条依赖警告。真实 Unix socket 测试在允许本地 socket 的执行环境运行；包括远程错误分类、断连、状态保存、窗口恢复、预取、训练阈值与学习入口。基础依赖环境独立运行 `checks`：**6 passed**。

发布命令 `main --help`、`main agent --help`、`main detector --help`、`main control --help`、`learning.trajectory_generation.generate --help` 均返回 0。Black 发布范围检查 99 个文件通过；编译、Shell 语法和 `git diff --check` 通过。Pyflakes 仅保留 OCR 原始实现的两个 TorchScript overload 同名定义提示；本轮整理未引入未使用导入或变量。AST 核对 Agent 实际使用的 Memory/Environment 成员均已由 Protocol 声明。

这些结果为本地合成调用链与回归验证，不是重新训练、真实服务器实验或论文检测指标复现。本轮没有连接服务器、部署或启动实验。
