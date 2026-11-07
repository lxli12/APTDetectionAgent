# 流式 APT Detection Agent：核心实现方案


2026-10-31 接口修订：模型使用当前公开合同、9 个合并入口；operation 替代 op，引用放入 arguments，harness 自动补确定性字段，并按当前阶段暴露工具。完整格式、重叠与反馈见 tools.md；旧实验仅使用归档源码读取，新实验不跨合同续跑。

本文保留任务、总体边界与实施主线。详细合同集中在五份主题文档，避免多处复制参数和接口。核对日期：2026-10-22；实现依据为本地 `4ec6b7d` 基线及工作区已有修改。本轮只改文档。

| 主题 | 内容 |
|---|---|
| [项目架构](architecture.md) | 当前代码逐项核对、组件接口、依赖注入、模型与环境边界、消融。 |
| [Memory](memory.md) | 权威记录、案件/假设/Gap、三类 Trigger、Retriever、Context、事务与实现差距。 |
| [Tools](tools.md) | 17 项现有工具、输入与结果、分页、验证、错误和执行器拆分。 |
| [SFT/RL](sft-rl.md) | 教师轨迹、质量筛选、SFT、DEC-GRPO、配置及隔离。 |
| [开发实验流程](development.md) | 公开入口、配置合并、日志/轨迹、原始结果、Checkpoint、部署与复现。 |

docs 顶层保留本核心方案、五份主题文档和 archive 历史目录；detector-source-manifest.json 按用户确认作为运行/打包依赖的唯一 JSON 例外保留原路径。

历史完整方案和专项文档集中保留在本地 archive，Git 忽略；其历史参数和接口不作为当前合同。新版主系统的实现边界与验证范围以五份主题文档为准。

## 1. 任务与数据边界

Agent 面向单主机、单 partition 的流式溯源图。在有限查询与 token 预算下发现候选线索，建立竞争假设、调查局部证据、检查正常解释，跨窗口恢复案件并输出、更新或撤回 IncidentAlert。早期弱线索和后续证据可能间隔多个窗口，长期案件状态是核心研究对象。

数据底座采用固定版本 PIDSMaker 的规范化 PostgreSQL 图与划分。保持上游 UUID、事件关系、日期和 GT 口径；不重写原始日志解析或补造标签。仅查询 `event_time < visible_until_exclusive`，按 15 分钟窗口推进。Agent 不知道测试期攻击总数。

新回放从任务所选源日期内首条实际可回放事件所在的 UTC 对齐 15 分钟窗口开始，不生成此前的无记录窗口，也不向 Agent 提前公开首事件内容。流开始后的空窗口继续保留；它只表示源数据中没有可回放记录，不证明主机无活动。整个任务没有可回放事件时初始化失败。窗口序号从实际首窗重新计数，旧窗口序号检查点不得与新运行混用。

固定 Agent-Train partition：CADETS_E3、THEIA_E3、CLEARSCOPE_E3、FIVEDIRECTIONS_E3、TRACE_E3、FIVEDIRECTIONS_E5、optc_h201、optc_h501。Agent-Test：CADETS_E5、THEIA_E5、CLEARSCOPE_E5、optc_h051。实际数据可用性、campaign 和标签文件身份由准备阶段 manifest 验证；本页不把协议名单当作已完成数据核验。

Agent 层不设独立 validation 集；基础 detector 的正常训练/验证另按冻结协议执行。四个测试环境各自从空调查 Memory 开始，不跨主机拼流或共享 Case/Alert/Trigger。GT 仅独立训练奖励/评价路径读取，不进入模型、工具观察、Memory 或提示。

## 2. 总体职责

```text
Runner：准备与运行生命周期
  → Agent：一次调查决策与连续执行
      → Retriever / ContextBuilder / Model Formatter：选择并呈现已观察材料
      → Model Adapter / Parser：模型调用与动作提议
      → Memory：合法语义事务、持久记录与索引
      → Environment：可见性、预算、工具执行及观察
          → ToolRegistry / Tools → 图数据、冻结 Detector、知识服务
  → Evaluator：使用独立 GT 评价提交结果
```

这是目标职责图。当前 AgentRunner 已有 run 和私有 _step，但 Memory 在其内部创建；检索/消息组装尚未拆开，Registry 尚未分派独立执行器。不能仅通过增加空抽象类宣称完成模块化。

模型选择工具和解释证据；程序负责确定性身份、存储、索引、可见性、事务与恢复。异常分数是线索，图事件是观察，知识是解释参考，Hypothesis/Assessment 是模型判断，四者保持不同身份。

## 3. 决策与 Memory 主线

每次响应包含零个或少量合法 memory_ops 和一项 next_action。先联合校验，再提交合法 Memory 事务，之后执行工具、收录观察并保存状态。新工具结果下一轮才参与模型判断；拒绝不留下部分语义变更。

Memory 目标以 Case—Evidence—CausalGap—WakeTrigger 为核心，五类高层操作管理案件语义；Alert 保持显式输出。程序维护不可变观察、版本事件和可重建投影。Retriever 决定取哪些记录，ContextBuilder 决定呈现方式，Formatter 适配模型消息。

跨窗口 Trigger 只处理已释放新增活动：entity_activity（可含关系过滤）、受限 attribute_match、事件时间 deadline。命中使案件待复查，不自动判恶意。首版不依赖自由摘要、语义向量记忆或复杂跨案关联。

循环的两项独立上限当前默认均为 3：连续拒绝、同阶段/焦点/可见前缀的连续成功动作。它们不是案件总步数；计数及总预算共同约束循环，具体拒绝与终止行为见开发流程。周期性强制背景采样策略已停用。

## 4. 输出、结束与正确性

可评分输出为 IncidentAlert 及其版本历史，内部 Case/Hypothesis 不是正式告警。benign 与 inconclusive 结案语义分开；defer 保留未来复查条件。模型结案仅表示调查处置，不证明正确。

工具失败、任务协议停止、预算停止、数据流耗尽分别记录。完整完成要求 stream_exhausted、done、Agent 正常结束和独立评价成功。节点/攻击效果、告警图、延迟与成本依据独立评价报告，训练奖励和 API 成功次数不能代替这些指标。

当前每 Episode 保存 events.jsonl、独立原始响应/工具结果/上下文、run.json、investigation.json、metrics.json 和独立 Checkpoint；直接入口另保存 effective_config.json。trace.json 是按需导出的单文件可读视图。

## 5. 训练与公平比较

使用同一环境和合同生成教师轨迹，筛选后构造真实 messages/assistant 决策样本；Qwen3-8B 为当前 SFT 配置基础模型，DEC-GRPO 在独立评价下分配训练信用。默认超参以现有 YAML 为准，详见训练文档，不在本页重复。

Agent Tool Selection、Memory 和基础 Detector 分别消融；保持相同 Environment、Evaluator、数据、预算和版本协议。内部基础 detector 与完整外部 PIDS baseline 分开报告。工程验证、语料计划和正式实验结果分别记录。

## 6. 实现顺序与验收

| 阶段 | 主要内容 | 验收依据 |
|---|---|---|
| 合同与组件边界 | Agent/Memory/Model/Environment 接口及工厂，统一配置 | 不改循环替换组件；既有行为保持可验证。 |
| 工具与观察 | Registry 分派、具体执行器、明确失败类别、原始结果存储 | 每个声明字段被使用；反馈可纠正且事实可定位。 |
| Memory | 高层操作、独立 Retriever、增量 Trigger、版本投影 | 跨窗恢复、引用完整、触发增量匹配与事务一致。 |
| 轨迹与运行设施 | JSONL、单文件导出、独立调试日志、恢复与并行隔离 | 中断恢复、重复事件处理、单写者及上下文重建。 |
| 学习与实验 | 适配新合同、筛选、训练与固定测试 | 真实样本可追溯、GT 隔离、配置冻结、独立评价。 |

五份主题文档说明当前实现与保留边界。工程验证不代表真实 CADETS 全流效果，旧检查点不跨新版合同恢复。

## 窗口执行与恢复合同（2026-11-07）

固定 UTC 15 分钟事件时间窗口，边界为左闭右开；北京时间整刻钟对应同一事件集合。输入范围沿数据集源日期选择，不改变既有划分。四个内部检测器使用 src 实现，baseline 完整系统不参与此次改造。

检测完成与调查完成分别提交。detector 完成 n 并持久化后，Agent 调查 n，同时 detector 可提前计算 n+1；最多提前一窗。内部检测并发沿用 detector_workers 配置。Agent 回看历史不回退 detector，也不能看到提前窗口。窗口内中断丢弃未提交的 Agent 状态，复用完整检测结果，从未完成窗口重新调查。

检查点只保存续算/续查所需状态；评分、证据、原始响应独立保存。取消逐决策快照、累计历史输入集合和 readiness 轮询；保留入口、可见性、模型输出及提交完整性检查。训练、校准与推理共用窗口构建，受影响模型重新准备与校准，新旧运行独立。
