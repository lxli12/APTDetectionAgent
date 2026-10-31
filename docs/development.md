# 开发与实验流程：配置、日志、产物和恢复

核对日期：2026-10-31。以下说明新版运行合同；工程验证与真实实验结果分别记录。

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

事件含 rollout_id、attempt_id、sequence_id、span_id、parent_span_id、kind、schema_version 和 hash 链。决策父事件连接 Context、模型响应、事务、工具与完成记录。完整业务结果不会被节点数量替代。读取时校验引用路径、尺寸和 hash。

## 5. 可读导出、恢复和训练

工具服务默认采用 `incremental_async` 分块异步持久化。只有窗口状态完整落盘后，相关决策才能进入 `state/checkpoint.json` 的已提交前缀；`state/live-progress.json` 不代表持久完成。主运行路径仅支持该格式；旧格式与混合版本实验使用独立归档的原版本读取、恢复，不在新实验中放宽身份校验。

```bash
python -m main agent --config prepared/agent.yaml --config override.yaml --output result/run --set context.limits.cards=8
python -m main export-trace result/run
```

导出按决策聚合事件为格式清晰的 trace.json；不改变原轨迹。学习与评价通过统一读取器还原 messages、模型提议和执行结果；SFT 仍须独立质量筛选。

Checkpoint 保存环境、Memory、Trigger、预算、循环计数、策略状态与事件水位；同时冻结组件配置、能力及源码身份、Formatter 版本。恢复校验已提交前缀，将后续完整/不完整尾部保留到 interrupted 后恢复。旧检查点不跨新合同强制恢复，历史 trace 可只读分析。

当前实现的中断恢复是单 Episode 文件协议，不承诺模型供应商请求天然幂等；超时后不能推断服务端没有完成推理。事件流保留完整历史，不用调试日志轮转机制删除研究轨迹。

## 6. 调试日志

工具服务的环境修改请求由单一执行队列串行处理，检查点就绪查询使用独立的受限连接处理，不等待前台窗口计算。每条连接仍核验对端身份，连接处理数量有界。长调用可协商固定格式的传输保活帧；配置的 RPC timeout 用于判断连接空闲，保活不进入公开观察、预算或调查事件，不代表操作已有进展或已完成。掉线时仍不得重试可能已执行的动作。

Linux 工具服务支持向实际工具进程发送 `SIGUSR1`，将所有 Python 线程栈写入该角色的标准错误日志；信号不终止服务。私有阶段计时分别记录检查点加载、状态还原、回滚捕获、可见性签名及各检测器原生批次阶段，不能只用 PID 或 CPU 占用判断恢复完成。

启用 `APT_DETECTOR_PREFETCH=1` 时，恢复结束即重建预取流水线，包括尚未发起模型调用、先执行本地窗口恢复的路径。只有已经逐块及签名校验的当前窗口票据才能复用；其私有快照用于原前缀回滚，后台推进在完成后才发布新窗口，不能把预取或未落盘状态当作持久完成。

apt_agent/logging.py 统一配置 named logger。控制台 INFO，文件 DEBUG；动态添加文件 Handler 时按路径去重，结束时关闭。文件使用 QueueHandler/QueueListener 和 RotatingFileHandler；脱敏覆盖凭据字段，业务函数不重复 basicConfig。

每个进程/实验使用独立文件，RL 多 Worker 不共写一个 JSONL。当前没有新增并行 RL 调度算法。共享文件的多进程日志聚合须由明确的协调进程提供，不能将本进程队列当成跨进程锁。

调试日志解释实现故障；调查事件记录研究行为；训练样本是经质量筛选后的派生数据。三者不混用。

## 7. 验证范围

公开 `checks/` 提供不依赖真实数据或模型的合同检查；私有 `tests/` 保留完整集成回归。正式服务器从精确 commit 生成独立只读源码发布目录，排除 checks、tests、development、调试夹具、缓存和运行产物；实际调查不导入这些开发内容。开发测试采用中文注释，合成结果不能充作真实实验结果。预算、工具限额、历史范围、生成参数和阶段目录来自配置，并写入任务/运行身份；固定 15 分钟窗口和单跳关系属于合同语义。

私有阶段测试覆盖新版高层操作、事务回滚/幂等、投影重建、工具错误分类、同名调用正文复用、截断恢复、写锁、配置合并、跨窗口、RPC、SFT 读取和独立评价。Trigger 使用合成订阅/事件压力测试确定保守默认配额，真实全流资源增长仍需单独验证。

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

部署前核对运行环境、GPU/容器内存/磁盘及数据库。更新源码和安装副本前确认无活跃引用；兼容才恢复旧 checkpoint，不改资源 hash 强行续跑。Policy/Tool 分身份，GT 仅独立 Evaluator 可读。凭据从环境或受控文件注入。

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

正常验证协议保留配置的最大 epoch、patience 5 和最佳 checkpoint 恢复；达到 epoch 上限不等于证明收敛。NODLINK 的正常验证分位阈值是需披露的协议选择。原生图批处理保留未完成批次与随机状态；相同时间边界的有限重叠须验证事件 ID 不重复，并遵守数据释放边界。


### 接口迁移验证

CI 执行 Black 格式检查、Agent/Environment/Learning 及主入口的 Pyflakes 静态检查、编译与 CLI 检查。合同测试继续保存在 Git 忽略的 tests/，仅本地执行，不作为公开 CI 依赖。迁移回归覆盖统一工厂、ModelResponse、首次修订动作与委托恢复、Memory 焦点版本、公开环境关闭接口，以及已有事务和恢复约束。
