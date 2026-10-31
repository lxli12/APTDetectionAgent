# 项目架构与组件边界

实现核对：2026-10-31。新实验采用 Decision schema 5 与增量事件 schema 3；旧轨迹只读，旧检查点不跨合同恢复。本页说明代码组织，工程测试不代表真实检测效果。

## 模型接口与确定性 harness

模型提出调查目的、实体、证据引用和判断；harness 负责新记录 ID、唯一案件归属、路由、已选择窗口的边界及配置中的默认查询限额。存在歧义时拒绝并说明缺失信息，不替模型选择证据、修改明确给出的时间范围或作恶意判断。

公开记忆操作采用 `{operation, arguments}`，所有引用都在 arguments 内；工具同样采用 `{tool_name, arguments}`。编译层将模型接口转换为内部领域事务，原始提议、解析动作和真实结果分别留存。新建案件 ID 可以省略，harness 生成后可供本轮唯一案件操作引用；多案件更新必须明确目标。

上下文只暴露当前服务可用且满足阶段前置条件的工具，同时保留取证、查阅案件和推进时间的合法出口。模型消息、响应 Schema 与调用校验使用同一份筛选结果。检测器能力随系统目录提供，不要求模型先调用说明工具。

拒绝反馈保留稳定错误码、字段、实际请求与执行状态。拒绝的原请求必须进入查询历史，不能因校验尚未返回而变成空参数。格式示例与合同一起维护；测试或调试用代码仅位于独立开发目录，采用中文说明，不在正式实验中加载。

## 1. 执行链

```text
CLI → RuntimeConfig → factories → AgentRunner
                                   ↓ reset / step / finish / close
                            APTDetectionAgent
                                   ↓
观察 → Retriever → ContextBuilder → Model Formatter → Model Adapter
                                   ↓                    ↓
                             Observation Message   LLM Response
                                                        ↓
                                Parser → 高层联合提议 → Validator
                                                        ↓
                             Memory 事务 → Environment → ToolRegistry → 执行器
                                                        ↓
                                   Raw Observation → 事件存储 → Checkpoint
```

Runner 只驱动 Agent 生命周期；`APTDetectionAgent.step()` 执行一次模型决策及相应更新。模型、环境、Memory、Retriever、Scheduler、Formatter 在工厂或构造函数注入。默认组件在 `apt_agent/factory.py` 注册；扩展实现可通过独立 ComponentRegistry 注册，不修改循环。

## 2. 文件与职责

| 模块 | 实际职责 |
|---|---|
| apt_agent/interfaces.py | Agent、Model、Environment、Memory、Retriever、Formatter 的结构接口与 StepResult、ModelResponse、RetrievalResult。 |
| apt_agent/loop.py | AgentRunner 驱动生命周期；LoopControl 管理连续阶段计数。 |
| apt_agent/agent.py | 单步联合决策、阶段错误边界、事件和检查点提交。 |
| apt_agent/factory.py | 按配置创建模型、环境、Agent 与记忆相关组件。 |
| apt_agent/configuration.py、cli.py | Pydantic 运行配置、多文件合并、最终配置冻结及 Typer 参数入口。 |
| apt_agent/policy.py | API/本地推理、响应解析、模型身份和采样状态。 |
| apt_agent/validation.py、loop.py | 动作路由、依据与范围验证、有限次循环。 |
| apt_agent/memory/operations.py | 将五类高层调查操作编译为确定性领域操作。 |
| apt_agent/memory/controller.py、records.py | Memory 事务、不可变观察、版本记录与投影恢复。 |
| apt_agent/memory/triggers.py | 订阅配额、反向索引、期限队列与增量事件匹配。 |
| apt_agent/memory/retrieval.py | 选择已有材料和可处理案件；不构造供应商消息。 |
| apt_agent/context.py | 证据表示、预算裁剪、Context 身份与模型消息转换。 |
| env/tools/registry.py、executors.py | 工具合同注册、执行器查找、具体查询及证据生成。 |
| env/environment.py、tool_server.py | Episode 时间/预算/状态；本地和隔离 RPC 执行。 |
| env/event_store.py、trace.py | 增量写入、原始对象存储、只读历史适配、可读导出和验证。 |
| apt_agent/logging.py | 独立调试日志、脱敏、文件队列、轮转与 Handler 生命周期。 |
| preprocessing/、detectors/、evaluation/ | 数据库读取；基础 detector；独立 GT 评价。 |
| learning/ | 教师生成、质量筛选、SFT 和 RL；读取相同事件合同。 |

## 3. 四种数据

| 数据 | 产生位置 | 保存及用途 |
|---|---|---|
| LLM Response | 模型 API/本地生成器 | responses 中保留原始响应、解析提议和供应商元数据；响应解析失败时也保留已收到的正文。 |
| Agent Action | Parser、Validator | 高层提议编译和补齐后的可执行联合动作；与模型原提议分开记录。 |
| Raw Observation | Environment/Tool | observations 中保存完整实际 ToolResult；包括业务正文、分页、状态与可见边界。 |
| Observation Message | Formatter | contexts 中保存实际 messages 和 ContextPackage；可与原始观察逐项核对。 |

原始查询结果中的“完整”指该调用实际返回的页面，不代表全库结果。Knowledge 是解释材料，Anomaly 是调查线索，Evidence 是已观察事实，Assessment 是模型解释。

## 4. 替换与接口约束

- 不改 AgentRunner 可替换整个 Agent；只需实现 reset/step/finish/close。
- 不改 APTDetectionAgent 的循环可注入不同 Model、Environment、Memory 和上下文组件。
- Memory 接口包含案件/证据等调查读视图，以及 ingest、preview、transaction、snapshot/restore、wake、查询摘要和能力说明。替换存储可自己实现事务预览，不要求复制数据库连接。
- 默认 Memory 是案件式实现。这里不实现内部 M0–M4 变体；其他 Memory 机制通过同一读视图适配器接入，保持 Environment/Evaluator 固定。
- ToolRegistry 持有合同与执行器；同类查询共用分页/证据帮助函数。数据库替换仍须保持 Dataset Adapter 的 UUID、时间门控和来源语义。

结构接口不意味着任意对象可无适配替换：替代组件必须满足合同和隔离条件。新组件及其参数要单独冻结实验身份。

## 5. 配置和异常

运行根配置使用 Pydantic；组件私有参数继续由所属实现验证。直接运行入口支持依次传入多个 `--config`，递归覆盖后应用 `--set`，保存 effective_config.json。工厂负责初始化，Runner 负责执行。

Environment 统一返回 ToolResult。已声明请求错误返回具体纠正提示；未声明的内部 ValueError/KeyError 归为工具执行失败。单次工具状态与 Episode 终态分开。当前不可恢复 tool_error 停止运行，不进行隐式重试；请求纠正和连续阶段循环各有独立默认上限 3。

结构化终态使用 done/reason。stream_exhausted 是数据流结束；预算、协议及执行失败均单独记录。模型提交结论只表示调查处置，检测正确性由独立 Evaluator 判断。

## 6. 当前边界

主 Agent 运行与导出入口已使用 Typer；detector/control/prepare 等既有入口仍使用 argparse。统一接口已具备，但本轮没有实现新的数据库后端、第三方 Memory 或多 Worker RL 算法。调试文件采用进程内队列；跨进程通过独立 Episode 文件隔离，禁止多个 Worker 共写同一事件流。完整 CLI 全量迁移、多供应商原生 function calling 不是本轮新加的行为。


## 6. 接口迁移后的调用约定

主运行、教师生成与 RL 在线采样均使用 `get_model / get_environment / get_agent`，最后交给 `AgentRunner(agent=agent)`。Runner 只持有 Agent，不创建默认实现、不转导出 Validator。RL 将已经加载的训练模型与分词器显式交给模型工厂，避免重新加载或覆盖已构造策略的属性。上下文组件在构造时注入。

模型的 `act(context)` 直接使用已组装的 messages（包含唯一工具合同），返回 `ModelResponse(decision, raw_response, usage, provider_metadata, token_trace)`；JSON 解析和缺省 schema 版本由适配器处理，动作合法性仍由 Validator 判断。所有策略具有 reset/snapshot/restore/close：无状态策略的 snapshot 返回 None，并拒绝恢复非空状态；本地策略保存、恢复采样状态。Agent 不猜测这些能力。教师首次动作替换由 FirstDecisionPolicy 包装器处理，消费标记随检查点保存，其余调用委托原策略。

Environment 明确暴露可见时间、计数、公开结果和资源关闭方法。Agent 与 Memory 通过 node/edge/match_triggers 访问当前允许读取的数据，不接触 adapter/replay。Agent 在退出时调用 env.close；本地环境释放连接，远程环境的单次 RPC 连接自行关闭，worker 生命周期仍归启动器。

Memory 的 set_focus 校验引用，仅在焦点改变时增加版本并维护投影；窗口内视图由 context_view 生成。执行顺序仍为 Memory 事务提交、工具执行、焦点更新；工具失败不撤销已提交 Memory。

SFT 与 RL 平行依赖 learning/training_state.py 管理输入身份、输出绑定、训练代际检查、原子检查点发布、未完成组归档和最终权重路径验证。各自数据处理、目标函数与训练循环保留原模块。


## 7. 数据与检测器边界

- `storage.py` 提供 JSON、身份、原子写入、资源清单与历史 Tensor 类路径读取；`artifacts.py` 管理两种已有产物布局的校验、索引和发布。两种布局均保留既有读写合同。
- `detectors/artifacts.py` 管理评分分片、可见时间、部署加载和检测器结果路径。训练目录整理由 `detectors/training.py` 的 builder 在发布前执行；存储层只发布已构建目录。
- `detectors/models/temporal.py` 保留 Velox 与 ORTHRUS 的共享时序实现；`ocr_apt.py` 与 `nodlink.py` 分别保存对应模型族。上游数学实现的路径及符号由来源 manifest 逐项记录。
- `detectors/preparation.py` 编排任务、依赖身份和缓存阶段；`training.py` 管理训练、验证、早停与校准。
- `preprocessing/graphs.py` 构图，`graph_data.py` 处理运行时图容器、批次与邻居；`features/views.py` 管理公开视图，`features/ocr_apt.py` 管理 OCR 特征，`features/text.py` 管理文本嵌入，`features/pipeline.py` 编排特征流程。节点属性与划分读取位于 `datasets.py`；`runtime.py` 只管理设备和随机状态。
- `evaluation/detection_metrics.py` 管理节点检测与评分排序，`investigation_metrics.py` 管理告警匹配和 TTD，`system_metrics.py` 管理资源与实时性，`reward.py` 管理训练信号与独立奖励服务，`report.py` 管理汇总与评价编排。`python -m evaluation` 分派这些评价命令；GT 读取仍在独立评价进程内。
- `config.py` 保留 detector 配置和上游 Config 转换；`experiments.py` 管理实验组合与策略绑定并保存最终配置。`main.py` 仅分派命令，处理函数位于所属子系统的 `commands.py`。

源码拆分会改变实现身份。身份计算覆盖新包中的源码；历史产物保持原身份，不修改历史清单来冒充可恢复的新任务。


## 8. 公共流程收拢

- `memory/retrieval.py` 保留独立的 Scheduler 和 CaseRetriever，分别选择案件和材料；事务、操作编译、版本记录及触发索引各自独立。
- SFT、RL 在完成各自输入身份构造后调用 `training_state.prepare_training`，返回具名的输出目录、恢复路径及恢复清单；训练和优化循环仍归各自模块。
- 多数据集节点读取共用配置与偏移生成器。仅偏移内部数值索引，不改原始 UUID；当前跨分区特征拟合禁令保持不变。
- RemoteEnvironment 直接 RPC 查询 node/edge，visible_until 与 production_data 来自同步后的公开状态；不再构造远程 adapter 或 replay 仿制对象。
- `env/tools/server.py` 中的共享传输函数处理对端 UID 读取、有界 JSON 行读取和 JSON 行写入。各服务继续管理平台条件、UID 白名单、请求字段、脱敏和长度限额。
- `detectors.models` 公开四个模型类，按需解析历史类路径和 cross_entropy 回调。新代码从模型子模块导入，包入口不再转导出内部工厂或指标函数。
- 图目录复制由准备流程直接执行；缺失源目录或复制失败会抛出异常，阻止继续使用不完整图数据。

### 训练参数与传输边界

SFT/RL 的 `max_grad_norm` 控制实际梯度裁剪；`optimizer` 配置 AdamW 的 `weight_decay`、`betas`、`eps`，学习率仍由 `learning_rate` 控制。默认数值保持原行为，实际优化器参数和裁剪值写入训练运行记录，配置参与恢复身份校验。

RL 的 Token 配额统一使用 `context.max_input_tokens/max_output_tokens`，由模型工厂解析容量并传给 ContextBuilder 与 LocalPolicy；旧顶层 `context_tokens/max_new_tokens` 明确拒绝，避免静默覆盖。各 rollout 保留解析后的模型上下文参数。RL 初始 Torch 随机状态采用训练 seed，恢复时加载已保存的随机状态。

Unix RPC 的请求大小上限属于传输隔离边界，独立于模型上下文及工具输出预算；工具服务和奖励服务分别维护各自的限额与 UID 授权。共享 JSON 传输函数位于 `env/tools/server.py`，奖励服务复用该函数，工具侧不导入奖励或 Ground Truth 模块。

工具相关实现集中在 `src/env/tools/`：`registry.py` 管理合同和分派，`executors.py` 实现具体工具，`feedback.py` 提供公开错误反馈，`server.py` 管理隔离服务和远程代理。工具进程入口为 `python -I -m env.tools.server`；环境与知识源码身份递归覆盖该子包。
