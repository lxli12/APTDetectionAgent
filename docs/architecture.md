# 项目架构与组件边界

实现核对：2026-10-22。新实验采用 Decision schema 4 与增量事件 schema 3；旧轨迹只读，旧检查点不跨合同恢复。本页说明代码组织，工程测试不代表真实检测效果。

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
| apt_agent/interfaces.py | Agent、Model、Environment、Memory、Retriever、Formatter 的结构接口与 StepResult。 |
| apt_agent/loop.py | Episode 生命周期驱动；不编写工具业务。 |
| apt_agent/agent.py | 单步联合决策、阶段错误边界、事件和检查点提交。 |
| apt_agent/factory.py | 按配置创建模型、环境、Agent 与记忆相关组件。 |
| apt_agent/configuration.py、cli.py | Pydantic 运行配置、多文件合并、最终配置冻结及 Typer 参数入口。 |
| apt_agent/policy.py | API/本地推理、响应解析、模型身份和采样状态。 |
| apt_agent/validation.py、loop_control.py | 动作路由、依据与范围验证、有限次循环。 |
| apt_agent/memory_operations.py | 将五类高层调查操作编译为确定性领域操作。 |
| apt_agent/memory.py、memory_records.py | Memory 事务、不可变观察、版本记录与投影恢复。 |
| apt_agent/triggers.py | 订阅配额、反向索引、期限队列与增量事件匹配。 |
| apt_agent/retrieval.py、scheduling.py | 选择已有材料和可处理案件；不构造供应商消息。 |
| apt_agent/context.py、formatting.py | 证据表示、预算裁剪、Context 身份与模型消息转换。 |
| env/tools.py、tool_executors.py | 工具合同注册、执行器查找、具体查询及证据生成。 |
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
