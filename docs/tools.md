# Tool：能力合同、执行职责与环境反馈

核对日期：2026-10-29。查询工具目录以 `default_registry()` 为准；模型工具空间还包含由同一领域合同生成的8项案件/告警工具。

## 1. 当前调用链

```text
LLM 返回 {decision_summary, tool_calls: [{name, arguments, basis_refs?}]}
→ tool_protocol：统一查询/记忆调用，转换为后端领域事务
→ ActionValidator：联合校验记忆、引用、阶段和范围
→ ToolRegistry.validate：工具名及参数 JSON Schema
→ APTStreamEnv.step：预算、可见性、状态与执行管理
→ ToolRegistry.execute：直接分派到对应查询实现
→ ToolResult：状态、业务正文、卡片 ID、分页、用量和错误
→ Memory 收录 → ContextBuilder 选择并提供下一轮消息
```

Registry 持有 ToolSpec 与执行器映射，execute 按工具名调用执行器。tool_executors.py 实现查询与证据生成，同类查询共用分页函数；Environment 管理 Episode、时间和预算。

APIClient 当前接收 ContextBuilder 生成的 messages，通过 JSON 决策封装选择工具；没有发送原生 API `tools` 字段。工具输入 schema 当前由 `env/tools/registry.py` 构造，ToolSpec 自身使用 Pydantic，不能写成“每个工具参数已经由 Pydantic 参数模型统一生成”。

模型不再生成独立的 `memory_ops` 与 `next_action`。例如 `open_case` 和 `fetch_evidence` 都使用 `name`、`arguments`；记忆工具的证据引用放在 arguments 内，update_case 的引用仍分别放在 changes 项内。允许只提交记忆调用，也允许先提交记忆调用再执行一个查询；查询必须最后执行，新证据只能用于下一次提议。原子校验、记忆先提交及后续查询失败不撤销记忆的语义不变。纯记忆提交由协调器产生 `memory_commit` 回执，计入调用预算但不推进数据时间，也不计为证据查询。

模型只接收名称、说明和输入参数；完整返回Schema、路由枚举保留在后端。阶段、目标和时间范围由运行时依据调用推导；知识查询的解释层级仍是模型选择，放在 arguments.knowledge_level。工具名称、枚举和记录ID由已有空间约束，引用是否实际呈现、时间是否可见以及领域状态转换仍在执行前验证。默认格式是跨模型JSON；解析器也接受Qwen/Hermes的tool_call标签和供应商返回的function调用，不代表已经对所有供应商原生工具API完成验证。

## 2. 已实现的 17 项工具

时间参数均为整数纳秒，区间采用 `[start, end)`。下表只列必填参数；实际可选参数、限额由注册合同验证。

| 工具 | 必填参数 | 实际返回与用途 |
|---|---|---|
| describe_detector | template_id | 冻结 detector 能力描述，位于 payload.capability。 |
| query_detector | detector_id, target_scope, time_range, top_k | 已释放评分对应的 AnomalyCard 和处理信息；支持实体类型、目标和游标过滤。模型推理由窗口处理路径推进。 |
| scan_statistical_anomalies | profile_id, time_range, top_k | profile_id 取 statistical_profile；经检测查询路径返回异常线索与处理信息。 |
| sample_background | time_range, sample_size | 当前已释放事件的有界页面，形成 EvidenceCard，可按端点类型过滤。用于观察背景活动，结果质量由覆盖范围决定。 |
| inspect_entity | node_uuid, time_range | 已观察节点的属性与相邻事件 EvidenceCard；可用 limit/cursor 分页。 |
| get_entity_timeline | node_uuid, time_range, limit | 按事件时间升序的节点事件，可按关系过滤并分页。order 当前仅支持 asc。 |
| trace_provenance | seed_uuid, direction, time_range, max_depth, node_limit, edge_limit | forward/backward/both 方向的一跳邻接节点和事件；max_depth 当前为 1。 |
| compare_baseline | node_uuid, feature_set, reference_scope | 当前出向活动与冻结正常参考的逐特征比较，包括样本量、完整性、覆盖和原始事件。 |
| search_observed_entities | attribute_name, attribute_value, time_range, limit | 在本 Episode 已观察实体中按属性字符串匹配，返回有可见活动的节点。 |
| search_attack_knowledge | query, top_k | 冻结 ATT&CK KnowledgeCard、关系及覆盖信息；可按平台、可观测类型、战术和对象层级筛选。 |
| get_attack_object | attack_id | 读取指定 ATT&CK 对象，返回 KnowledgeCard 与相关元数据。 |
| expand_attack_relations | attack_id, relation_types, depth, limit | 冻结知识图的一跳关系展开；depth 当前为 1，支持游标。 |
| fetch_knowledge | knowledge_ids | 重新读取已记录知识卡。 |
| fetch_anomalies | anomaly_ids | 重新读取异常卡及其节点、边引用。 |
| fetch_evidence | evidence_ids | 读取已保存证据卡；offset/limit 对卡内事件分页，默认事件页大小为 20。 |
| fetch_case_digest | case_id | 经 memory_reader 返回当前案件记录，位于 payload.case。 |
| advance_time | 无 | 推进下一个完整 15 分钟窗口并返回 detector_processing；流耗尽时 window 为 null。 |

对应实现：[工具合同和执行](../src/env/tools/registry.py)、[数据类型和默认限额](../src/env/schemas.py)、[环境门控](../src/env/environment.py)。

### 2.1 需要纠正的旧文档细节

- 当前名称为 `compare_baseline`，不是 `compare_normal_profile`。
- `inspect_entity` 已移除未使用的 facets 参数。
- `basis_refs` 统一放在 `next_action`，不再在 arguments 内重复声明。
- `query_detector` 和 `compare_baseline` 的数据与正常基线由环境固定绑定；模型不传 `target_scope` 或 `reference_scope`。跨分区隔离由环境初始化、资源校验及查询适配器保证。
- 原始事件字段是 src_uuid、dst_uuid、relation、event_ns、edge_id、source_row_key。证据说明应精炼描述记录了什么。
- `sample_background` 是可选查询；按决策次数强制执行的周期采样规则已停用。
- 基础比较特征为 event_count、fanout、rarity、destination_novelty；路径/命令是实体属性。
- `comparison_complete` 表示比较材料的可用性；通过该检查不证明模型解释正确。

### 2.2 限额与分页

多数调查/异常工具默认返回上限为 100；trace_provenance 默认 node_limit=200、edge_limit=100，深度 1；知识搜索 top_k 默认上限 10，关系展开 limit 默认上限 20。实际配置以 EpisodeTask.tool_limits 为准。

| 要继续读取的内容 | 使用字段 | 约束 |
|---|---|---|
| 同一个源查询的下一页 | ToolResult.page.cursor → arguments.cursor | 游标绑定原查询、运行和可见前缀，不能移作另一查询。 |
| 已保存 EvidenceCard 的下一批事件 | card.page.next_offset → fetch_evidence.arguments.offset | 对保存的卡片分页；重复取回保持原始生产者身份。 |
| 正常参考比较 | compare_baseline 的时间范围和 limit | 当前分支没有源查询 cursor；不能承诺所有截断结果都能用同一种游标补全。 |

空页面要结合 truncated/cursor 判断。截断、空结果、参考不足和执行错误具有不同含义，不能统一解释为“正常”。

## 3. 原始结果、解释与模型消息

ToolResult 是模型无关的环境结果，含 call_id、tool_name/version、status、visible_until_exclusive、state_version_before/after、payload、三类卡片 ID、page、usage、artifact_refs 和 error。

- AnomalyCard：异常线索与来源。
- EvidenceCard：实际观察、原始 UUID/edge lineage、查询范围和覆盖状态。
- KnowledgeCard：冻结知识及出处。
- Assessment / Hypothesis：Agent 对已有材料的解释，走 Memory 事务。

实际 ToolResult 保存在 observations 的内容寻址 JSON 对象中，events.jsonl 保存 path/hash/bytes/schema 引用。相同内容复用对象，每次调用仍有独立事件身份。contexts 保留模型实际看到的消息，read_trace_document 验证并还原原始结果。

当前先持久化本次工具**实际返回的完整结果**，再生成模型视图。大型结果可保存在独立文件或表，轨迹记录 URI、hash、字节数、schema 版本、调用和可见性身份。这里的完整是该查询实际返回页面的完整正文，不代表突破查询限额导出整个数据库。原始结果与模型看到的裁剪视图都必须能定位。

## 4. 校验与错误边界

| 层 | 负责检查 |
|---|---|
| Parser / 决策 schema | 响应可解析，memory_ops 与 next_action 类型正确。 |
| ActionValidator | focus、当前引用、Memory 操作前置条件、阶段/范围/知识语义。 |
| ToolRegistry | 名称、参数类型、必填字段、范围约束。 |
| Environment | Episode 可见性、预算、执行与状态发布。 |
| 具体 Tool | 业务查询条件及查询结果的完整性。 |
| 反馈模块 | 将已知合同失败转为安全、具体的纠正说明；保留经 RPC 传回的已净化提示。 |

当前反馈实现见 [feedback.py](../src/env/tools/feedback.py)。例如缺少 template_id 会指出缺失字段；arguments.basis_refs 会指出正确位置。未知底层异常仍存在通用兜底，不能宣称所有失败都已获得完整定位。

Environment 捕获异常后构造统一 ToolResult。声明的合同错误归为 invalid；资源缺失归为 not_ready；预算耗尽归为 budget_exceeded；未声明的内部 ValueError/KeyError 等归为 tool_error。公开反馈描述请求能如何修正；内部堆栈进入脱敏调试日志，不向模型暴露 SQL、凭据或 GT。

**工具失败不是检测结论，也不天然等于整个任务失败。** 当前 Runner 对 tool_error 采取停止策略；未来恢复策略必须配置化、有限次、保留每次尝试，不把失败伪装成空结果。

## 5. 执行职责

ToolRegistry 注册 `(ToolSpec, executor)` 并按名称查找；各具体 Tool 接收已注入的查询服务并返回业务结果；Environment 包装统一 ToolResult、推进预算和发布可见状态。Tool 不创建模型客户端，Registry 不复制业务逻辑，Parser 不调用数据库。

工具描述与验证必须来自同一合同，并实际进入模型上下文。名称、参数、分页和返回字段变化应改变合同版本与资源 hash；训练、推理、恢复使用一致合同。只声明而未消费的参数必须移除或完成执行链，不能以注释掩盖。

## 模型可见合同与引用纠错

`ToolSpec.model_descriptor()` 从校验使用的 input_schema/output_schema、阶段和范围生成精简工具说明；参数描述就在同一输入 schema 内。模型只收到名称、用途、参数、返回 payload 结构和可用范围，版本身份不进入工具说明；未参与执行的 cache_policy/cost_model/read_only/preconditions/truncation_policy/failure_modes 占位字段已删除。通用状态及分页语义在 prompts/agent.txt 中说明。scan_statistical_anomalies 归入 MONITOR，注册时禁止没有允许阶段的工具。

`context.references.basis_refs` 与后台 `included_record_ids` 共用同一计算函数，预算裁剪后重新计算，并计入真实消息 token。L2 仍是取回索引：取回目标放 arguments，不能自动用作 basis_refs 或 Memory 判断依据。保持原可见性校验，不扩大引用权限。

引用错误指出字段、已知索引中的无效依据及修正方式；未知字符串仅报告数量，不回显任意输入。Memory 引用错误沿用原错误代码；公开动态消息通过 PublicValidationError 保留，不能把任意 ValueError 字符串当可信公开反馈。参数错误报告 next_action.arguments 下的字段路径、类型/边界和修正建议。

写法参考：AgentDojo 的类型/schema 与执行前校验（https://github.com/ethz-spylab/agentdojo/blob/main/src/agentdojo/functions_runtime.py），SWE-agent 编辑工具的具体字段、失败原因和修正提示（https://github.com/SWE-agent/SWE-agent/blob/main/tools/edit_anthropic/bin/str_replace_editor）。这里采用简短公开错误文本，保留现有 ToolResult/RPC 合同，不复制其完整框架。

错误目录只保存在 env/tools/feedback.py 的 `_CONTRACT_ERRORS` 中，以稳定错误码查找本次纠错提示。校验处显式抛出 `ContractError(code)`，分类依赖异常类型，不匹配普通 `ValueError` 的文字；Pydantic 包装的自定义校验也检查原始异常类型。RPC 仅在动作 validate 入口将请求错误返回为 `invalid`，状态读取、封装或内部执行异常返回 `runtime_error`，客户端保留为运行故障，不计为模型协议拒绝。它不会被完整写入 context；策略仅看到实际失败对应的反馈。模型适配器只接收 `act(context)`，工具合同随 context.messages 传递，不再生成另一份未使用的 tools 参数。

模型输入与工程状态分离：context 的 observation 使用显式字段清单；数据集/分区名、run_id、检测器支持的数据集清单、产物与查询哈希不进入模型消息。活动告警的 dataset/affected_host 是评估归属字段，不进入模型视图。原始卡片、告警、检查点与审计记录保留这些元数据；模型生成的 memory 操作不负责填写它们。证据时间、节点与事件 ID、ATT&CK 来源/版本、基线覆盖及检测器等待输入状态仍是调查信息，需要保留。

决策格式现在统一由 `decision_schema(registry)` 生成，供模型消息、结构化响应和编译入口共用。它嵌入同一工具参数 schema、允许阶段/范围和知识级别；必需引用、条件字段及子类型字段限制也在其中。`update_case` 的引用属于各条 `changes`，外层不再声明或接受引用。假设结论、证据/异常评价、告警、结案、延期及唤醒条件使用相应的字段约束。

格式检查与状态检查职责不同：schema 检查请求形状和静态组合；ActionValidator/Memory 检查当前可见性、已有记录、证据支撑及状态转换。`PHASE_REQUIREMENTS` 同时用于模型上下文和阶段校验。通过 schema 不代表已经具备作出判断的证据，但不能再以另一套隐含格式拒绝它。搜索知识的证据/缺口参数、非空查询、关系类型和部署检索上限与服务一致。

局部限制达到后，框架记录 `local_recovery` 和 `recovery_result`，先选择未让出的可调查案件，否则执行 `advance_time`。本窗口让出的案件保留到后续窗口，未解决的问题不会自动结案。恢复步骤不是模型决策，不增加 policy decision 数；实际推进仍消耗工具预算。恢复后的 memory 哈希和调度状态进入检查点，可导出校验及续跑。全局预算、流结束及运行故障仍保留独立的终止语义。
