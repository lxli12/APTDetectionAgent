# 历史设计记录

2026-12-10 更新：当前源码已删除告警级模型复核及对应的义务豁免。下文早期实施记录中的告警复核与配置对应历史版本。新实验和训练通过 `reviewer_agent` 配置良性结案及切窗交接复核。

本文保留早期讨论依据。当前上下文与交接合同见 [调查记忆](memory.md)，工具合同与执行职责见 [工具](tools.md)、[工具路由](tool-route-plan.md) 和 [仓库布局](repository-layout.md)。下文示例使用其当时的源码版本。

## 2026-12-11 上下文与记忆优化

当前软预算策略以 [调查记忆](memory.md) 为准。摘要生成超出软目标或重试耗尽时，保留已接受摘要与未覆盖历史，切窗按已通过的处置和推进结果继续。总容量检查同时计算实际输入及剩余输出额度。

Qwen27B 的第 7 窗首个摘要输入为 119,436 token，历史动作的嵌套消息约占 100,866 token。Gemma 第 1 窗首次摘要也有约 89,503 token 来自嵌套消息。两次回看使用 `2c95f46` 实际交付和模型模板。当前实现由动作参数、实际反馈、正式记忆和交付回执构造摘要，仅带近期已展示证据。正文长度失败缩小原动作批次，连续工具拒绝由运行循环提供局部纠错。主调查超出装入目标时复用已有定位裁剪旧正文，交接保留账本覆盖、续读动作以及独立的当前正式状态。

实现基础参考 Anthropic Context Editing 的旧工具结果清理、Deep Agents `main` 的展示前大结果卸载及 `SummarizationMiddleware.wrap_model_call()`，以及 Codex `main` 的压缩后状态装配。原始证据和回执沿用现有索引。 [Anthropic](https://platform.claude.com/docs/en/build-with-claude/context-editing) · [Deep Agents](https://github.com/langchain-ai/deepagents/blob/main/libs/deepagents/deepagents/middleware/summarization.py#L1551) · [Codex](https://github.com/openai/codex/blob/main/codex-rs/core/src/compact.rs#L452)

# 2026-12-06：1206 增量协议与调查提示统一实施

本轮仅修改本地 `src_26120302_1206` 的已有文件；不修改 `src`、`src_26120302`、服务器、环境、依赖、检测器或实验标签。实施前的精确源码保存在 `/tmp/apt-1206-before-incremental.tar.gz`，哈希清单在 `/tmp/apt-incremental-before.json`。以下内容是当前协议；后文历史实施记录描述各自当时行为，不再代表当前合同。

## 用户确认与实现基础

用户确认按“恢复并精简假设检验 → 告警与笔记增量输出 → 输入按记录减重 → 修复配置、复核材料和末窗分支 → 统一七阶段”的顺序落实。另明确确认：复核新增节点，以及已有节点理由或来源发生变化的情况；这类修改会增加一次整批主模型调用。没有引入逐节点独立模型调用或新的逐事件检查。

继续沿用已核对的官方实现基础，不接入或迁移编排框架：

- OpenAI Agents SDK 固定提交 `965a50b0a0889c6e8907001a5dff6b0bb68aa167`：`run_internal/session_persistence.py` 的 `prepare_input_with_session` 从历史与新输入构造请求，`save_result_to_session` 只追加本轮新项目并避免重存历史；`run_internal/tool_execution.py` 的 `_execute_single_tool_body` 先执行 `_execute_tool_input_guardrails`，拒绝则返回拒绝内容，允许后才 `_invoke_tool_and_run_post_invoke`。本项目沿用原生消息、提交前拒绝和失败反馈的分工；APT 证据语义、窗口交接和告警合并属于领域适配，不声称 SDK 内置了 APT 判定。
- 官方文件：[会话调用链](https://github.com/openai/openai-agents-python/blob/965a50b0a0889c6e8907001a5dff6b0bb68aa167/src/agents/run_internal/session_persistence.py)、[工具调用链](https://github.com/openai/openai-agents-python/blob/965a50b0a0889c6e8907001a5dff6b0bb68aa167/src/agents/run_internal/tool_execution.py)。
- Anthropic 2025-09-29 [上下文工程报告](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)，The anatomy of effective context：清晰而足够具体的系统指令，减少无价值的上下文；2025-09-11 [工具设计报告](https://www.anthropic.com/research/writing-tools-for-agents)：工具边界与 token 效率。复用这些机制方向，不复制其产品特定运行时。
- [RFC 7396 §2](https://www.rfc-editor.org/rfc/rfc7396#section-2) 对数组整体替换，不能直接按 UUID 合并 nodes。因此本项目使用明确的领域增量操作，不将其称为标准 JSON Merge Patch。

## 1. 假设检验与 system prompt

提示词恢复按关键未决解释比较恶意与最强合理正常解释，给出可以区分它们的观察；不强制每条事件创建两条笔记，不凭空编造正常解释。只保存重要发现、反证、判断变化、覆盖缺口和未决任务，复用已有 ID 与笔记。事实、假设、正式评估、历史交接明确区分；父节点已被告警不能成为独立恶意证据，也不要求每个参与子节点都单独产生 C2。

系统模板不再复制 read_detail 的多种参数形式及具体分页示例，工具目录是参数合同来源。ContextBuilder.system_prompt 从实际 action_history/history_compaction 消融及已装配的 alert_review 开关生成 Working context 规则；集合名称来自 STATE_RECORD_KEYS，避免另维护一份协议字段表。无历史、无压缩和关闭复核时不再承诺相应机制。没有新增思考预算或强行缩短推理，不能保证 thinking 不重复。

## 2. 告警和笔记的增量输出

- `manage_alert.publish`：summary、初始 nodes；每个新节点仍需 reason 与 sources。
- `manage_alert.update`：alert_id，及 summary/upsert_nodes/remove_nodes 中至少一项。upsert 已有节点只提交变化字段；新节点必须有理由和来源。sources 提供时替换该节点来源列表；未提及的字段和节点保留。remove_nodes 中每项需 node_uuid 与明确理由；增补/移除不交叉，移除全部成员后告警保留但不再贡献预测节点。
- `update_investigation.revise_note`：note_id 加至少一个变化字段，不再要求每次重写 text。原领域合并保留未提及的正文与来源。
- 后台继续发布完整 IncidentAlert 版本、节点集合、证据边及来源，历史版本不被改写。节点移除理由进入该次完整版本。案件节点并集、订阅、最终评价、TTD 和奖励继续消费完整状态；模型训练目标保留原始增量调用。

这是新实验合同，不兼容把旧 update.nodes 当成部分修改。没有旧协议兼容回填或历史 commit 白名单。

## 3. 输入按记录减重

消息上下文协议升级为 `window_tool_history_v2`。窗口进入、跨窗和成功压缩后的第一包为完整 snapshot；同窗后续 delta 中：

| 集合 | 身份 | 增量语义 |
|---|---|---|
| notes | note_id | upsert 中已有记录只含变化字段，remove 移出工作视图 |
| alerts | alert_id | 同上，nodes 再按 node_uuid 使用相同的 upsert/remove |
| related_cases | case_id | 仅交付变化的案件目录记录 |
| open_questions | task_id | 仅交付变化的未决任务记录 |

已有记录缺省字段不变，记录字段 null 表示移除该字段。其他直接字段、材料和分页对象仍整体替换；完整数组也表示集合整体替换。集合按身份解释，只有顺序变化不产生重复内容。observation 永远是当前独立结果；工作视图 remove 不删除持久记忆或改变告警。

`record_delta` 生成变化，`apply_record_delta` 和 `apply_public_state` 从实际交付包复原缓存；分页预估、最终编码和真实缓存使用同一投影。分片定位符不等于未交付正文。现有同包去重在增量投影后执行，不能引用已被省略的状态。实际历史消息不被事后修改。

此变更减少实际发送的状态内容；构建器仍先组织当前有界状态再比较，不声称所有 Python 组装和复制成本都被消除。没有新增逐事件验证。

## 4. 复核、事务、配置与末窗闭环

校验器进行原有 schema、可见性、来源和事务预演，将隔离 Memory 保留在 InternalDecisionEnvelope 的私有字段。复核比较预演中实际会保存的各个告警版本，而不只读取外层工具名或假定更新携带完整 nodes。一次决策有多个提案时仍只调用一次模型；同批多次修改同一告警也覆盖实际保存的中间版本，提案携带真实 alert_version，不能通过先加后删绕过复核。理由/来源等值、仅阶段修改、仅移除或摘要修改不增加复核。

整批允许后 `commit_preview` 接管隔离状态与 SQLite 索引，保持原 MemoryController 对象身份；不重复 transaction。变更通知复用已产生的 investigation_records，不再额外复制全部笔记/任务/告警来比较。复核拒绝、不可用、格式错误、输入超限或其他提交前失败时关闭隔离对象并丢弃全部提案。工具反馈记录实际是否提交；副作用顺序仍是记忆提交后工具执行，不声称所有工具失败都能回滚已经提交的记忆。

来源交付时，展示回执只登记真实消息的记录 ID、内容签名及位置到 delivery_sources，不复制后台正文。普通证据、已保留材料和冻结数组片段按所属记录登记；未展示的后台内容不进入索引正文。复核仅解析引用命中的消息，按位置取实际页/片段，重复页复用，排除无关片段；不会逐次扫描全部查询历史。索引随当前版本 Memory 快照保存和恢复；它不是完整调查断点恢复入口。

配置闭环：model_settings → plan_batch → run_attempt/runtime 白名单 → get_agent → APTDetectionAgent；训练 CLI 在 --set 前声明规范化 alert_review → RL 写入每个 episode → Swift get_agent 实际消费。显式关闭与输出比例不会因采集白名单遗漏而回退默认值。复核 prompt/响应 schema、主工具描述与 filter-agent 澄清反馈统一英文；英文三标签由原消费者一并校验，索引筛选规则不变。

指定 window_count 到末窗，以及未指定而自然到达数据流末尾，都在交接前结束。普通跨窗仍先摘要后开放下一窗；交接失败不开放新窗。摘要验收仅检查格式和长度，不声称摘要事实完整性已获独立核验。

## 5. 七阶段唯一语义

`registry.ATTACK_STAGES` 是枚举与英文解释的唯一来源，publish/update 的 schema 从它派生：

1. Initial Compromise：取得初始未授权访问或执行。
2. Establish Foothold：入侵后建立初始可用立足点。
3. Escalate Privileges：取得更高权限或安全控制权。
4. Internal Reconnaissance：为攻击发现内部系统、账号、服务或资源。
5. Move Laterally：访问其他内部系统或在其上执行。
6. Maintain Presence：持续保持或恢复攻击者访问。
7. Complete Mission：实现收集、外传、破坏等攻击目标。

阶段可选，不确定时省略；null 仅用于清除已有赋值，不是第八阶段。不新增强制阶段状态机、标签映射或阶段评分。

## 组件输入输出与生命周期

| 组件 | 调用位置、输入和输出 | 生命周期与边界 |
|---|---|---|
| 工厂/配置 | 初始化：冻结配置 → 环境、模型、上下文、记忆、可选 filter-agent | 整次运行，原模型服务策略不变 |
| 窗口/检测 | 首窗及推进：可见事件或冻结缓存 → 清单、评分 | 每窗准备，未来预取不公开 |
| Scheduler | 每次构建：当前案件 → 未关闭焦点 | 保留焦点，不自动规划或切案 |
| Context/Formatter | 每步：观察/有界记忆/历史/工具 → 实际消息、展示回执 | 同窗消息追加，状态按记录减重 |
| 主模型 | 每步：完整请求 → 单个原生调用 | 默认保留思考模式，不额外生成行动报告 |
| Validator/事务预演 | 模型返回后：调用及状态 → 已校验隔离结果 | 本决策，通过后接管，失败后关闭 |
| 告警复核 | 新参与者或理由/来源变化：版本提案/真实交付 → 允许或需证据 | 单批一次，仍是同一主模型服务 |
| 注册工具/filter-agent | 有效工具调用：恢复参数 → 原文页、索引筛选、续读/错误 | 精确读取不走筛选，来源和进度跨调用保存 |
| 正式记忆/检索 | 提交或显式读取：案件/笔记/任务/告警/来源 → 版本与命中 | 跨窗保留；检索不建立恶意判断 |
| 订阅/唤醒 | 新窗：有效告警/等待条件与新事件 → ready/复查提醒 | 跨窗，条件命中不是恶意证据 |
| 材料 | 显式 retain/release：已展示成员 → 任务关联原文 | 保留至释放；注入受焦点与任务约束 |
| 压缩/交接 | 容量或跨窗：累计摘要和交互 → 新摘要 | 原始轨迹不删除；末窗不调用 |
| 轨迹/评价/SFT/RL | 实际请求响应与完整告警 → 产物、样本、奖励 | 辅助生成不作为主调查动作目标 |

这里描述状态生命周期与调用关系，不是实测秒数。既有 decision_end 保存上下文、主模型、压缩和复核耗时；resources 中模型角色分别统计，真实运行性能与检测质量仍需独立新实验。

## 本轮验证

167 项本地检查通过：78 项既有工程 SQL 语义对照，89 项消息、窗口、增量、来源索引、复核、事务、配置和训练适配检查。其中新增 34 项覆盖七阶段逐项 schema、新旧告警更新合同、笔记状态独立修订、节点来源/理由变化触发范围、节点移除与订阅取消、同批中间版本复核、真实校验器与事务在完整步骤中的通过/拒绝、预演接管后索引可用、自然末窗、交付定位与重复页复用、采集入口实际 runtime 和 RL 实际 episode 配置。结果文件为 `/tmp/apt-incremental-checks/result.txt`。

86 个 Python 文件通过 Python 3.11 语法解析和本机编译检查；修改文件的模块、类、函数均有中文文档字符串。相对本轮起点修改 22 个已有文件，无新增/删除发布文件；原 src、src_26120302 及用户的三个工程优化 Python 文件与起始哈希一致。未改变 Git 暂存区。临时检查不加入发布目录。原检查中与旧协议相关的夹具已在临时副本按新合同更新；新增检查使用真实项目校验、事务、投影、索引及循环，模型响应为合成数据。工厂与训练适配的外部依赖仍使用隔离接口桩，配置传递测试执行实际入口函数并截获外部准备。

没有真实 API/vLLM、GPU、CUDA 扩展、完整 APT 或优化器训练验证，不声称误报率已下降或实际速度已提高。模型推理仍可能重复；摘要格式/长度通过不等于语义无遗漏。当前只是已确认修改范围内的本地验证，不声称全仓库不存在其他冗余或问题。

---

以下为之前的历史实施记录；字段块增量、旧复核范围及旧协议名称已由本页上方的新协议替代。

# 2026-12-06：窗口工作区、状态增量与告警批量复核

本轮只修改本地 `src_26120302_1206`。起始状态与服务器同名目录的 137 个源码文件内容一致；Mac 上没有 `/data1/...` 挂载。修改前精确源码（含用户新增工程优化）另存为 `/tmp/src_26120302_1206-before-window-review.tar.gz`，逐文件对照起始 SHA256 通过。原始 `src_26120302`、现有 `src` 和服务器源码未改。

## 已确认的选择

用户明确选择：同一 window 内追加消息，跨窗由交接摘要、未决任务和必要证据进入新工作区，不默认重放旧窗全文；首次告警／新增节点时进行告警级整批证据复核。这两项与重复状态调整合并实施，供用户一起验证。没有新增编排框架、源代码模块或依赖。

## 当前工作流程

1. 打开一个已完成准备的 15 分钟实际回放窗口，发布当前可见边界和 detector 目录；预取不等于模型提前看见未来数据。当前窗口的 detector 入口约束沿用原流程。
2. 进入窗口时发送完整公开状态。首窗是 system + user；后续窗包含新窗入口、累计 handoff，以及上一窗 advance_time 调用与实际反馈这一对过渡消息。
3. 窗内每步生成一个原生工具调用。适用查询仍走既有 filter-agent、冻结来源、公开分页或片段交付；没有把后台候选当作主模型已读。摘要动作元数据的 card_refs 也仅来自实际展示回执，不把后台生成但未交付的卡片 ID 当作已观察来源。
4. 工具反馈始终保留本次 observation。environment、scope、investigation 采用字段块增量：遗漏组内直接字段表示不变，发送的直接字段整体替换旧值（包括嵌套对象/数组，不递归补旧子字段）；显式 null/空数组表示清除当前工作视图字段，不代表执行了记忆删除或改变告警。按消息顺序应用增量；不改写已经发送的消息。
5. 已交付正文在当前窗口继续保留。达到既有容量阈值时仍允许窗内压缩，沿用 80% 触发、50% 单批目标、软压缩最多三轮及原纠错设置。
6. 主模型提交 advance_time 后，先完成原有合同校验和事务预演；如包含首次告警或新增节点，则先完成同一批量复核，再提交整组更新并执行推进。
7. 跨窗前，对所有已完成交互形成已验收的累计 handoff，仅保留最新推进调用等待反馈。交接成功后清空模型工作区和状态投影缓存，再开放新窗、接收新状态并唤醒任务。交接失败保留原文和最近已接受摘要，以 window_handoff_error 停止，不静默丢历史或开放下一窗。
8. 案件、笔记、任务、告警、已展示来源及成员权限、冻结游标、原始查询与轨迹仍跨窗保留。必要原文沿用现有按任务关联的 retain_material 材料视图；没有自动挑选新候选或把旧窗所有卡片展开。其他来源通过完整 ID 和原冻结游标读回。
9. 到达用户指定的最后一窗直接结束，不调用无人消费的跨窗摘要。

`no_action_history` 继续不注入历史／handoff。`no_history_compaction` 不能调用窗内或边界摘要，因此该显式消融保留跨窗原文，硬超限停止，不暗中清空历史；这与默认窗口策略的差异是禁用摘要组件的明确结果。

协议版本为 `window_tool_history_v1`。首次/新窗工具状态包使用 state_mode=snapshot，随后使用 state_mode=delta。观察正文独立更新，不能把上一条 observation 的残留字段合并到当前查询。跨窗工具反馈携带 window_transition，说明真实推进反馈与新窗可见边界，时间继续使用统一公开 UTC 格式。

## 告警复核闭环

`ActionValidator.validate` 完成参数、引用与事务预演后，`APTDetectionAgent._review_alerts` 检查已解析 memory_ops 中的 publish/update，而非仅看外层 tool_name，因此直接 manage_alert 与 advance_time.updates 统一处理。先前已在同一告警中的节点不因重复更新再次复核；普通读取和无新增节点更新不产生复核请求。

每次触发仅使用同一个主模型服务发出一份整批复核请求，不加载新的模型或赋予查询工具。输入包含本批新节点提案、被引用的实际已交付证据页及已交付片段和覆盖信息；不从 backend evidence 表补写未展示正文，不传入 ground truth。proposed summary/reason 明确属于未验证判断。

复核输出为英文 JSON：verdict 为 allow 或 needs_evidence；reason 解释整批判断；issues 指明本批 UUID、问题及缺失的区分性证据。UUID 候选和响应 schema 根据真实提案生成。allow 必须无 issues，needs_evidence 必须有 issues。引用校验仍使用既有流程；复核不把“来源中出现该节点”当作“恶意结论成立”。

只有整批 allow 才进入 `_commit_memory`。needs_evidence、响应格式错误、输入超限或服务失败均不提交该决策提议的笔记/任务/告警变更，也不执行工具或推进窗口；已发生的阅读交付、查询历史和失败反馈照常记录。反馈类别为 EVIDENCE_REVIEW 或 EVIDENCE_REVIEW_UNAVAILABLE，输入过大沿用 LENGTH_LIMIT，全部为英文，不伪装成参数格式错误或正常的空查询。

配置仅在 configs/agent.yaml 的 defaults.alert_review 维护：enabled=true、retry_limit=1；预算复用主 Agent 已解析的输入与输出额度，声明、prepare、RuntimeConfig、factory、Agent 和资源报告均有消费者。不是强制每个节点都具有外部通信；真实恶意载荷克隆可沿独立证据继承攻击角色。也不把 postgres、Firefox、sudo 或某个 UUID 写入白名单/黑名单。

## 误报规则和状态减重

调查提示、告警工具说明及摘要规则共同区分原始观察、模型解释、已提交状态。已保存的恶意判断不构成新佐证，“父进程已在告警中”不能循环证明子进程恶意；命令行意图、已观察执行与实际效果分别处理。没有直接规则断言某个数据集过程正常，也没有将当前标签灌入调查输入。

分页预估与最终编码复用同一状态投影，预估不重复执行逐记录正文去重；已经省略的长状态不再挤占新工具结果的估算预算。状态增量在当前工作视图投影后、正文去重前计算；去重只依据本次实际交付包，不能引用随后被省略的状态正文。每次摘要成功后强制刷新完整当前状态，避免正文已被压出但缓存仍标记为“不变”。状态按固定视图字段块比较和提交，未引入逐节点、逐事件或逐记录完整性校验。长笔记/告警只有对应字段块变化时才追加，旧消息仍保持当时原文。交付试算不修改已提交状态；与原展示回执一起在真实模型返回后提交。分片后的公开投影按实际交付更新，避免把未展示全文标成已经收到。

## 官方基础和适配范围

沿用已讨论的追加历史、原始轨迹与活动摘要边界机制，不迁移框架。告警前拦截参考 [OpenAI Agents SDK 965a50b0](https://github.com/openai/openai-agents-python/tree/965a50b0a0889c6e8907001a5dff6b0bb68aa167) 的 tool_guardrails.py：ToolInputGuardrail、ToolGuardrailFunctionOutput.reject_content；调用链为 run_internal/tool_execution.py 的 _execute_single_tool_body → _execute_tool_input_guardrails → _invoke_tool_and_run_post_invoke。官方在实际执行前 allow/reject，并将拒绝作为模型反馈；APT 来源范围、恶意证据判断和记忆事务原子性是本项目适配，不是官方已有的 APT 判定器。

窗口交接使用现有 Agent 循环、ContextBuilder 摘要与 MemoryController，按数据释放边界触发；这不是 OpenAI/DeepAgents 默认按窗口摘要的现成行为。没有重写一套通用运行框架。

## 持久化、训练与工程优化

复核保存在父决策文件的 alert_review 字段与独立事件中，保留请求 messages、动态 schema、原始响应、provider metadata、usage、接受状态和实际是否请求模型。统一 read_call_document/read_events 恢复；不会覆盖主模型响应，也不增加不受控的第二份历史全文。

资源报告新增 models.alert_review，用量与耗时独立，输入预检失败不会计作实际模型请求。跨窗摘要耗时仍计入相应窗口调查时间，最后一窗不额外生成交接。新协议的消息状态和窗口起点随 Memory 快照恢复；本轮没有增加完整实验进程恢复功能。

SFT 仍使用实际主调查请求和原生动作，只监督当前 assistant。Swift rollout 对没有调查工具的摘要/复核请求不生成调查 RolloutOutput，也不增加决策信用条目；所有请求复用官方思考解析，避免复核的思考正文被误作 JSON。原始响应保持原样，官方解析后的 native_message 单独传入实际历史并保存，避免后端原始解析字段与执行使用的原生调用不一致；仍保存其实际生成证据和用量。被拒绝的主提案及其反馈留在原决策轨迹中，供既有质量筛选/错误恢复使用。GPU、实际模型 API、完整 SFT/RL 优化未执行，不能宣称误报率已经下降。

用户四文件工程优化予以保留：邻居按关系的计数、时间边界与有界样例改为一次 SQL 聚合，底层筛选统一到 _event_filter，移除不再消费的 neighbor_query_events_per_read。48 组本地 DuckDB 与旧扫描实现对照通过，包括方向、关系、时间戳并列、自环、可见边界和大样例上限。这是语义对照，不是实际服务器提速测试。原 environment/windows.py、preprocessing/dataset.py、environment/tools/graph.py 与本轮起始哈希一致；agent.yaml 仅另加本轮复核配置，原删除项保持删除。

旧实验冻结 task 仍可能包含已删除的工程参数，不能用新版严格配置原地恢复或覆盖旧实验。旧源码已精确另存，后续联合验证必须使用独立新实验名并重新 prepare；不添加旧版本白名单或兼容回填。

## 本轮验证结果

133 项本地检查通过：78 项工程 SQL 与旧实现语义对照，55 项消息、权限、状态投影、分页预估、摘要刷新、跨窗交接、复核、事务前拦截、轨迹与训练适配检查。包括 11 个注册工具的统一消息路径；复核通过/拒绝/服务失败/格式错误/超限；多提案只调用一次；advance_time 内嵌告警连同其他记忆更新一起在复核后提交；旧状态嵌套字段整体替换；新窗入口在分片时保持独立；后台未交付卡片 ID 不作为摘要已观察引用。

86 个 Python 文件通过 Python 3.11 语法解析和当前本地解释器编译；修改文件的类、函数与方法均有文档字符串。临时检查位于 `/tmp/apt-window-review-checks`，未加入发布源码。工厂装配检查对未调用的 Transformers 加载入口使用导入桩，仅验证真实配置传递，不能当作模型加载验证；Swift 解析检查使用解析器接口桩与实际项目适配代码，未运行训练框架或优化器。

本轮相对用户工程优化后的起点改动 21 个已有文件，无新增或删除源码文件；三个工程优化 Python 文件保持起始哈希，agent.yaml 保留其参数删除，仅加入复核配置。原始 src_26120302 与现有 src 内容无变化。

没有调用真实 DeepSeek/vLLM，没有 GPU 或完整 APT/SFT/RL 运行，没有修改服务器、标签或旧产物。真实误报、漏报、摘要质量和耗时必须由用户的新实验一起验证，本地检查不能证明误报已经下降。


---

以下为此前实施记录；窗口策略、状态增量和复核以本页最新部分为准。

# 2026-12-06：连续工具消息历史实施记录

实施目录为 `src_26120302_1206`，比较基线为本机实际的 `src_26120302`，两者在本次修改开始时内容一致。此次没有从另一份 `src` 移植业务实现，没有修改服务器、依赖、模型参数、检测器、工具 schema 或 filter-agent 筛选策略。以下记录优先于后文保留的旧设计说明。

## 实际问题与本次行为

基线 `ContextBuilder._assemble_candidate` 只从最新 `last_result.payload.records` 组织当前正文；`history_entry` 保存动作、来源和分页等元数据，不展开过去交付的正文。`decision_view` 最终形成 system + 单个 user 状态快照。因此，持久存储中有卡片、存在查询记录，不等于后续模型请求中仍有该卡正文；正文退出输入也不必然由容量满触发。

本次改为首次 system + user，随后追加真实 assistant 原生调用与 tool 反馈。tool 的 content 仍采用本项目统一的 environment、scope、investigation、observation JSON 视图；其中 observation 保存当次实际交付的结果、正文、分页、错误和筛选进度。示意结构为：

```text
system
user: initial public state
assistant: native tool call A
 tool: public feedback and delivered body A, linked to A's actual tool_call_id
assistant: native tool call B
 tool: public feedback and delivered body B, linked to B's actual tool_call_id
```

读取 B 不再自行移出 A。跨案件、切换焦点、推进窗口也不会单独清空消息历史。正式案件、笔记、任务、告警和活动材料继续承担各自职责，不要求先写笔记或 retain_material 才能暂时保留已经交付的正文。最新 tool 反馈提供当前状态，历史快照不覆盖后来确认的更新。

这里保留的是主模型实际收到的公开内容，不是后台完整候选集合。filter-agent 看过而未交付主模型的候选、尚未显示的分页成员和片段正文，不会被补进主模型历史或作为其已读证据。已有 presented_records / presented_members 继续决定已展示来源和成员权限，不通过重新扫描历史正文来扩权。

## 逐模块修改

| 文件 | 修改及实际消费 |
|---|---|
| `models/` | 新增 `history_assistant` 保存原生输出；`conversation_messages` 统一组装会话和匹配调用 ID；`template_messages` 集中处理本地 Qwen 思考、工具参数及训练历史 mask。`render_chat`、SFT 转换、RL 推理复用适配层。定义版本标记 `append_only_tool_history_v1`。 |
| `agent/memory/memory.py` | 增加初始已交付消息；每条查询保存原生 assistant 及其后来实际交付的反馈。沿用 record_display 的提交时机，候选构造或分页试算不提前改变已交付历史。snapshot / restore 带上这些字段。 |
| `agent/interface.py` | 同步 Memory 接口声明和 record_query 参数，避免调用方与实现脱节。 |
| `agent/agent.py` | 在真实执行循环中将原始模型响应交给历史适配器并记录；运行设置和轨迹资源记录上下文协议版本。保留原来的生成、校验、事务和工具执行顺序。 |
| `agent/context.py` | 用真实会话取代 user.history 动作索引；完整消息与 tools 一起计数。增量复用已完成前缀，压缩时读取真实已交付正文。正文去重仅处理当次公开视图，不重写旧 tool 消息。修正先去重、后投影可能使唯一正文随被裁剪分区消失的问题。 |
| `environment/event_store.py` | 调用轨迹升级为 3.0，用 message_refs 引用 shared 中的完整消息；同一冻结消息对象不重复序列化或取摘要。read_call_document / read_events 还原完整 messages 与 tools，供既有轨迹分析、SFT 和奖励消费者使用。 |
| `learning/commands.py` | 启用 Swift preserve_thinking；真实用户边界的处理由适配层统一完成，避免 Swift 再把每次 tool 返回当作思考清理边界。 |
| `learning/swift_plugin.py` | RL 请求复用 template_messages；冻结 rollout 策略记录上下文协议。当前采样 token 和既有信用分配逻辑保持原流程。 |
| `prompts/system.txt` | 英文说明连续历史、重复读取、最新状态和历史交接摘要的语义。 |
| `prompts/history_compaction.txt` | 英文说明 actions 内包含真实 assistant 与已交付 tool 正文，摘要应保留实际观察、未决工作、覆盖范围与来源。 |
| 文档 | 更新本文、memory.md、sft-rl.md 和 README，说明新消息合同、持久化读取和验证边界。 |

没有新增源代码模块、通用编排层或依赖，没有改变现有工具参数恢复、schema 校验、英文纠错反馈和事务语义，也没有新增逐节点、逐事件、逐记录或逐窗口检查。

## 压缩与超限

沿用这份历史代码已经冻结的参数，而非套用另一份源码的默认值：

- 软触发阈值为输入预算的 80%。
- 单批目标为本批初始动作消息及旧摘要正文的 50%；不是把整个 context 压到 50%。
- 软压缩最多 3 轮，retry_limit 为 3，即每轮首次调用后最多纠正 3 次。
- 普通正文 keep_recent_decisions 默认5，摘要后保护 keep_recent_decisions_after_compact 默认1；即使显式配置为0，也保留最新尚待交付反馈，避免孤立 tool 消息。
- 摘要只覆盖已完成的调用与反馈单元。超大单元沿用既有顺序分段摘要，最后一段通过前不推进该决策的完整覆盖边界。
- 新摘要验收成功后才更新覆盖边界；失败保留原文，后续轮失败保留此前已经接受的摘要。
- 活动累计摘要以 historical_handoff 交接消息进入输入，不再额外复制 recent_decisions 索引。底层原始查询和调用产物不因压缩删除。
- no_action_history 明确关闭历史输入及其摘要；no_history_compaction 禁止摘要但保留原文。硬超限明确失败，不静默切换消融或丢弃旧正文。

单次工具结果过大时，既有公开分页和片段读回仍生效。连续历史不等于不受限地灌入所有后台数据。

## 推理、SFT 与 RL

规范历史保留供应商 reasoning_content 与原生 tool_calls，不把思考当成正文或独立证据。DeepSeek API 请求继续携带保留消息中的 reasoning_content。Qwen 本地模板转换按最后一个真实 user 处理思考边界，tool 不算新用户轮次；模板需要的 arguments 对象转换集中在适配层，网络原生调用仍保留 JSON 字符串参数。

SFT 输入使用当时完整请求，历史 assistant 明确 loss=false，当前目标 loss=true；不把过去每一步再次计入当前样本监督。RL rollout 使用同一上下文与模板转换，当前响应沿用框架原始采样 token。filter-agent 与摘要请求不混成主调查 assistant 的监督目标。未执行真实训练，不能据此声称训练效果或底层 CUDA 路径已经验证。

## 官方依据及采用范围

采用已有组件中的机制，不安装或迁移框架：

- [OpenAI Agents SDK，965a50b0](https://github.com/openai/openai-agents-python/tree/965a50b0a0889c6e8907001a5dff6b0bb68aa167)：`src/agents/run_internal/session_persistence.py` 的 prepare_input_with_session / save_result_to_session，参考追加真实输入输出；`memory/openai_responses_compaction_session.py` 参考压缩成功后替换活动历史。没有照搬其按消息项数触发的默认策略。
- [DeepAgents，ad1559a6](https://github.com/langchain-ai/deepagents/tree/ad1559a699b3dfee9bbcc707821ebe5536e401c1)：graph → summarization middleware → wrap_model_call 的完整状态路径，参考原始历史与摘要边界分离。没有采用外部原文卸载失败后仍继续替换的风险行为。
- [LangChain，92755211](https://github.com/langchain-ai/langchain/tree/92755211c7b991226b0ff42dfdfffce1b5c7968f)：`libs/langchain_v1/langchain/agents/middleware/summarization.py` 的安全切分逻辑，参考保留 assistant/tool 配对。
- [smolagents，c2398ddc](https://github.com/huggingface/smolagents/tree/c2398ddc6c9236b812e1299a82cdf86b8753cc4b)：agents.py / memory.py 的 ActionStep 与 write_memory_to_messages，参考保留实际观察及错误，而非只保留动作摘要。
- [DeepSeek thinking mode](https://api-docs.deepseek.com/guides/thinking_mode/)：遵守工具续接中的 reasoning_content 要求。
- [Qwen3.5-27B 官方模板](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/chat_template.jinja)：按真实 user 边界处理思考，使用官方模板编码工具消息。该链接为调研时 main，未将其作为固定版本模型验证。
- [ms-swift v4.6.1](https://github.com/modelscope/ms-swift/tree/v4.6.1)：核对 template/base.py、template/utils.py、template/templates/qwen.py、loss_scale/base.py 中的思考保留、工具轮次转换和显式 loss 字段消费。版本与本项目学习依赖一致。

本项目保留 APT 的时间可见性、证据权限、来源引用、分页覆盖、案件状态及调查摘要规则；这些不是上述通用框架直接提供的领域机制。

## 实际验证与限制

临时测试位于 `/tmp/apt-context1206-checks/test_history.py`，不进入发布源码。27 项本地检查通过，覆盖：A/B 正文连续保留、候选与实际交付隔离、完整输入计数、全部 11 个工具的通用关联 ID 交付路径、多调用拒绝、损坏参数修复历史、跨窗口续接、摘要读取真实正文与配对切分、摘要请求失败不推进、超大交互全部片段完成后才推进边界、硬超限不丢原文、Memory 快照恢复、DeepSeek 请求字段、Qwen 适配与监督 mask、3.0 轨迹读写，以及真实 Agent._step / ActionValidator / EventRecorder 在合成环境中的两步闭环。

最终检查：目标目录 14 个文件改动，无新增或删除源码文件；86 个 Python 文件通过语法编译检查，修改文件的类与函数均有文档字符串。修改前后文件哈希核对确认 `src_26120302` 和现有 `src` 均无新增、删除或内容变化。

测试使用合成记录、合成模型响应和替代外部数据源；token 预算用字节计数夹具验证组合范围，不作为真实模型 token 数或性能数据。没有调用真实模型 API，没有 GPU 推理、真实 tokenizer 全链路测试、完整 APT 实验或实际 SFT/RL 优化，因此未给出速度提升比例、重复读取下降比例或检测效果结论。

Memory 快照能够恢复本次消息状态，调用轨迹能够读回完整请求。基线 APTDetectionAgent._initialize_run 只支持新运行，这次没有新增完整实验进程断点续跑能力；不得把组件恢复测试解释为完整进程恢复已实现。旧轨迹可以按读回接口查看，但缺失的历史正文不会事后补造，旧运行也不会被原地改成新协议。

3.0 调用 JSON 的 input.context 使用 message_refs，离线分析应调用 read_call_document 或 read_events；直接读取 JSON 并假定内嵌 messages 的外部脚本需要同步调整。新旧实验应使用不同运行输出目录，原实验产物保持原样。

---

以下为既有设计记录；涉及消息历史、思考保留或恢复能力时，以本次实施记录和实际源码为准。

# Context、Memory、推理缓存与反馈调整方案

当前执行配置按 `configs/agent.yaml` 冻结。主调查的输出比例为 15%，输入装入目标由 `context.input_fill_ratio` 独立设置为 65%，软压缩触发比例 `compaction.trigger_ratio` 为 70%；filter-agent 输出比例为 10%，关闭 thinking。历史摘要使用自己的输出额度与重试配置。本文早期方案中的算例保留作设计记录，当前生命周期与参数见 [调查记忆](memory.md) 和 [工具合同](tools.md)。


历史说明日期：2026-12-02；其中恢复设计不等于本目录的完整进程恢复能力，具体实现边界见本页首部。新实验主Agent默认256K、filter-agent默认64K；第5节保留此前256K容量设计及算例，属于历史说明。服务器保持只读，未部署新源码或修改环境。

## 2026-12-02补充设计

当前软阈值摘要的分母、三轮上限与逐轮重试规则见[记忆说明](memory.md#预算触发与失败处理)。

## 1. 已确认约束

| 范围 | 约定 |
|---|---|
| 语言 | 终端、代码注释、文档字符串及公开文档中文；模型prompt、工具说明、环境反馈及纠错英文 |
| 容量 | 主Agent新实验默认总容量262144、filter-agent65536，安全余量1024；输入、输出从剩余容量按比例派生 |
| 日常整理 | 每轮按APT任务目标整理工作区、消除重复展示，不等待摘要阈值 |
| LLM摘要 | 输入预算80%触发，本批初始材料的50%为压缩后目标；尽量低频且保留继续调查所需信息 |
| 思考 | 调查使用各模型真实支持的最高档；只有开关的模型为on；摘要能off则off，否则GLM-5.3用low |
| 恢复 | thinking与effort继承冻结设置，不接受resume覆盖；设备仍由当次命令行分别指定 |
| 超限 | 取消自动省略历史的降级；无法构造合法输入时stop并保留断点 |
| 消融 | 重新定义，不沿用含义混杂的disable_*；形式为no_<明确组件名> |
| 编号 | 修复事件ID、记录ID、分页位置的实际读回链路，不只改提示词 |
| 摘要长度纠正 | 把上次摘要交回模型压缩，每轮首次加最多3次纠正；保留最近通过的结果 |
| 全局链路 | Agent、resume、轨迹采集、SFT、RL rollout、导出评估及产物均需核对真实消费者 |
| 性能与权限 | 不新增逐节点／逐事件／逐文件校验；不改服务器环境，不扩大GPU可见范围 |

## 2. 术语、包含关系与组件边界

旧代码将多类状态保存在MemoryController中，不意味着它们属于同一个实验组件。下面区分“数据集合”“业务组件”“运行时缓存”。组件名称与当前实现边界见第4节。

| 名称 | 类别与职责 | 包含什么 | 不包含什么 |
|---|---|---|---|
| context | 本次发给模型的消息集合 | 固定指令、当前工具协议、工作区视图、操作历史视图、历史摘要 | 不等于持久数据库；不包含上一轮thinking全文 |
| investigation_memory | 持久调查记忆组件 | 案件、结论与反证笔记、未决假设、待办、告警状态及其来源引用 | 不等于LLM聊天历史；不负责KV缓存 |
| evidence_store | 原始观察与证据记录存取 | 已返回异常卡、证据卡、原始调用结果及其定位、覆盖范围 | 不把异常分数自动认定为攻击 |
| memory_retrieval | 调查记忆检索组件 | 已知ID读取、实体关联、全文查询、冻结分页候选 | 不搜索未来数据或真实标签；不是摘要生成 |
| case_scheduler | 案件选择与唤醒组件 | 当前焦点、待办就绪、事件时间触发及索引匹配 | 不自行判断恶意性、合并攻击或提交告警 |
| context_workspace | 每轮输入装配组件 | 按焦点加载必要状态、结果去重、分页展示、保留定位 | 不删除持久记忆，不生成新的事实与结论 |
| action_history | 已发生决策与实际反馈的数据集合 | 动作、参数、结果定位、成功失败、记忆变更 | 不是新建的业务模块；不含隐藏thinking |
| history_summary | LLM生成的数据集合 | action_history已覆盖范围的交接摘要、范围及原始证据定位 | 不是正式案件状态，不替代证据正文与实际告警 |
| history_compaction | 历史摘要生成组件 | 触发、批次构造、调用、纠正、验收、覆盖范围提交 | 不直接修改调查结论；与history_summary不是同一概念 |
| inference_cache | 模型后端运行时缓存 | 精确前缀的KV／混合模型状态 | 不是可供LLM读取的memory；不是检查点恢复的权威状态 |

### 两类历史的关系

“未摘要历史”只是action_history中尚未被已接受摘要覆盖的记录集合，不是另一个组件。若已接受摘要覆盖决策[1,k]，正常历史视图展示摘要[1,k]与原始动作[k+1,n]，不再次展开[1,k]的动作正文。失败摘要不推进k。

两者在覆盖决策区间上应互补；语义上可能都提到同一案件／实体，不能把这种必要的跨阶段关联当作重复事实删除。正式memory可能也引用相同证据，优先展示其当前权威状态，摘要保留尚未被其承接的历史连续性。旧摘要再合并时，只替换其覆盖范围，不把新旧摘要同时当作独立证据。

没有某份历史永久驻留context的保证。正常常驻的是任务指令、当前时间边界与控制、实际可用工具协议；案件状态、历史摘要、未摘要动作、证据页按明确的工作区规则加载。必须常保留最新工具反馈与继续当前任务所需状态。任何移出项都要有真实可用的读回入口。

## 3. 旧开关的问题与已移除的降级路径

| 修改前实现 | 当时的消费位置与行为 | 问题 |
|---|---|---|
| disable_memory | ContextBuilder调用MemoryController.context_view，仅按当前窗口筛选案件、notes、tasks、alerts、queries等；Agent跳过memory.wake | 不是关闭全部Memory：仍创建、接收并持久保存部分状态，名称与实验作用不一致 |
| disable_history | history_view同时不展示未摘要动作与history_summary；_summarize_context也被阻止 | 一个开关同时改变历史展示与摘要调用，难以隔离因果 |
| disable_compaction | Agent阻止摘要调用 | 硬超限后仍可能走omit_history，导致“无摘要组”还混入自动丢历史 |
| omit_history=True | Agent构建输入失败且摘要不可用后，再调用ContextBuilder.build；history_view不展示动作历史与摘要 | 原持久状态未删，但本轮输入语义改变；不是推理输出解析阶段的故障 |

这里的“no_compaction不能调用摘要、no_history不能注入summary”是正确性要求，不是声称已发现这两种具体违规都发生。修改前的问题是自动omit_history降级和消融耦合；当前已取消自动降级，硬超限明确stop，不自动改变组别。

## 4. 独立组件与组合控制

取消no_investigation_memory总开关，不以一个布尔值同时改变写入、检索、焦点和唤醒。以下名称已接入本地配置、工具与执行链。

| 独立命令名 | 关闭的能力 | 保留的能力与边界 |
|---|---|---|
| no_note_memory | 假设／发现笔记写入与修改；新实验没有笔记可回忆／检索 | 原始证据、直接结论、任务及告警输出 |
| no_task_memory | 调查待办写入、task/tasks读取及自动视图 | 笔记、案件和告警监视分别控制 |
| no_memory_retrieval | 主动read_memory入口 | 自动有界回忆、read_detail与原始事件查询 |
| no_event_wakeup | 事件／事件时间条件自动复查与订阅同步 | 手动读取、更新待办；不自动完成等待任务 |
| no_case_context | 案件与相关案件自动context视图 | 身份、输出归属；主动检索仍独立控制 |
| no_alert_context | 历史告警自动context视图 | 正式预测发布、更新和账本 |
| no_context_deduplication | 正文去重与重复记忆命中复用 | 协议字段转换和容量校验，超限不自动换组 |
| no_action_history | 原始操作历史及其派生摘要进入输入；不调用服务于该视图的摘要 | 最新观察、正式memory各组件独立保留 |
| no_history_compaction | LLM历史摘要调用与新增提交 | 原始操作历史；硬超限stop |
| no_detector | 检测器线索工具及模型输入视图 | 原始溯源查询；不代表删除部署或停止共享缓存准备 |

显式案件关联保持可用，不提供no_case_links消融。context_workspace是装配边界，具体回忆视图与正文去重分别控制，不设含义不清的总开关。

### 所有实验统一直接结论合同

| 操作 | 模型提交字段 | 持久与实际消费 |
|---|---|---|
| manage_case.close | outcome、conclusion、sources | 案件保存conclusion／conclusion_sources；按案读取、来源索引、版本记录、最终报告消费 |
| update_investigation.task,state=done | conclusion、sources | 任务保存相同字段；任务读取返回正文及来源，最终报告显示完成依据 |

sources为[{"record_id":"EV-..."}]等已实际展示的来源。结案不再使用conclusion_note_id，完成任务不再使用completion_note_id；不创建一条隐式笔记。未解决任务仍需完成或明确取消，恶意结案仍需原始证据与有效告警。普通实验和无笔记组使用同一合同。

### CLI与冻结

```text
--ablation no_note_memory --ablation no_task_memory --ablation no_event_wakeup
```

表示同一个实验的AND组合。重复同一项幂等。prepare／首次run冻结有效集合，resume禁止CLI及--set改组；源检查点续跑也要求相同集合，防止从full组继承笔记后声称纯无笔记消融。

实验网格的--variant用于选择预注册组合（多个值为多个实验）；每个Variant用ablations列表声明组成。generate／batch和RL rollout使用同一组件集合与执行器；advance_time.updates采用同样裁剪后的schema，执行层也拒绝禁用笔记／任务写入。

## 5. 256K预算与实际输出证据

模型原生能力：[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)、[Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B)均支持262144输入输出总token。模型能力不等于单卡A800上已经验证满长度，尤其27B还需与检测器、混合注意力状态和临时工作区共同核算。

本次只读统计theia_e3三个*_test_26113003目录的调用产物，取有usage.output_tokens的记录；P50为排序后中间位置，P95为floor(0.95N)位置。运行持续增长，下表是读取快照，非完整实验结果；没有usage的请求不纳入。

| 模型 | 调查样本数 | P50 | P95 | 最大 | 达8192次数 | 摘要样本数／达2048次数 |
|---|---:|---:|---:|---:|---:|---:|
| GLM | 409 | 531 | 1746 | 3854 | 0 | 201／22 |
| Qwen9B | 630 | 641 | 8192 | 8192 | 84 | 18／11 |
| Qwen27B | 103 | 4164 | 8192 | 8192 | 12 | 43／43 |

输出含thinking；触顶分布被旧上限截断，不能推断无上限需求。提高输出上限只允许完整生成，不保证模型更快或输出更短。

### 已确认的取整比例

设C=262144、S=1024、A=C−S=261120。每个用途维护独立输出比例r，O=floor(A×r)、I=A−O。不能把两个独立用途因当前取值相同而合并参数。

| 用途 | 建议输出比例 | 派生输出上限O | 派生输入上限I | 理由 |
|---|---:|---:|---:|---|
| 调查 | 20% | 52224 | 208896 | 用户确认取整比例，为被旧8192截断的输出留出空间 |
| 摘要／摘要再压缩 | 5% | 13056 | 248064 | 默认off／low，单独留出摘要完整输出空间 |

调查输入触发0.8I约188007，目标0.5I=117504。摘要正文目标建议为摘要输出额度的80%，正文硬限制建议为90%，为JSON包装和GLM思考预留一定空间；这不保证GLM低强度永不耗尽额度。最终比例须确认，不沿用原1024正文硬帽。

## 6. 摘要实际输入与完整流程

摘要请求不是“删除全部system消息”：它用专门的摘要system prompt替换调查system prompt。完整输入计数包括摘要prompt、模板包装和所选正文，不能漏算system token。

| 内容 | 是否进入摘要 | 说明 |
|---|---|---|
| 调查system prompt／完整工具schema | 默认不复制 | 摘要不执行调查工具；摘要prompt保留证据与权限约束 |
| 当前案件目标、相关正式memory与覆盖范围 | 需要 | 是防止旧结论覆盖新状态的对照依据 |
| 待压缩操作历史及其必要工具结果 | 需要 | 历史中的结果定位必须能还原需要压缩的实际观察 |
| 相关旧摘要 | 合并其覆盖范围时才需要 | 不反复压同一范围，不把摘要变成独立证据 |
| 全部原始图／未来窗口／真实标签／thinking全文 | 不进入 | 不属于已观察调查材料 |
| 仅因当前不相关而移出的其他案件全文 | 不自动塞入 | 保留检索入口，避免摘要变成全库汇总 |

如果用户希望摘要输入为“整个当前工作区去掉调查system”，还须明确是否带完整工具schema、已整理正式memory和最新观察；本文建议按上表构造，而不是把context当作不可分割的一串文本。

| 步骤 | 行为 | 是否改变持久事实 |
|---:|---|---|
| 1 | 工具结果与实际事务写入对应存储，更新已有增量索引 | 只按真实执行反馈改变 |
| 2 | 每轮围绕案件、待办和新证据重建工作区，去重同一结果的重复展示 | 否 |
| 3 | 按实际模板计数，低于80%则直接调查 | 否 |
| 4 | 超过80%且有可压缩历史，构造足以向50%释放空间的批次 | 否 |
| 5 | 用摘要prompt及所选材料调用模型；Qwen off、GLM low | 生成候选，不提交 |
| 6 | 格式合法且长度可用，提交候选与覆盖区间，再重建context | 只改变历史展示表示，不改案件结论 |
| 7 | 过长时将摘要prompt＋最后候选摘要＋长度纠正信息交回模型 | 不重发完整原始批次；覆盖范围仍继承原批次 |
| 8 | 最多总共3次调用：首次1次＋额外重试2次（retry_limit=2） | 不静默无限循环 |
| 9 | 最后结果低于硬限制但高于建议目标，可接受；仍超过硬限制／JSON不完整则stop | 不保存无法合法使用的摘要，不截断JSON冒充成功 |
| 10 | 成功后T≤50%则结束；若必要固定状态已超过目标，明确报告无法到达目标 | 不为追求50%删除必要信息 |
| 11 | 仍有大量未覆盖历史，是否继续另一个批次须按待释放范围决定 | 不机械强制“一次摘要必须覆盖全部历史” |
| 12 | 任何最终输入硬超限且无合法结果时stop，保留断点 | 取消自动omit_history |

“失败后重试与收益阈值”此前并不是用户要求，也不是一个已有完整机制：现有代码是retry_limit=1和失败后按决策数冷却4次。此前建议的额外收益阈值只是提案，本版不把它当已确认要求，不新增该数值参数。只需使用已有前后token计数报告实际变化，防止逻辑上重复处理已覆盖范围；更多策略另行讨论。

长度与格式纠正共享总共3次摘要调用；API错误仍按模型请求策略处理，不当作可缩短的摘要正文。没有完整summary字符串时不进入摘要再压缩，不把截断字符串当合法结果。

## 7. KV缓存与A800推理加速

KV缓存不能任意从正文中挑选片段并拼装。精确前缀一致才可复用；前部变化会影响后续状态。Qwen3.5为混合注意力模型，除KV外还有循环状态，不能仅按普通Transformer缓存处理。

当前本地生成统一由vLLM执行，分块预填充与前缀缓存交给引擎；项目不再保留独立Transformers生成与Python前缀缓存。snapshot不保存KV，resume重新建立缓存，不改变冻结模型或调查状态。

| 方案 | 对当前项目的具体含义 | 限制／实施条件 |
|---|---|---|
| 稳定前缀 | 固定system与稳定工具说明放前，案件、时刻与工具结果等变化字段放后；同类消息稳定排序 | 实际可用工具发生变化不能为了命中缓存谎报权限；先核对现有固定消息协议 |
| 扩展精确前缀复用 | 利用后端支持的缓存策略复用完整稳定前缀；摘要与调查缓存独立 | 验证Qwen混合状态拷贝与匹配语义，不实现任意中间片段KV拼接 |
| 分块预填充 | 复用现有能力，结合实际显存测量调整块大小 | 更小块可降低峰值，不保证单请求更快 |
| 常驻已加载权重与有界前缀 | 不为每个工具调用重新加载LLM；缓存预算与检测器共享显存留出空间 | 缓存仅限指定GPU；不将256K全量静态预分配当默认 |
| 兼容注意力kernel | 核对当前Torch、CUDA、Qwen混合算子及Ampere支持后选择已支持实现 | 不能照搬Hopper/Blackwell配置，不擅自升级服务器依赖 |
| vLLM专属服务 | Paged缓存、自动前缀缓存、分块prefill、单请求并发上限 | 已确认为唯一本地生成后端；实际混合缓存与GPU效果仍需验证 |
| CPU offload／缓存量化 | 显存不足时的候选 | offload是用传输换显存，通常不是加速首选；量化需要模型与GPU后端验证 |
| 限制无效生成 | 摘要关闭thinking，合理输出比例与纠错 | 前缀缓存主要减少prefill，无法直接解决数千thinking token的decode耗时 |

参考：[Transformers缓存策略与前缀复用](https://huggingface.co/docs/transformers/main/en/kv_cache)、[vLLM自动前缀缓存](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)、[vLLM Qwen3.5-27B recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-27B)。公开recipe不是A800单卡256K的实测证明。保持256K容量上限，不意味着把每轮输入塞满或一直保留全部历史KV。

## 8. record_id具体是什么

| 类别／示例 | 实际内容形式 | 与原始UUID关系 |
|---|---|---|
| 异常卡ANOM-… | AnomalyCard：detector_id、粒度、分数／阈值、时间范围、节点与事件成员、观察与局限 | 一个卡可能关联多个node／edge；分数不是标签 |
| 证据卡EV-… | EvidenceCard：查询来源、observation.entities/events、原始引用、实际查询覆盖与data_quality | observation保存命令、路径、地址和事件关系，不只是编号 |
| 调查记录CASE/NOTE/TASK/ALERT-… | 案件问题与状态、判断和来源、待办条件、实际告警预测节点及证据边 | 是调查状态，不等于事件，也不代表LLM一句话就提交成功 |
| node:UUID | 原始实体身份 | 附带类型与已有path/cmd/IP等属性解释 |
| edge:…／event_id | 原始事件身份 | 表示谁在何时对谁做什么，不应直接当record_id |
| page_token | 某次结果的分页位置 | 不是记录或事件身份；与冻结查询范围绑定 |

必须核对trigger→输出说明→schema→读取入口→正文返回→引用权限完整链。没有可读入口时先讨论补齐，不能编造纠正命令。

## 9. 统一错误格式

模型可见反馈统一为一行英文：CATEGORY: specific problem, expected option/range/shape or required next action. 参数、字段、操作和枚举值使用单引号。

| 类别 | 用途 |
|---|---|
| FORMAT_ERROR | 无法得到完整、唯一的JSON对象；思考未闭合且未达到生成上限 |
| LENGTH_LIMIT | 真实生成额度耗尽或单次context/摘要容量不足，不用于累计调查用量停止 |
| INVALID_ARGUMENT | 缺少字段、参数类型、枚举或范围错误；时间范围也属于此类 |
| INVALID_REFERENCE | 案件、事件、记录或实体引用无效或尚未展示 |
| UNAVAILABLE | 当前工具、资源或实验功能不可使用 |
| STATE_CONFLICT | 请求与当前案件、任务或上下文状态冲突 |
| RUNTIME_ERROR | 服务异常或工具内部执行失败，不能归因于模型参数 |
| OK | 工具执行成功 |

实际选项与范围来自已有schema和状态，不猜测。空结果和部分覆盖属于正常数据反馈。校验拒绝独立记录为`decision_rejection`，没有工具调用编号；有可识别工具时保留请求名称，否则为空。拒绝消耗模型决策预算，不消耗工具调用预算；进入工具执行后无论成败都计调用。字段位置及工具执行、记忆提交状态保存在结构化反馈中。

## 10. 全局链路、冻结与进度

| 链路 | 必须核对 |
|---|---|
| config／CLI→RuntimeConfig→factory→ContextBuilder／Policy | 预算比例、真实thinking能力、工作区与消融均有消费者，不重复默认 |
| prepare／首次run→冻结配置→checkpoint→resume | 新设置首次运行前冻结；resume继承原设置并拒绝thinking/effort覆盖；旧32K不自动变256K |
| 原始记录→memory索引→工具→反馈→下一轮context | ID类型、实体属性、分页、展示回执和引用权限一致 |
| 独立Agent→轨迹generate/batch→RL rollout | 使用相同组件语义和预算公式，不复制实现 |
| SFT／RL训练→官方框架max_length与模板 | Agent容量当前也被训练消费，须核对上限变化及长样本显存，而非仅改Agent入口 |
| 消融→真实工具暴露／写入／检索／唤醒／输入视图→产物 | 不能只隐藏prompt；每组定义必须能解释行为与输出 |
| 产物→评估／导出 | 实际参数可追溯，标签只在独立评估使用 |

终端中文显示真实阶段：读取配置与断点、加载模型及分词器、启动检测器、恢复状态、恢复调查记忆与轨迹、继续窗口。案件进度在已有状态变化时报告焦点、简短目标、状态、待办和告警变化；不逐轮扫描全库，不加载标签。时间采用配置的Asia/Shanghai但不打印时区名；数据边界仍UTC。决策行仅保留窗口、决策、工具、结果、总耗时、thinking耗时及输入／输出token；未知字段省略，移除INFO/WARNING前缀。

## 11. 第一阶段实施与剩余项

| 项目 | 需要确认的具体选择 |
|---|---|
| 预算比例 | 调查20%、摘要5%；输入分别208896／248064，输出分别52224／13056 |
| 摘要正文 | 使用目标80%／硬限制90%的摘要输出额度；最后候选仍不满足硬限制则停止 |
| 连续重试 | 已确认总共3次：首次＋纠正重试2次；配置retry_limit=2并有中文说明 |
| 摘要来源 | 已确认专用prompt＋所选历史／必要memory／实际工具观察；长度重试只发送上次摘要 |
| 输入硬超限 | 已移除自动omit_history降级；保留原始历史并停止 |
| thinking | 首次准备／运行支持开关与真实强度；resume拒绝相关CLI及--set覆盖；GLM摘要low、本地摘要off |
| 恢复安全 | 冻结数值不被当前默认覆盖；恢复状态不匹配不自动删除原断点重跑 |
| ID读取 | 触发事件登记为已观察；明确read_audit_events(event_ids=...)；无新增原始事件扫描 |
| 日志 | 配置时区、简洁token与thinking耗时、恢复阶段和案件变化进度已修改 |
| 测试边界 | 本地无Torch/GPU；轻量真实函数及受控CUDA接口验证，不代表完整推理或256K显存验证 |
| 消融 | 已接入独立组件、AND组合、schema与写入门禁；不包含案件关联消融 |
| 稳定前缀 | 本地Agent统一使用vLLM专属服务，复用官方混合前缀缓存，见第14节 |
| 工具反馈 | 公共格式、参数、引用、嵌套更新与环境路径统一；测试不代表每个真实数据分支已运行验证 |

组件与直接结论合同已按用户确认实施；修改仅在本地，服务器代码、环境和产物均未修改。

## 12. vLLM与ms-swift兼容性核对（只读）

| 项目 | 已确认／限制 |
|---|---|
| 服务器硬件 | nvidia-smi返回A800-SXM4-80GB，81920MiB，驱动550.90.12 |
| 主机系统 | Linux 5.4.0-169-generic，Python报告glibc2.29；容器系统需另外核实 |
| 容器访问 | SSH账户无Docker socket读取权限，sudo也不允许相应docker命令；未修改权限或环境 |
| 用户提供的容器版本 | Python3.11.18、glibc2.31、Torch2.10.0+cu128、Transformers5.20.2、vLLM0.19.1 |
| Torch与vLLM依赖 | vLLM v0.19.1的requirements/cuda.txt明确要求torch==2.10.0，与用户结果一致；仍未验证已装扩展ABI和实际CUDA生成 |
| ms-swift版本 | 用户直接读取distribution元数据确认为4.6.1，与项目学习入口声明一致 |
| 驱动与CUDA | 550.90.12处于CUDA12.x小版本兼容驱动范围；该兼容有特性与PTX限制，不能据此保证所有vLLM内核可用 |
| 后端决策 | 保留现有环境，不因查看最新版文档便升级；下一步针对vLLM0.19.1、实际CUDA构建与Qwen模型做匹配核对 |
| ms-swift能力 | 官方4.6文档支持vLLM用于推理／部署／RL；项目已有独立rollout启动链，不等于普通Agent自动改用vLLM |
| 混合缓存限制 | 注意力KV与循环状态必须匹配同一前缀位置；align等模式依赖可恢复状态检查点和块对齐，不能只命中注意力KV就直接复用；命中率可能低于文本公共前缀比例 |
| 版本差异 | recipe仍提示混合prefix实验性，最新引擎又在演进；应以将要安装的固定版本核对，不照搬最新flag到旧环境 |
| 资源边界 | 缓存池必须给同卡检测器留余量，只能使用指定设备；不使用示例中的所有GPU配置 |
| Qwen3.8补充 | 模型模板支持xhigh/medium/low；本地注册表由`policy.reasoning_effort_levels`声明，默认`medium`，CLI `--reasoning-effort`按模型校验；实际权重与模板仍需在服务器验证 |

资料：[ms-swift4.6 Qwen系列实践](https://swift.readthedocs.io/en/v4.6/BestPractices/Qwen3_8-Best-Practice.html)、[vLLM混合缓存设计](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/)。不以模型可导入代替CUDA生成及完整实验验证，不在学校服务器反复访问GitHub或Hugging Face安装依赖。

兼容性补充来源：[vLLM v0.19.1 CUDA依赖](https://github.com/vllm-project/vllm/blob/v0.19.1/requirements/cuda.txt)、[v0.19.1 GPU安装要求](https://docs.vllm.ai/en/v0.19.1/getting_started/installation/gpu/)、[NVIDIA CUDA小版本兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。版本配对、二进制可加载、实际CUDA生成和完整256K实验是不同层次，不互相代替。

## 13. 新旧实验隔离与验证范围

本轮修改了工具参数合同及消融字段，旧conclusion_note_id／completion_note_id、disable_*不作为新入口的兼容别名。旧实验必须使用独立归档的精确历史源码读取／恢复；不更改旧产物、不新增commit白名单，也不因合同不匹配自动重做旧实验。新实验采用新源码重新prepare。不能把“保留冻结数字”误解为任意旧协议均可由新源码恢复。

检查覆盖配置派生、CLI组合、直接／嵌套工具schema、领域执行、持久字段、检索和报告，以及RL摘要off模板。当前本机没有Torch与GPU，使用轻量真实函数和受控接口验证；实际vLLM扩展加载、A800上256K生成、长样本训练及完整检测实验尚未运行。

## 14. 普通Agent的vLLM后端

本地源码已接入项目管理的单卡/TP多卡服务及独立共享服务客户端。普通Agent直接调用vLLM的OpenAI兼容HTTP接口，不经过ms-swift训练scheduler。RL原有rollout服务继续由其学习入口管理。本轮未在服务器运行修改后的项目入口，具体操作见[三卡双实验](development.md#三卡双实验与共享filter-agent)。

| 配置／参数 | 实际消费与范围 |
|---|---|
| `policy.backend` | 固定为`vllm`，模型工厂在装配时消费；不再提供后端选择参数 |
| `--llm-gpu N [M ...]` | 自管模型必填；数量等于`tensor_parallel_size`，顺序决定TP内部编号，协调进程GPU范围为空 |
| `policy.vllm.tensor_parallel_size` | 真实传给vLLM的TP分片数；与执行卡数量在启动时核对 |
| `policy.vllm.service_url`、`served_model_name` | 指定本机独立服务地址和模型名；客户端不启动/关闭服务，启动时读取一次模型名与容量 |
| `serve-model --role filter-agent --filter-agent-gpu N` | 从已准备配置独立启动共享服务；两个调查分别记录请求和使用量，服务设置`max_num_seqs=2`允许两条请求并发 |
| `--detector-gpu M` | 原生检测器单独使用；不回退到LLM卡 |
| `policy.vllm.gpu_memory_utilization` | 默认0.8，只作用于LLM卡；同卡检测器必须另留实际显存余量，不保证可放下256K |
| `max_num_seqs` | 默认1，调查与摘要顺序调用；不并发执行单个调查的决策 |
| `max_num_batched_tokens` | 默认8192，官方分块预填充的调度额度，不改变256K总容量 |
| `enable_prefix_caching`、`mamba_cache_mode` | 默认true／align；关闭前缀缓存时命令派生为none；使用引擎自身状态对齐逻辑 |
| `enable_chunked_prefill`、`enforce_eager` | 默认true／false；后者为true时禁用CUDA Graph以诊断图捕获问题，不自动切换 |
| `reasoning_parser` | 默认qwen3；0.19.1源码明确处理Qwen3／3.5。其他模型须配置与其匹配的官方parser |
| `startup_timeout_seconds`、`progress_interval_seconds` | 默认1800／15秒，仅启动时等待并显示进度；服务详细输出写入logs/vllm.log |
| `request_timeout_seconds` | 默认1800秒，为流式socket无数据等待上限，不是累计生成时限 |
| `shutdown_timeout_seconds` | 默认15秒；先终止本次服务进程组，超时再强制清理，不终止其他实验的服务 |

服务参数默认值仅在`configs/models.yaml`维护。容量取同一ContextBuilder实际解析值，模型配置和分词器仅从本地路径读取；服务同样使用本地路径并设置Hub离线模式，不依赖学校服务器访问境外模型站。可选adapter以官方LoRA服务参数加载，不在协调进程加载基础权重；实际模型的LoRA内核支持仍需GPU验证。轨迹采集使用相同工厂，本地轨迹生成使用同一vLLM工厂；SFT参数训练仍由ms-swift执行，RL生成使用框架的vLLM引擎。

请求传递固定messages与独立tools，调查使用原生工具调用且不强制正文JSON。模板选项由同一个适配模块维护，调查沿用冻结thinking，摘要单次off。服务generation_config使用vllm默认来源，项目显式发送temperature、输出额度、seed与模板选项；不同后端的默认采样细节不保证等价。流式reasoning／reasoning_content统一保存为响应reasoning_content；tool_calls经统一适配还原action并进入原决策校验。只记录服务实际返回的token用量，思考时间按流式片段到达计，不声称是精确GPU内核耗时。

断流、服务错误默认不重采样；仅vLLM HTTP 500与Harmony消息头解析失败做有界重采样，首次尝试使用实验seed 42，第n次重试使用42+n，重试上限复用`defaults.api.retry_limit`。调查检查点保存下次请求序号；服务KV缓存不保存，恢复后重新建立。该机制保持请求种子序列，不承诺跨后端、跨vLLM版本、不同kernel或重新建立缓存后的输出逐token一致。模型路径、后端版本、服务参数和生成参数进入policy_ref；端口、PID、日志位置和物理GPU不作为模型身份。旧Transformers采样状态不能由vLLM恢复。

本地验证采用真实HTTP模拟服务和真实SSE解析／响应解析代码，覆盖启动环境、摘要参数、请求序号、模型／adapter选择、断流、启动失败和进程组清理；它不加载vLLM引擎，不等同于GPU推理验证。服务器尚未安装／升级依赖、启动服务或写入任何内容。

参考：[vLLM0.19.1服务参数](https://docs.vllm.ai/en/v0.19.1/cli/serve/)、[固定版本Qwen推理parser](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/reasoning/qwen3_reasoning_parser.py)、[Qwen3.5-27B官方recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-27B)。recipe当前默认硬件为H200，不能把该页面配置视为A800实测结果，也不照搬其升级最新版或开放全部GPU的示例。

### 工作集超长与断点续读

主 Agent 先用实际消息和工具定义计数，缩小展示页。单页里的字段仍超出装入目标时，把模型可见的 JSON 值冻结，返回可执行的 `read_detail` 调用。该入口适用于当前案件、任务、历史参数、工具反馈和观察正文。冻结值随展示回执提交并进入检查点。字段恢复不依赖查询时的当前焦点。

`fragment_ref` 定位一次不可变展示，`path` 是对象键或从 0 开始的数组下标组成的数组。每次返回所选值的 JSON 文本切片、字符区间 `[start,end_exclusive)`、总字符数和 `next_read`。复制下一次调用即可继续，拼接完成后再解析 JSON。切换 path 后偏移从 0 开始。只读路径或片段可以用于核对细节。对原始证据，程序在完整展示记录数组或其中一张完整卡片后登记其实际成员，展示定位符本身不产生证据引用资格。

历史摘要根据本批动作涉及的记录 ID 取当前状态，逐项按完整摘要请求容量装入。超长单动作以连续 JSON 文本片段进入多次摘要，累计摘要带下一字符位置，最后一段通过才推进已覆盖决策数。固定系统消息、工具定义及最小续读信封仍要求服务具备相应的最小上下文容量。

## 2026-12-06 上传前补充：MAGIC 运行配置

用户授权使用 MAGIC 替换 OCR_APT 跑第 1–12 窗。核对发现 configs/execution.yaml 的 detector_inference.devices 缺少 magic；prepare_agent_environment 对 native 后端直接读取 runtime["devices"][detector_id]，即使传入 --detector-gpu 也只覆盖已有键，不能补齐缺项。本地补入 magic: cuda:6，与既有显式 --detector-gpu 覆盖路径一致；不改训练参数、模型或推理算法。前文 14 文件为上下文方案完成时的计数，加入此配置后为 15 文件。

跨窗口未决假设保留原始来源、可取得的下一项证据以及 ready/waiting 和唤醒条件。新窗事件只触发重新调查，不自动确认为恶意；可回查的历史缺口继续 ready，真正依赖未来的观察才 waiting。后续静默不替代历史因果验证。已交付的原始消息通过 delivery_sources 回读，可与新窗证据共同提交复核。pending_alert_reviews 的工作视图只显示稳定 review_id、状态、案件和原文读取入口，完整提案一次冻结后续读，避免正文去重后反复作为变更重新发送。

## 调查覆盖、处置复核与窗口交接（2026-12-08）

本节取代此前“缺口等同未完成任务”“按关系穷尽所有邻居”的拟议方案。实现基础仍是既有原生工具循环、隔离事务预演和实际交付索引，不新增编排框架。研究借鉴：LongHorizon-Harness §2 的外置状态、FGSE §4 的作用域与反例、DoG §3 的依据区分、AIDA §V 的独立证据审查；本实现不声称复现这些论文的完整机制或效果。

- 程序只消费成功交付回执，复用分页和来源索引，记录查询范围、mini处理、展示覆盖及组合目录；覆盖不足不自动等于恶意或必须查完。
- 每次正式良性结案必须独立处置复核；切窗检查本轮有调查状态变化、没有有效告警且没有 ready/waiting 任务的未关闭案件，不依赖良性标签或主模型主动创建任务。义务不依赖任务存在。
- 复核必须提供实际交付来源、可能改变结论的判别问题及当前工具支持的动作；只讨论材料能力外的问题不能生成强制查询。复核可允许案件继续开放，不强制判为良性或恶意。
- 当前可执行的开放动作义务阻止切窗和良性结案。动作完成指精确指定的有界工具动作成功交付（不是“整组所有行为查清”）；mini中断不算完成。指定动作只解除程序执行义务，证据充分性在下一次处置复核判断。需要全部分组时应明确请求其后续动作，不把一个 read 隐式扩大为穷尽查询。
- 主模型从第一次起即可显式 inconclusive 收口，给出原因和来源；该案件义务延期而非删除，当前 ready/waiting 任务仍须按原合同完成或明确取消。等待未来数据则保留开放案件和 waiting 任务，允许推进。
- 延期义务全局可见并提供 reopen 入口；不要求每窗口重新调查所有历史案件。显式 reopen 时恢复其未决义务。旧范围查空不覆盖未来时间，不设置恶意/良性永久标签。
- 相同结论、证据交付和义务状态复用复核结果；失败的网络/生成请求不缓存为裁决。沿用现有复核开关、重试次数、主模型预算来源，不新增次数或阈值。no_reviewer_agent 关闭处置复核及其阻断，覆盖和既有任务机制仍独立工作。
- 切窗先预演 updates，再复核预演后的状态，通过后才提交更新与推进。拒绝时普通更新不提交，独立复核记录和义务单独持久保存；空 updates 同样经过门控。
- obligations 按 obligation_id 纳入 window_tool_history_v2 的 snapshot/upsert/remove；工作视图移除不删除持久历史。压缩保留义务入口，恢复从账本重建，训练重放消费同一状态协议；处置审查使用独立 span，不冒充主调查决策。

官方来源：https://arxiv.org/html/2608.01964v1 、https://arxiv.org/html/2611.14326v1 、https://arxiv.org/html/2612.03206v1 、https://arxiv.org/html/2610.10608v1 。这些原文支持机制取舍，不证明本项目的固定溯源规则或检测增益。

已确认的补充语义：良性排除义务建立后出现通过告警复核的有效告警，切窗（或再次良性结案）可重审原义务。账本保存具体告警版本的复核凭据；仅有 active 状态不构成凭据。复核必须在 release_obligations 中明确列出不再影响结论的义务、理由和已展示来源，状态保存为 waived，区别于实际执行后的 resolved。仍有必要的义务继续保留；同一已复核告警不反复触发重审，纯摘要修改沿用原参与节点批准身份。独立发布有效告警不额外经过这道处置门控，旧义务在下次切窗检查；混合提交仍保持原子性，失败不能把尚未提交告警支持的豁免写入真实状态。

## 2026-12-08：旧工具正文清理与双保留范围

依据35B r10截至第177次调查的完整请求和已落盘压缩记录，窗口1–18共30次摘要，其中7组摘要之间只隔一次调查决策。根因不能归结为摘要文本太长：大块检测器候选页继续占据原生消息历史；首次装页按估算后只检查硬上限，接近硬上限的页立即触发软压缩；触发又使用分片前大小，并且软路径允许没有新历史时重复压旧摘要。

用户确认普通工作区 `keep_recent_decisions=5`，真正摘要后保护 `keep_recent_decisions_after_compact=1`；两者属于不同阶段，分别配置。窗口边界继续通过既有交接机制保存历史，不能把未摘要的窗口原文静默丢弃。其余阈值和预算比例不变。

超过普通保护范围、已经交付的成功工具正文在模型工作消息里改为范围、数量、分页/选择进度和精确read_detail入口。原始 queries/public_messages、来源交付定位、trace、复核取证与摘要原文输入保持不变；显式retain_material及最新结果仍保留。完全相同的记录正文在同一请求中只保留一份，保留原生call/result配对，不合并不同范围、成员页或不同行为。清理/去重结果缓存到本窗口派生视图，每段历史只在跨出保护范围时解析一次。

软压缩只按最终实际请求触发；没有新可压历史则不重复处理旧摘要，同一步已发生硬压缩后不再额外软压一次。首次展示按既有input_fill_ratio回调页大小，避免把当前页装到硬上限再压历史；未展示部分继续使用已有精确回读/续页，不重新运行mini。若最小页和保留工作集仍达到阈值，正常调用摘要释放真实历史，不能承诺所有大页之间都绝不需要摘要。

官方依据：Anthropic《Effective context engineering for AI agents》（2025-09-29）Compaction/Structured note-taking，https://www.anthropic.com/research/effective-context-engineering-for-ai-agents ，明确提出清理旧工具正文与按需回读。OpenAI Agents SDK 主分支（本次读取于2026-12-08）memory/openai_responses_compaction_session.py 的 select_compaction_candidate_items/_run_compaction_locked 将候选选择、触发和原子后缀替换分开，并保持工具组完整；本项目沿用这些边界，不接入其仅限Responses API的压缩端点，不照搬其计数阈值。
