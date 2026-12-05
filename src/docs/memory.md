# Memory 与 Context

当前调查行为恢复为 35B `26120302` 对应的 `382748d`。保留的例外仅为当前四个 detector（velox、orthrus、nodlink、magic）、各类型从 1 开始的连续编号、增量 Alert 修改、mini-agent 英文澄清模板，以及取消最终 report 的一句输出说明。实验目录、Alert 版本写盘、计时与独立评估使用最新版；取消调查续跑检查点。 此后经确认增加上下文装配复用和估算选页；固定页消息语义及摘要触发公式保留，具体边界见 memory.md。

更新日期：2026-12-02。本文规定当前统一设计及对应本地实现。总体流程见 [总体设计](architecture.md)，动作合同见 [工具设计](tools.md)。

## tool_route与活动材料边界

新增设计见[tool_route方案](tool-route-plan.md)。mini-agent只选择原文，不提交案件状态；主Agent实际收到的原文才登记为其已展示内容，不能将mini-agent阅读的全部候选当作主Agent已读。完整工具结果、触发命中和筛选进度保存在可定位的来源中，不作为案件/任务的巨大常驻正文。

context保留最新有界反馈及本轮必要材料；旧正文退出后仍能直接回读。正式笔记保存主Agent提交的发现、反证、限制和来源，任务保存未解决问题。历史改为一份累计摘要：旧摘要与新历史共同压缩，成功后替换活动摘要；不能继续追加多段摘要或只靠压动作历史处理巨大状态字段。update_investigation的retain_material/release_material管理已展示页，未建案时按原文入口回读。

新实验默认不限制单案件和整次运行的活动订阅数量（`memory.trigger_limits.per_case`、`per_run` 均为 `null`），不会因34个告警实体超过原32条上限而拒绝记忆更新。恢复已有实验仍使用该实验冻结配置中的原值。

## 持久记忆与工作上下文

Memory 保存案件、笔记、任务、告警、证据引用、查询覆盖和续页位置；原始记录按稳定 ID 取回。Context 只选择下一次调用所需的工作集，摘要记录历史调查交接，不替代原始证据或正式记忆。当前案件状态以 Memory 为准，摘要中的过去结论不能覆盖后来修订。

案件焦点与任务就绪状态分别维护。当前案件未关闭时，任务进入 waiting 不清除案件焦点；current_task 可以为空。Agent 可以继续维护该案件、选择其他案件或推进窗口。等待任务只由已有唤醒机制恢复 ready，不能因为读取案件而自动唤醒。任务目录提供其他问题供 Agent 选择，不自动切换案件。

案件不维护未被调度消费的 priority 字段。订阅的 version 从 1 开始并随状态转换递增，表示记录修订次数，不是可调超参数；堆整理倍率和余量属于内部性能策略，由 `defaults.memory.trigger_limits` 配置，不向模型暴露为工具参数。没有记忆操作时不调用或记录空事务，纯读取决策的有效性从已保存的执行决策恢复，不依赖事务事件是否存在。

## 案件、告警与报告编号

Case、Alert、Note、Task 分别使用 CASE-000001、ALERT-000001、NOTE-000001、TASK-000001 起的连续六位编号；失败事务回滚不占号。

Alert 更新提供 alert_id 及发生变化的 summary、add_nodes、edit_nodes、remove_nodes；未修改的节点自动保留。add/edit 节点提供 node_uuid、reason、sources，remove 节点提供 node_uuid 和 reason。撤回提供 alert_id 和 reason。Case 恶意结案需要本案 active Alert，未完成任务须先完成或取消。恢复历史案件焦点和状态变化，不保留跨案 supporting_alert_ids 或独立 read_memory.alert 接口。

历史 report_number 仍由原调查逻辑保存在 Case 并进入上下文，作为旧行为的一部分；它不代表数据集 campaign_id，不再渲染 Attack N 报告。

## 正常决策输入：固定顺序与格式

消息始终是 system 加 user。system 使用 `prompts/system.txt`，放任务目标、证据原则和单次原生工具调用协议。user 是一个按下表顺序序列化的对象；工具参数只在 tools 中定义一次，system 不重复完整工具 schema。首次线索入口、普通调查和必须提交的工具集合由现有运行控制过滤；展示的工具包含完整 schema，不存在额外的按需展开工具调用。稳定定义在前，变化频繁的工作状态在后。

消息字段按 role、content 排列；格式转换唯一入口是 `agent/model_adapter.py`。Context 只组织调查内容，模型官方模板负责编码；API、本地生成及训练样本转换复用同一适配模块。供应商 reasoning_content 与正式 content 分别保存，调查不再生成独立动作摘要；思考、工具调用与历史摘要分别保存。

| 顺序 / 字段 | 内容格式与用途 |
|---|---|
| 独立 tools | 工具对象数组；每项为 name、description、parameters。由注册表提供本阶段可用合同，用于选择并填写动作 |
| 1. environment | 对象；时间语义、可见数据的字段说明、OS、detector 能力目录。解释证据，不含数据集名称和标签 |
| 2. scope | 对象；当前 window、visible_until_exclusive、窗口动作余量和提交要求。明确本次调查边界 |
| 3. investigation | 对象；固定为 focus_case、current_task、notes、alerts、related_cases、open_questions，具体格式见下表 |
| 4. history | 对象；依次为 summaries、recent_decisions。摘要按范围顺序排列；完整决策按执行顺序排列 |
| 5. observation | 对象；本次最新反馈，包括动作、status、feedback、payload、page。原始记录正文统一放在 payload 中，供下一动作解释与纠错 |

固定位置不等于全量填充。无焦点或任务使用 null，无记录使用空数组；同一类内容不因调用工具不同而换位置。分页信息随所属内容保存，不另建重复的“补充上下文”。序列化器必须保留展示顺序，不能用按键名排序的序列化改变上述布局；存储身份计算与模型输入展示分别处理。

investigation 内部顺序与用途固定如下，空列表保留其位置：

| 字段 | 内容与消费环节 |
|---|---|
| focus_case | 当前案件 ID、已有 report_number、问题、状态与来源引用；确定调查对象和默认写入归属，无焦点为 null |
| current_task | 选中 ready 任务的问题、依据及实际唤醒原因，无任务为 null |
| notes | 当前问题相关发现、假设与反证，用于判断下一步；不全量加载案件笔记 |
| alerts | 焦点案件及本轮相关活动涉及的告警简要投影：alert_id、case_id、status、summary、相关节点与证据引用。节点仅展示子集时明确是投影，不能据此替换完整告警 |
| related_cases | 按 case_id 合并的相关案件入口：已有 report_number、问题、状态、共享实体、关联原因及新活动时间范围和记录引用；原因区分实体重叠、告警活动命中、已保存案件关联。用于选择需读取的旧案，不表示已判定同一攻击 |
| open_questions | 有限的未完成任务目录及等待/唤醒信息；选择后读取任务依据，不重复 current_task |

本轮已展示的焦点案件在focus_case中保留简短活动入口，related_cases不重复其正文；旧焦点已关闭且本轮未展示时，其有效告警提醒仍须进入related_cases。提醒只带可定位的新事件引用，不把未读取的原始事件当作已读证据；Agent 用现有取证工具读取，正文进入 observation.payload。读取旧案和告警详情同样进入 observation.payload，累计历史摘要只放 history.summaries，并先显示范围。目录超额沿用工作集预算和分页，不把被省略理解为不存在。

按需与分层遵循以下规则：

- 全局原则、当前边界和可用动作始终可见。
- 焦点案件仅展示当前问题所需的笔记、任务和引用；其他案件通过有限目录与 read_memory 读取。
- read_memory、read_records 和取证工具新读取的内容都进入 observation.payload；下一轮成为正式记忆投影或历史，不额外建立“检索上下文”区。
- history.summaries 只含一份累计摘要，合并旧交接与新增历史；不按当前焦点过滤掉其他案件的未决交接，范围元数据用于定位原记录。
- 同一记录正文在同一输入只出现一次，其他位置保留 ID。必要的最新反馈优先展示；超大结果分页并明确未读范围，不能把未展示解释成不存在。

## 持续订阅与历史实体关联

告警有效性、案件调查状态和近期活动分别解释，不新增由静默窗口推断的“攻击结束”状态。active 告警的实体订阅跨窗口保持有效；等待任务订阅是一次性的，命中后转 ready。告警撤回或节点移除时同步取消相应订阅，结案不取消有效告警订阅。

复用已有新窗口匹配流程，每个实体每窗聚合一次活动，保留涉及的案件/告警 ID、事件范围和引用；同一窗口内多次决策不重复匹配。同进程记录已处理窗口，不保存中断续跑检查点。命中只生成复查线索，不修改案件状态、焦点或恶意判断；只有任务自身条件命中才唤醒该任务。安静窗口不生成重复提醒，也不能据此宣称攻击已结束。

Memory 在相关记忆提交时增量维护实体到案件的关联，来源为种子实体、由实际证据支持的后续案件实体和告警节点，覆盖已关闭案件；不将任意邻居或未证实假设自动纳入确认关联。当前读取结果和告警活动命中查询同一索引，生成 related_cases。撤回或修订后更新关联依据；历史记录仍可读取，但不冒充当前有效结论。不新增逐窗遍历全部历史案件或全图的检查。

实体匹配使用原始 UUID；同名、同路径或同地址只能通过正常检索与证据比较建立关系，不能自动等同。实体重叠不是攻击归属。Agent 读取新旧依据后决定延续原案、建立关联新案、记录正常解释或保持关系未决；判别依据和未决问题存入 notes/tasks，摘要保留其时间范围与修订，不能把不同案件压成单一攻击故事。

## 记忆检索与增量索引

read_memory 搜索案件、笔记、任务、告警和已经进入 Memory 的证据/异常卡，包括可检索的已关闭案件；它不搜索尚未查询的全部 detector 评分，也不接触标签。已知案件或任务 ID 直接读取；记录 ID 直接定位；实体 UUID 复用实体到案件/记录索引；自由文本使用成熟全文检索能力，不自行每次序列化全库重建 BM25。案件与时间条件参与查询过滤，之后按相关性取有限命中。事件记录按事件范围、调查记录按更新时间解释时间过滤，返回类型与范围，避免两种时间混淆。

实现采用 SQLite FTS5 查询与片段提取，并复用冻结分页候选。Memory 新记录接收、记忆事务提交时只更新变化内容的全文索引；撤回或修订同步反映当前状态，索引为可重建派生数据，不另复制领域状态。事务回滚沿用原有索引重建，不新增每轮查询检查。实体关联与全文搜索共用记录身份及来源，不维护重复 UUID 映射。

搜索返回记录 ID、类型、归属、范围与相关片段；片段是定位信息，引用证据前读取原记录。结果正文统一进入 observation.payload，随后按工作集规则进入 investigation；不新增 context 分区。续页复用已有冻结候选结果，保留原范围，不重复分词、排名或随记忆变化漂移。检索页大小沿用已有 tool_limits 与 context 限额，不再设置含义相同的第二份配置。

## 完整历史保留数

在 `configs/agent.yaml` 的 `defaults.context.compaction` 中唯一维护 `keep_recent_decisions`，默认 1。该配置允许非负整数；实验覆盖值写入最终配置，不在代码中维护第二份默认值。

该值表示压缩时保护的最近完整决策数，默认保护最近一条动作及其实际反馈；设为 0 才允许全部已完成决策成为摘要候选。它不是每轮强制摘要开关，也不是工作记忆保留数量。压缩尚未触发时，未摘要历史可以继续进入 recent_decisions。恢复旧实验继续使用其冻结配置，不回写新默认值。

observation 中供下一步处理的最新结果或错误反馈始终独立保留，即使 keep_recent_decisions 为 0 也不能删除。保留完整历史时，最新反馈正文仍只展示一次，历史条目指向 observation，不复制同一页。

## APT 摘要格式

每个已接受摘要的展示结构固定为 `scope` 在前、`summary` 在后。scope 由程序从本批历史生成，包含起止决策 ID、涉及案件 ID、事件时间范围和可见截止时间；时间范围不代表期间事件均已查询。查询覆盖以执行记录中的实际范围为准。

模型只输出 `{"summary":"..."}`，不新增结构字段。summary 字符串内按下表顺序组织有标题的短段落，无有用内容的段落省略；只有继续调查所需信息全部已由提供的正式记忆保存时，才允许空字符串。目标是交接调查问题、证据与判断、执行边界和续接位置，不是逐动作复述。

| 段落 | 必须保留的有用信息 |
|---|---|
| Focus | 本批调查问题、线索及目标判断；涉及的已有案件和实体；实际约束与方向调整，不重复一般任务宣言 |
| Evidence | 决定性的进程、文件、网络交互及受支持的时序或因果片段；实体角色、原记录引用、反证和有明确覆盖范围的阴性结果 |
| Assessment | 竞争解释、各自支持与削弱依据、判断修订及放弃原因；区分正常、可疑和有证据支持的恶意参与 |
| Work and coverage | 实际完成的查询、范围、完整性与未读部分；错误原因及是否确实修复。模型提议不算执行，失败与未读不算阴性证据 |
| Committed decisions | 反馈确认的案件、笔记、任务、关联和告警变更，以及尚未由正式记忆保存的依据或限制；区分提议、拒绝和已提交更新 |
| Open questions | 未决分支、缺失证据、等待原因和已提供的唤醒条件；区分当前可查与依赖未来事件的工作 |
| Continuation | 本批结束时最后确认的进度、被中断或待执行动作、下一项有依据的检查及前提；已有计划与摘要建议分开，不重新激活正式状态已完成的工作 |

保留优先级是判断修订和反证、决定性证据与定位、未决风险、不完整覆盖和续接条件。仅合并对象、时段、过滤条件、页和结果均相同的读取；保留影响续查的失败原因与已验证的恢复。区分原始候选为空、筛选后为空、部分读取、未查与失败，未决项须有明确的结束、取消或取代依据才能移出待办；省略流水叙述、完整已存记录和冗长实体清单。retained_memory 是有界投影，只对已提供字段表示当前权威状态，缺少某项不代表它不存在或已经解决。旧摘要只作其范围内背景，不作为新增独立证据。完整规则与格式纠正提示唯一维护在 `prompts/history_compaction.txt`。

精确查询状态、分页与覆盖信息沿用实际执行记录及引用，不让模型生成新的游标或改写执行状态。摘要是导航和交接；引用证据、更新案件与提交告警仍使用实际读过的原记录。

## 摘要调用输入：专用上下文

摘要调用使用 `prompts/history_compaction.txt`，不使用正常决策 system，不提供工具目录或动作 schema。user 对象固定为以下顺序：

| 顺序 / 字段 | 内容与调用用途 |
|---|---|
| 1. scope | 本批起止决策、涉及案件、事件时间与可见边界；模型先了解整理范围 |
| 2. retained_memory | 本批相关的已有发现、假设、任务与告警简要状态，用于避免重复或覆盖当前结论 |
| 3. relevant_summaries | 提供上一份累计摘要及范围，与新历史合成一份更新摘要，不按当前焦点丢掉其他案件的未决交接 |
| 4. actions | 连续历史批次，按执行顺序；每项包含动作与解释、实际状态与反馈、必要的已展示证据内容、引用、覆盖和续页信息 |

只读取这批历史涉及的已保存结果并复用既有展示范围，不补入模型未见的未来数据。只有 ID、没有正文的证据不能要求模型还原事实；预算不足时减小完整决策批次，不凭空补证据。相关记忆先限额，再用剩余预算容纳 actions。摘要输入不直接调用普通决策 build() 后删几个字段。

摘要按连续决策段保存，原历史不删除。重用已接受摘要，不每轮重新摘要全部历史；若确需合并，依据原记录与结构化事实，不只反复改写旧摘要。提示词只提供规则和输出结构，不使用数据集日期、实体、路径、攻击过程或实验日志作为示例，不增加无实际消费方的字段。

## 预算、触发与失败处理

新实验主Agent总容量默认262144 token，mini-agent独立默认131072 token，安全余量1024。设A为总容量减安全余量；普通调查输出占A的20%，摘要输出占A的5%，其余分别作为对应输入预算。实际模型容量仍是上限。thinking属于本轮输出，不作为上一轮历史加入下一轮输入。

| 配置／规则 | 当前值与实际消费者 |
|---|---|
| context.output_ratio | 0.20；调查输出52224，输入208896 |
| compaction.output_ratio | 0.05；摘要输出13056，输入248064，包含摘要提示词和模板包装 |
| trigger_ratio／target_ratio | 0.8／0.4；按调查实际输入预算触发，主Agent默认目标约83558 token |
| summary_target_ratio／summary_limit_ratio | 0.8／0.9；正文目标略低于正文硬限制，显式缩小硬限制时同步缩小提示目标 |
| retry_limit | 4；总共5次调用：首次＋纠正重试4次 |
| keep_recent_decisions | 1；近期动作免于摘要的条数。超长参数、结果和错误可通过冻结定位符回读 |
| batch_shrink_factor | 2；真实摘要输入装不下时先按完整动作缩小批次，单个动作仍过长则分段累计摘要 |

工作区每轮整理，不等待80%才消除重复展示。LLM摘要只在输入触发或硬超限时按需调用，不在每个窗口末强制执行。接受后重建输入并报告实际前后长度；没有新历史但累计摘要过大时可重压旧摘要。不为达到40%目标删除必需状态，也不反复处理已经覆盖的同一批动作。

格式错误返回正确JSON结构；长度过大时把摘要prompt、最后一次摘要、明确长度要求交给同一模型再压缩。最后一次满足正文硬限制且JSON完整才提交；仍不可用则保留原始历史，重新按调查输入容量决定是否继续。API请求错误按请求错误处理，不把截断字符串当成可再压缩的合法摘要。摘要调用独立记录，thinking在Qwen中关闭，在GLM-5.3中使用low。

不再按额外摘要展示上限静默删除旧summary，也没有自动omit_history。必要输入仍超限时以context_budget停止并保留已完成 Trace 和 Alert 版本；显式no_action_history实验组才不展示操作历史和其派生摘要。旧字段input_ratio、max_context_tokens、context_ratio和failure_cooldown_decisions不属于新配置。

## 统一直接结论与独立消融

结案与完成任务统一直接提交结论和来源，无需先创建一条笔记：

```json
{"operation":"close","case_id":"CASE-...","outcome":"benign","conclusion":"Observed activity is consistent with routine maintenance.","sources":[{"record_id":"EV-..."}]}
```

```json
{"operation":"revise_task","case_id":"CASE-...","task_id":"TASK-...","state":"done","conclusion":"The queried interval contains no executable writes.","sources":[{"record_id":"EV-..."}]}
```

来源必须存在且已经展示；恶意结案仍需原始证据与有效告警。未完成任务仍须先完成或明确取消。结论及引用进入案件／任务版本记录、检索结果与最终案件产物，不存成一条隐式笔记。此合同对普通实验及消融一致。

| 独立开关 | 关闭什么 | 保留什么 |
|---|---|---|
| no_note_memory | 笔记写入与修改；新实验无笔记可回忆／检索 | 案件、任务、直接结论、证据与告警 |
| no_task_memory | 任务写入、读取、自动context投影 | 笔记、案件与告警 |
| no_memory_retrieval | 主动read_memory入口 | 有界自动视图、read_records和原始图查询 |
| no_event_wakeup | 新事件与事件时间驱动的自动复查 | 手动查询和任务更新；不自动完成等待任务 |
| no_case_context | 自动案件与相关案件context视图 | 案件身份、输出归属；主动检索独立控制 |
| no_alert_context | 自动历史告警context视图 | 告警发布、更新、撤回与预测账本 |
| no_context_deduplication | 正文去重及重复记忆命中复用 | 固定消息协议、字段转换与容量约束 |
| no_action_history | 操作历史及其摘要进入输入；不再发起服务于该历史视图的摘要 | 最新观察及正式调查记忆 |
| no_history_compaction | LLM历史摘要调用 | 原始操作历史，超限明确停止 |
| no_detector | 检测器线索工具和对应模型视图 | 原始溯源查询与调查记忆；不代表删除训练产物 |

重复传入--ablation按AND组合。没有no_case_links总开关，显式案件关联保持可用。组件集合在首次运行前冻结；各实验从空状态开始，不迁移旧调查状态，防止把full组状态带入无笔记等组。原始实验账本始终保留。

## 独立记账、缓存与学习

摘要拥有独立 summary_id 和调用类型，不调用正常决策编号分配，不消耗窗口动作数、工具次数或主决策总输入额度。分别记录实际输入、输出、缓存 token、耗时、失败和重试；总实验成本汇总所有调用，未知用量记为未知，不能填零。整次运行的累计 token 仅用于统计。

默认不设置必然耗尽的终身摘要次数；单次预算与有界重试控制开销。长时运行通过持久记忆与有界检索保持输入有界，不承诺任意小预算都足以调查。

`compaction.retry_limit` 只控制摘要回答的格式纠正，与 `defaults.api.retry_limit` 的网络重试独立。摘要批次缩减倍率和保留记忆占比也从 compaction 配置读取；它们不改变统一主 context 预算。

复用已加载策略模型串行执行摘要，不为摘要增加常驻权重；正常决策与摘要分别维护可复用前缀，避免互相覆盖。缓存命中按真实 token 前缀和后端用量测量；缓存节省计算，不减少 context 占用。

Trace 区分正常决策与摘要调用，summary_id 不冒用 step_index；同进程记忆保存已提交摘要。SFT/RL 不把摘要响应作为调查动作目标或动作概率，后续决策输入中的真实摘要保留。评价同时报告摘要成本、调用次数及可测的输入缩减：成功构建上下文后的主动压缩保存前后实际计数与差值；初始输入已溢出而没有完整前值时不伪造释放量。不以不溢出代替调查质量。

## 组件职责与身份隔离

`agent/context.py` 负责投影、顺序、预算和摘要输入；`agent/agent.py` 负责循环中的调用与结果提交；`agent/policy.py` 负责模型请求与缓存；`agent/trace.py` 负责实际执行记录。Memory 的 records、memory、retrieval、updates、triggers 分别负责记录类型、状态事务、读取与焦点、更新和唤醒。`learning/trajectories.py` 与 `learning/dataset.py` 消费真实轨迹，不建立另一套调查循环。

候选上下文构建不写记忆，交付后提交展示回执。Memory 通过工作集查询、按案读取和展示提交等行为供上下文使用，不要求调用方复制内部存储结构。不为本设计新增逐记录或逐窗口完整性扫描。

模型输入统一投影去除 dataset、partition、run_id、affected_host 等数据集身份字段，保留 OS 和实际调查需要的可见证据。标签不进入正常决策或摘要调用。

## 工作集、导航与进程状态的调用边界

工作集按当前任务关联。调用 'update_investigation'，提交 {"operation":"retain_material","members":[{"record_id":"EV-…","event_id":"…"}],"reason":"跨页核对时间"}。成员也可选 node_uuid 或 neighbor_uuid。用 {"operation":"release_material","members":[…]} 释放同一成员；来源仍可回读。

read_memory(operation=cases/case)只返回保留材料的计数及显式读取入口，不带工作集正文；全文索引使用相同案件投影。read_memory(operation=materials, case_id=...)按页读取保留内容，可用record_ids限定；该读取是主Agent明确请求，不让未选材料通过案件目录自动回流。

检测器导航不复制逐节点/事件关联清单，使用查询定位、记录ID和共享数量。默认context只放有界导航页，续页及历史导航由read_memory(operation=detector_queries)消费，源成员通过read_records回读。

唤醒信息携带实际window_start/window_end；旧任务或案件提醒保留原命中范围，后续安静窗口不能改写成当前命中。

完整决策结束后写出一次调用 Trace，Alert 变更单独保存版本；窗口计时在内存累计，窗口边界及收尾发布。保留同进程记忆、分页与筛选进度，不保存调查续跑检查点。

主 Agent 对最终完整请求精确计数，选页估算的软目标是输入预算的80%；低于硬上限直接接受，随后仍按原规则判断摘要。当前反馈、保护期内的操作记录、已保存笔记与来源各自独立。旧工具正文只通过明确保留的成员或显式查询重新进入上下文。摘要读取历史操作元数据和已保存状态。必要输入超过目标后仍可在硬上限内决策；超过硬上限时先分页、整理并尝试摘要，最小请求仍无法容纳时记录错误和已完成调用。

## 实验产物与独立评估

调查输出为 `predictions/agent/investigation/alert_history/<alert_id>/version-000001.json` 等完整版本，最高版本表示该 Alert 当前状态；收尾保存 `cases.json`。不生成 `report.md`、`alerts.json` 或单体 `investigation.json`。每次发布、修订或撤回均保存版本，原 Alert ID 与版本不由程序合并。

主、mini-agent 不保存调查恢复检查点；中断后从头调查。事务预演和失败回滚的内存 snapshot/restore、同进程分页、筛选进度和摘要继续保留。Trace 每个完成调用写一次，不随每条事件重写。

`results/agent/node_comparison.json` 比较各 Alert 首次正式发布版本节点并集与最终 active 节点并集，分别给出节点清单及 TP、FP、FN、Precision、Recall、F1。`per_attack.json` 保存官方攻击时间、首次正确检出及 Agent 工作 TTD；`window_timings.json` 分离 Agent 调查、前置准备与跨窗等待。缺失时间标记不可用，不使用数据窗口差替代。计时与标签只进入实验记录和独立评价，不注入模型上下文。

事件时间 TTD、调查工作 TTD、静态覆盖及各方法结果目录统一见[评估比较协议](comparisons.md#评估结果的含义与位置)。

非法 relation_types 在现有工具参数入口返回 INVALID_ARGUMENT，字段为 action.arguments.relation_types，并列出当前数据源允许的完整关系名称；不自动补 EVENT_ 前缀，不进入底层查询后再以 tool_error 终止。该修复是本次明确批准的历史行为例外。

## 上下文装配复用与快速选页（2026-12-05）

| 官方来源与固定版本 | 阅读的前后逻辑 | 本项目复用与限制 |
|---|---|---|
| [OpenAI Codex history.rs，443bf281](https://github.com/openai/codex/blob/443bf281ecd6191f515a00c9a6f4a9943b463c6a/codex-rs/core/src/context_manager/history.rs#L1290-L1388)；[context_window.rs](https://github.com/openai/codex/blob/443bf281ecd6191f515a00c9a6f4a9943b463c6a/codex-rs/core/src/session/context_window.rs) | update_token_info 保存用量覆盖位置，items_since_last_usage/estimated_tokens_since_last_usage 处理未覆盖尾部，get_total_token_usage 被窗口预算状态消费；重置边界与全量估算另有路径。 | 借鉴覆盖边界和新增尾部处理。项目每轮替换最新结果、重写案件视图，因此不直接套用上次服务端 token 数加新增消息的公式。 |
| [LangChain Deep Agents summarization.py，7053b25f](https://github.com/langchain-ai/deepagents/blob/7053b25f9e6caa3665de8b0b1b8d5f75b5da59ef/libs/deepagents/deepagents/middleware/summarization.py#L1642-L1748) | wrap_model_call 先恢复有效消息，计数一次供截断和摘要判断共用；内容修改后重计；随后调用模型，真实上下文溢出进入预算处理、摘要与重试。_apply_event_to_messages 用摘要边界加尾部恢复有效视图。 | 借鉴普通路径共享计数及有效视图复用；保留项目现有摘要、EV/ANOM 原文定位和失败处理，不复制其卸载文件、工具或新消息格式。 |
| [OpenCode compaction.ts，d2992c56](https://github.com/anomalyco/opencode/blob/d2992c5617a1420d0100799348198fba94bb9eb0/packages/core/src/session/compaction.ts#L1173-L1251) | estimatePrompt 找有效用量锚点并估算未计入尾部；hasMeasuredPrompt/measuredPrompt 限定供应商、模型与运行设置；估算用于压缩触发，真实溢出另走失败处理。 | 借鉴估算与真实容量确认分工；不直接搬入后台压缩或服务端原生压缩。 |
| [Hugging Face smolagents agents.py，628ee5c0](https://github.com/huggingface/smolagents/blob/628ee5c0cba8f778d2032a16a050d72d174b88ac/src/smolagents/agents.py#L760-L772) | write_memory_to_messages 从正式 memory.steps 逐条生成消息，调查与 planning 调用消费这些消息。 | 该实现仍遍历历史，不将其描述为零遍历方案；本次不接入或替换框架。 |

普通自动装配不再对不同 page_limit 二分重建、序列化并精确计数完整请求。ContextBuilder 先固定本轮工具集合和历史边界，执行一次轻量页估算；最大候选被选中时直接复用已装配候选，否则只重建选定页的材料，随后对最终候选格式化完整消息并调用官方 tokenizer/template 精确计数。页大小搜索上限不再包含 len(memory.queries)。估算不调用完整 formatter，不序列化完整历史，也不登记展示覆盖。

估算使用 defaults.context.estimate_bytes_per_token（默认 4.0），只指导页规模；factory 将其写入 model_context 并交给 Builder 实际消费。该字节启发式不是精确 token 数或安全上界，不作为资源用量上报。最终 serialized_token_count 与 before_fragment_tokens 仍来自精确计数。不要把分段 token 数相加当作官方完整模板的精确值。

用户确认：精确输入超过 80% 软目标、但低于硬上限时直接接受，包括自动选出的单成员页；主循环仍按原触发规则判断历史摘要，不为回到软目标追加试探。真实硬超限才减半页大小重试；最小页仍无法交付时沿用既有冻结字段、精确分片和 ContextBudgetExceeded/摘要处理。显式片段回读和超限处理仍可能多次精确计数，不承诺所有路径仅计数一次。

history_view 复用上次摘要边界之后、末条之前的已投影元数据和估算字节累计，只处理新追加记录；末条记录单独刷新，保留 record_display 更新的页信息与当前 latest observation 位置。跨窗口保留全部未压缩历史和 Open questions，不恢复仅保留同窗历史的逻辑。摘要覆盖位置改变、查询列表被事务恢复替换或缩短时重建派生视图；同边界的摘要重压使用最新摘要正文。原始 queries、Trace 和调查语义不变。

缓存属于 ContextBuilder 的派生运行状态，不加入 Memory.snapshot，不新增落盘文件或续跑检查点。历史记录的变化入口仍为 record_query、record_display、save_summary 与原有事务 restore；不逐条对旧记录重新比较或计算哈希来判断缓存是否有效。最终全局去重、模型字段投影、JSON 序列化与发送仍处理实际活跃输入一次；本次不宣称历史零遍历。

工具子集与模型声明按源 registry 身份和可用工具集合复用；集合变化时重新派生。已有输入、输出与记忆事务校验保留，原工具注册表已编译的合同直接复用，不在每次候选装配重复构造相同校验器。估算与失败候选只使用隔离预览；仅最终实际发送的上下文提交 memory/environment 展示回执。

当前 Case/Alert 规则、增量告警、节点语义、system/压缩 prompt、摘要阈值与总容量均不改变；只改变获批的页面选择方式和装配成本。SFT/RL 代码未修改，Trace 继续保存真实 messages/tools。此次不处理 ToolRoute 内 mini-agent 候选块合并反复计数的独立问题，也不改真实模型或服务器。
