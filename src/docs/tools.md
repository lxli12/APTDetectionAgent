# 工具设计

更新日期：2026-12-06。本文规定当前统一工具设计及对应本地实现。上下文排列与摘要规则统一见 [Memory 与 Context](memory.md)。

## tool_route与information_need新增合同

完整操作矩阵和协议见[tool_route方案](tool-route-plan.md)。本节描述本次新增合同，不表示旧实验已经使用。原工具名不变，按时间/条件读取事件、实体events/neighbors、检测器发现及实体搜索走mini-agent；精确event_ids、record_ids、定向分数、实体属性、正常比较、记忆和控制操作直接返回。语义路由不以context将满为触发条件。

`information_need`与其他参数一样在注册表唯一维护类型和英文description，推荐描述：`The investigation information needed from the candidate results. State the behaviors, relationships, context or counterexamples to retain. This guides relevance selection only; it does not expand the query scope or establish maliciousness. Required for a first semantic-selection request; omitted for direct reads and page_token-only continuation.` 文档中文含义是：说明本次调查要从候选结果中获得什么信息、保留哪些行为/关系/上下文/反例；不改变硬查询条件，不构成恶意判断。

按ID命中也有明确边界：node_uuid用于events/neighbors时只界定候选集合，仍需information_need进行内容选择；精确event_ids与record_ids表示明确回读，不接受information_need；检测器node_uuids定向分数不筛掉请求对象；属性搜索仍先执行原精确属性匹配，再在匹配结果中筛选，不变成全库自然语言搜索。续页只提交page_token，程序恢复原需求与边界。输出保留原始内容和来源，单独声明候选范围、mini-agent阅读范围、主Agent展示范围及原文回读入口。

## 唯一动作协议


工具由注册表唯一维护 name、description、parameters，按稳定顺序通过请求独立的 tools 字段提供。system 维护固定调查目标、证据原则、跨工具选择标准和输出结构；具体工具用法、参数及结果语义由 tools 维护，不复制完整参数合同。摘要调用没有工具目录，只返回 summary。

## System prompt 的报告要求

system prompt 要求 Agent 及时通过 manage_alert 提交有证据支持的节点 UUID、逐节点角色与来源，并维护事件范围、行为解释、关联案件和未决问题。只在 prose、笔记或摘要里提到实体不算检测提交；检测器异常分数也不直接构成恶意依据。首次告警不结束调查，后续在原案件内修订。

最终报告按 `# Attack N` 显示案件，编号由案件的 report_number 派生；身份与评价口径以 architecture.md 为准。模型不猜数据集 campaign_id，不自行重排报告编号，不每步重写完整报告。每步仍输出唯一原生工具调用，运行结束由报告渲染器读取已提交状态生成 Markdown，不新增 report 工具或第二种输出协议。context 分区由输入结构和 memory.md 定义，system 不重复布局及完整参数合同；示例只用格式占位，不使用数据集内容。

System 按 Goal and evidence、Investigation、Persistent changes、Working context、Output 组织。调查过程比较恶意解释与最强的合理正常解释，明确可区分的观察；复用假设，不要求每个事件创建一对笔记。只保存有持续价值的发现、反证、判断变化、覆盖缺口和未决工作，不复制证据正文。Working context 的历史/压缩/复核说明按实际组件开关生成，集合身份字段派生自唯一协议定义。具体查询参数和续页形式以工具 schema 为准。

## 展示、选择与执行

工具展示遵循环境实际可用性、消融与窗口阶段，不建立额外的工具发现调用或多层目录。

1. 窗口需要首次 detector 线索时，只允许 query_detector。
2. 普通调查阶段展示可用的调查、记忆和控制工具，模型自行选择；不根据等待任务隐藏记忆维护能力。
3. 关闭案件只更新案件状态，当前窗口和已有告警继续保留。窗口调查完成后，由模型显式调用 advance_time 推进；当前没有按动作总量强制切换为仅允许推进的阶段。其 updates 使用同一注册表中的记忆更新合同，不另维护一套参数定义。

这属于基于运行控制的阶段性展示，不是先给简要目录再展开 schema。普通调查步骤直接注入可用工具的完整参数合同，没有 describe_tools 或 discover_tools 入口。按需发生在案件、证据、定向查询和结果页的选择上。System 提供可反复切换的线索筛选、取证、判断修订、告警与持续调查指引，不新增硬编码 phase，也不按调查叙述强制隐藏工具。

每个工具说明统一交代用途、合法输入、结果含义及后续使用边界。完整工具名和参数由当前 tools 提供；通用输出仍是 一次原生工具调用。时间、分页和来源的格式有明确说明：时间范围为 UTC [start,end)，entities 属性读取只接受 operation 和 node_uuid，精确 event_ids 查询只提交 event_ids，续页只提交 page_token。条件约束和错误纠正以实际反馈为准，不通过提示词新增运行检查。

## Detector 与定向取证

四个 detector 按十五分钟事件时间窗推理；query_detector 读取已经发布的对应方法结果，不由 Agent 决定启动哪个模型。目录说明评分对象、能力和可查询范围。选择 detector 表示选择哪一路线索用于调查，各路评分保持原尺度，异常分数不等于恶意证据。下一窗口可在 Agent 调查当前窗口时预取，未发布结果不可查询。

query_detector 在同一接口内支持两种用途，不增加平行工具：

- 未提供实体条件时，按 detector_id、时间与可选 entity_types 查询异常线索，按该方法原评分排序。
- 已知实体时，增加 node_uuids 条件，在已发布评分中定位该实体相关结果，不翻全局排名。定向结果保留评分、阈值判定、评分对象与事件范围，包括可用的阈值以下评分；图/边级分数只能说明实体属于该评分对象，不能伪造为节点独立分数。不为此重新推理或创建虚假的异常卡。

定向结果区分“有评分但未异常”“已发布范围内无对应评分”“目标窗口尚未发布”，未发布不提前暴露。多个实体仍受输入与页预算约束，entity_types 与实体条件取交集；各 detector 分数不混合排名。首次窗口线索获取仍走当前窗发现查询，不能靠查询一个旧实体绕过该阶段要求。

底层先按方法、发布边界、时间和实体索引过滤，再排序与生成有限结果；实体类型过滤不先物化全部卡片。索引随窗口评分发布构建，续页复用冻结候选与游标。现有异常卡 record_id 保持唯一；定向评分返回可回溯原评分定位信息，不作为原始恶意证据，Agent 必须继续取证。

read_audit_events 在可见范围按事件与端点条件过滤后分页，不依赖逐页扫描整个窗口来找稀有行为。query_entity_events 定向读取实体及关联事件；read_records 取回已有证据正文；compare_normal_profile 使用可用的正常参考；search_observed_entities 搜索可见实体。查询范围、完整扫描与已展示页分别解释，未读页不支持排除攻击的结论。

## 案件、任务与记忆工具

结案（manage_case operation=close）直接要求outcome、conclusion和sources；完成任务（update_investigation operation=revise_task,state=done）直接要求conclusion和sources，不再接受conclusion_note_id或completion_note_id。来源格式为[{"record_id":"EV-..."}]，需已实际读取；案件与任务保存相同结论正文及引用，最终报告实际消费这些字段。无笔记组也使用同一合同。

新建笔记用 operation=note，只填内容、判断与来源；新建任务用 operation=task，只填问题及必要的状态、等待条件和已有来源。新建 schema 不提供 note_id/task_id；程序生成编号并通过记忆变更返回。修改笔记用 revise_note 选择已有笔记，仅填变化字段即可，例如只修改 status；text 不再必填，省略的正文和来源保持不变；修改当前任务用 revise_task，程序从当前案件推导任务 ID，只有选择其他任务时才提供已有 task_id。新建案件同样不提供 case_id。case_id 仍可用于选择已有案件，hypothesis_ids、sources 等表示已有来源，不能从文本自动猜测；同批新建的笔记不能立刻被另一更新引用。

manage_case 管案件生命周期；update_investigation 保存发现、假设、问题与关联；manage_alert 管节点级告警；read_memory 读取目录、案件、任务和搜索结果。当前状态持久化在 Memory，摘要仅用于历史交接。 read_memory 的案件读取与续页在已有结论时返回 conclusion 和 conclusion_sources；案件重开不删除原结论，因此 investigating 案件也可能带这两个字段。输出合同声明这些可选字段，不将它们误判为额外属性。

read_memory 保留目录、按案/任务读取与 search；search 接收 query，可按 case_id 和 time 缩小范围。精确 ID/UUID 定位优先于全文相关性，不要求模型把目标藏在长自然语言中；索引实现统一见 memory.md。read_records 取回证据/异常正文，read_memory 按案读取笔记和告警；新发布但未进入 Memory 的线索使用 query_detector，不误导模型用记忆搜索替代评分查询。返回命中已足以定位时直接读取，不机械遍历所有页。

案件焦点独立于任务是否 ready。唯一任务进入 waiting 时保留未关闭案件的焦点，允许继续维护该案件；读取另一个案件或任务可显式选择调查对象，不自动唤醒任务。

案件归属统一解析：显式 case_id、已有 note_id/task_id/alert_id 等目标的唯一归属、当前焦点。显式 ID 与目标归属必须一致；无法确定归属时才要求 case_id。不得猜测无焦点时应写入哪个案件。目录与全局搜索不强制案件归属，manage_case.open 由程序生成案件 ID。

advance_time.updates 只包含允许的记忆更新，不包含读取；与普通记忆动作共用解析与执行合同。它不创建案件，不引用同批尚未产生的新 ID；整个更新列表提交后才推进窗口。任务 waiting 不应导致同案件提交突然失去默认归属。没有变化时允许空 updates，不强迫模型重复写记忆。

## 新活动与新旧案件的处理

有效告警持续订阅其节点，等待任务按自身条件一次性唤醒。每窗聚合的告警活动与历史实体索引共同提供 related_cases 入口；提醒不会执行工具、自动重开旧案、合并案件或增加恶意节点。活动追踪与身份关联的存储规则统一见 memory.md。

在已释放数据和当前可用工具范围内，优先调查新线索和发生变化的观察，建立相关交互后，再按证据需要核对旧线索。新线索无需先归入当前案件才能调查。随后按以下关系选择现有工具：

1. 从 related_cases 获取案件 ID、共享实体和新事件引用，用 read_memory 读取相关案件，用取证工具读取新事件及所需旧证据。先比较事实，不把共享实体视为同一攻击。
2. 若原执行链或未完成行为继续发展，跟进原案并按实际新增证据更新告警；原案已关闭时，先显式调用 manage_case 的 reopen 操作。该操作只恢复调查状态，不撤回原结论，也不重新激活已完成任务。
3. 若证据支持新的攻击过程，使用 manage_case.open 开新案，再用 update_investigation.link 保存两案关系及证据，必要时为新案发布独立告警。同一实体可以在不同案件中以不同角色出现，各自必须有对应依据。
4. 若仅有实体重叠或时间间隔，保存关系未决的假设与具体问题；有正常解释则记录其依据，不扩充恶意节点。需要未来证据时创建有具体唤醒条件的等待任务。

reopen 是同一案件工具的操作，不新增另一套接口；读取关闭案件不等于重开。案件关联和告警更新仍使用原记录依据，不能引用摘要代替证据。时间间隔不单独决定新旧攻击，历史告警有效也不意味着其节点的全部后续行为均恶意。

manage_alert.publish 使用 summary 和完整初始 nodes；update 使用 alert_id 及变化的 summary、upsert_nodes、remove_nodes 中至少一项。upsert_nodes 的新节点需要 node_uuid/reason/sources，已有节点只写变化字段；sources 一旦提供就替换该节点的来源列表。remove_nodes 是含 node_uuid 和 reason 的数组，明确移除当前成员。未提及的节点不变，同批增补与移除不允许重叠；移除全部节点应使用 retract。后台合并后仍保存完整告警版本、预测节点和证据，并同步订阅与评价输入。模型不再为保留旧成员重写旧理由、来源及未变摘要。攻击停止活动不应撤回正确告警；撤回用于结论被推翻。

## 反馈与按需内容位置

工具反馈统一进入正常决策的 observation，依次组织动作、status、feedback、payload、page。payload 保存实际结果与记录引用；page 保存查询范围、已展示位置和可靠续页信息。错误反馈说明失败字段、执行与提交状态，以及可操作的修正方式；拒绝动作不伪装成执行成功或空结果。

续页传回上次返回的 page_token，复用冻结查询参数与可见边界，不扩大到后来窗口。读取记忆返回的正文与取证返回一样放在 observation.payload，不在上下文末尾追加第二套记忆区。后续工作集由 investigation 和 history 的固定位置承接，记录正文不重复。investigation 的 alerts 位于 notes 后，related_cases 位于 alerts 后、open_questions 前；提醒和相关案件在此呈现，新返回的证据正文进入 observation.payload，明确保留的已读页进入 investigation.materials，历史摘要仍只进入 history.summaries。

## 实现与评价边界

`environment/apt_env.py` 管执行与可见性；`environment/tools/interface.py` 管调用和反馈类型；`registry.py` 管合同、阶段可用性与分派；detector、graph、reference 实现对应工具，Memory 模块实现记忆操作。直接调用本地环境，不增加 RPC 工具服务器。

独立 detector 测试复用相同冻结窗口推理，不调用 LLM 或重新训练；评价位于 `evaluation/eval_det_base.py`。Agent 评价位于 `evaluation/eval_agent.py`，不重复生成 detector 专属产物。真实动作、拒绝及修复反馈保留供训练筛选与成本分析，非法动作不直接作为正确监督目标。数据集名称和测试标签不属于工具目录或摘要输入。

## 组件消融与反馈

直接调用与advance_time.updates嵌套更新使用同一有效schema。关闭笔记或任务后移除相应操作分支，执行层仍拒绝绕过schema的写入。关闭任务后read_memory不再提供tasks/task操作。重复--ablation组合多个关闭项，具体边界见[memory.md](memory.md)。

模型反馈统一为CATEGORY: 具体问题; 正确选项、范围、格式或下一步。格式、缺参数、非法参数、长度、输出限额、引用、不可用、时间和状态冲突分开分类；执行是否发生和记忆是否提交保留在结构化feedback中，不重复拼接长套话。空结果或部分覆盖属于数据反馈，不等同于错误。

触发器返回的edge/event编号用read_audit_events的event_ids读取，不传给read_records.record_ids。触发事件会登记为已观察，精确读取返回实体属性和事件正文；没有新增原始事件扫描。ANOM是检测器异常卡，EV是查询证据卡，CASE/NOTE/TASK/ALERT是调查状态记录；UUID和分页token都不是这类record_id。

## 决策拒绝与工具反馈

反馈统一为单行英文“错误类别: 具体原因，正确约束”，字段、操作与枚举值使用单引号。类别为`FORMAT_ERROR`、`LENGTH_LIMIT`、`INVALID_ARGUMENT`、`INVALID_REFERENCE`、`UNAVAILABLE`、`STATE_CONFLICT`、`RUNTIME_ERROR`；成功使用`OK`。字段位置单独保存在`feedback.field`，不从提示文字反推。

未通过校验的决策记录为`decision_rejection`，不产生工具调用编号；无可识别工具时`tool_name`为空。它计入模型决策统计，不计入工具调用统计。通过校验并进入工具执行才计一次调用，执行失败仍计入调用；`tool_executed`与`memory_committed`反映实际执行状态。拒绝反馈继续进入调查历史，轨迹读取与训练导出沿用同一结果视图。

## 工具调用传输

当前工具描述和参数schema保持唯一来源，适配层只添加OpenAI兼容接口的function包装。调查只接收一个原生工具调用并映射成内部action；不要求额外的动作摘要，也不新增工具参数。嵌套advance_time更新继续走原有子操作合同。正常结束但没有工具调用时返回 FORMAT_ERROR，提示本轮未执行动作，下一步需提交一次工具调用。文字中描述的动作不会执行。输出额度耗尽按 LENGTH_LIMIT 反馈，多调用及参数错误分别沿用数量或字段反馈。

GLM 网络暂时故障的重试由模型客户端负责，不计为新工具调用或新调查决策；单次逻辑请求最多尝试 30 次，成功取得响应后的格式或参数拒绝仍按原工具反馈与预算处理，不混入网络重试。

工作集按当前任务关联。调用 'update_investigation'，提交 {"operation":"retain_material","members":[{"record_id":"EV-…","event_id":"…"}],"reason":"跨页核对时间"}。成员也可选 node_uuid 或 neighbor_uuid。用 {"operation":"release_material","members":[…]} 释放同一成员；来源仍可回读。

## 调查用量与连续失败提醒

新实验不设置整次运行的决策次数、工具调用次数、累计输入token、累计工具输出字节、累计检索实体或事件数量上限，也不设置每窗口普通动作上限；用量继续统计。单次context容量及分页大小保持原职责，不作为累计停止条件。

`defaults.budgets.consecutive_rejection_reminder_interval` 默认为5。连续失败达到该次数后，模型输入的 `scope.loop_control.correction_reminder` 要求重新阅读所选工具的完整描述、JSON参数schema及最新feedback，修正请求或改用其他可用工具/动作。成功执行清零；新窗口清零。提醒持续到成功或窗口切换，不限制工具目录、不强制调用 'advance_time'，不自动推进窗口或因失败次数停止。

这次任务和循环控制合同更新使用检查点5.0；历史检查点及冻结配置不修改，旧实验使用其精确历史源码恢复。

## mini-agent候选页与部分筛选

启用mini-agent的语义筛选查询按mini-agent完整请求的实际输入token容量合并底层读取块，不设置候选页的固定条数上限。tool_limits对应的条数用于每次底层读取；只要合并后完整请求仍能容纳就继续读取。若下一整块无法容纳，保留当前候选页，下一块通过查询续页取得；首块过大时按完整候选拆批。按事件ID或节点ID精确读取、'read_records'回读沿用各自tool_limits；主Agent的交付页仍按自身context缩小。异常卡内部的成员分页和邻居示例事件数量不因此自动扩大。

查询续页token绑定原工具、原information_need、查询条件、时间范围及可见边界；续页不重新套用当前窗口或默认页大小。mini-agent每批接收明确的当前页范围和批内编号，无需凭对话记忆推断位置。

筛选中断时返回此前成功选择的原文，`selection_complete=false`，`reading_progress.processed`只计成功完成的候选；失败批次不计为已处理，空交付不表示没有相关信息。保存选择及进度到父检查点。`resume_selection`继续当前查询页且跳过成功批次，普通结果页的next_page_token也指向该恢复入口；`source_continuation`独立指向下一查询页，`raw_read`用于无筛选回读当前原始页。原查询失败仍是查询失败，不伪装成部分成功。

内部子模型请求失败、格式纠正耗尽或单个候选装不进context，都作为本次筛选中断反馈交回主Agent；不丢弃此前结果，也不因此结束实验。该反馈通过action_feedback生成，实验轨迹记录origin=tool_feedback，主Agent输入不增加origin字段。部分筛选带失败反馈时仍计入主循环连续失败提醒，避免因已交付部分材料而清空失败计数；模型语义澄清报告的合同另按确认方案实施。

### 从调查问题选择读取方式

| 已知信息 | 调用与交付 |
|---|---|
| 节点及待调查行为 | 'query_entity_events' 的 {"operation":"events"} 读取时间线，{"operation":"neighbors"} 读取按邻居汇总的关系、时间及示例事件 |
| 只知道节点，想查运行中已保存的原始证据 | 'read_records' 的 {"node_uuid":"A"} 搜索可见 EV 卡，包括未展开成员。加入 relation_types 或 time 后逐事件精确过滤。仅在显式提供 information_need 且启用 mini 时进行语义筛选。结果携带所属 EV，previously_displayed 列出此前已交付的成员 |
| 正在处理的任务 | 'read_memory' 的 {"operation":"task"} 返回当前就绪任务、相关笔记和来源定位；task_id 可指定其他任务 |
| 确切卡片或事件 | 'read_records' 的 record_ids 读取卡成员；'read_audit_events' 的 event_ids 精确读取原始事件 |

'update_investigation' 的 finding 沿用现有格式。检测器事实引用 ANOM，行为事实引用 EV。程序检查来源存在并已展示；受支持的恶意判断要求有 EV。'manage_alert' 还要求每个预测节点至少出现在一张所引 EV 的已展示成员中，其余引用可补充行为链背景。行为是否支持恶意结论由主 Agent 在 reason 中说明。

mini-agent 返回 {"status":"completed","selected_indices":[]} 表示可判断但无匹配。另一种结果为 {"status":"needs_clarification","issue":"Requirement excerpt: …; Current material: …; Specific obstacle: …"}。程序核实第一段来自原需求，并校验格式；后两段是供主 Agent 对照原文复核的判断。合法澄清直接交主 Agent。非法格式、越界、重复下标和实际输出截断先在 mini 内纠正。单候选超容量和服务错误分别返回具体原因。已成功批次继续有效，实验轨迹单独记录 origin。

`read_records` 的 `fragment_ref` 分支读取当前运行已经展示过定位符的冻结字段。示例参数为 `{"fragment_ref":"<复制返回值>","path":[0,"observation"],"offset":0}`。省略 path 表示整个冻结值。返回 `json_text` 和 `next_read`，字符区间以右端点为开区间。读取子字段时，证据成员资格仍以完整卡片展示记录为准。

## 2026-12-06：窗口状态与告警提交前复核

同窗工具反馈 observation 每次独立更新；首次为 snapshot，后续为 window_tool_history_v2 的记录增量。notes、alerts、related_cases、open_questions 采用 {upsert:[记录补丁],remove:[ID]}，已有记录只带身份和变化字段，记录内 null 移除字段。alerts.nodes 沿用同一形式，以 node_uuid 标识；其他直接字段整体替换。集合完整数组表示整组替换，省略表示不变。remove 只移出当前有界工作视图，不删除持久记录。材料正文和分页等字段继续整体替换，避免把正文当作可合并状态。跨窗或摘要成功后重新发送完整工作快照。

manage_alert 首次发布、新增节点以及已有节点 reason/sources 变化，在原有参数/来源校验后、整组记忆提交前接受一次告警级批量复核；advance_time.updates 中的同类更新不例外。EVIDENCE_REVIEW 表示来源不足以支持提案，EVIDENCE_REVIEW_UNAVAILABLE 表示复核服务或响应不可用。两者都不提交该决策的调查更新，不代表节点正常，也不伪装成查询无结果。失败反馈为英文、使用真实提案 UUID 和实际缺失证据；没有硬编码特定实验字段值。

## 告警增量示例与七阶段

以下字段值必须来自本次实际返回，不使用固定实验 UUID。已有成员补充证据时可只修改来源，其他成员和理由保持不变：

```json
{"operation":"update","alert_id":"<returned alert_id>","upsert_nodes":[{"node_uuid":"<observed node_uuid>","sources":[{"record_id":"<displayed EV record_id>"}]}]}
```

attack_stage 唯一定义位于 registry.ATTACK_STAGES，工具描述由该定义派生：Initial Compromise（初始未授权访问/执行）、Establish Foothold（建立可用立足点）、Escalate Privileges（提权）、Internal Reconnaissance（内部侦察）、Move Laterally（横向移动）、Maintain Presence（维持访问）、Complete Mission（完成攻击目标）。这是证据支持的节点角色，不是强制顺序或阶段完整性检查；不确定时省略，已有赋值可用 null 清空。阶段不作为当前节点评价或奖励的独立评分项。

调用链为：参数恢复与 schema/来源校验 → 隔离记忆预演 → 对实际保存的版本提案整批复核 → 接管预演状态 → 工具回执。拒绝时关闭隔离状态，不提交任何相关笔记/任务/告警；不会重复执行同一事务。来源交付时只索引实际消息的位置，复核按引用取回原始消息页/片段并复用重复页；不扫描全部历史，不使用未交付后台卡片，不新增逐事件校验。


## 精准检索和汇总视图

已知主体和对端UUID时，在 query_entity_events 的 events/neighbors 操作传 peer_node_uuids，先硬过滤再计数、分页或交给mini筛选。overview 首屏是按 src_addr、dst_addr、dst_port 汇总的通信目录，每行的 member_read 可读全部原始流节点及源端口；原始 flows 定位仍保留。目录不是原始事件证据，不赋予新的节点UUID。

compare_normal_profile 一次返回查询范围全部出向活动统计，不再分页累计。完整统计不等于参考可比：参考缺失、无可计算特征、查询时长不匹配仍返回 comparison_complete=false。原始明细通过事件工具读取。read_records 读取已有证据元数据与冻结分组，不提供文件内容或文件字节。

整窗检测发现覆盖由 detector_discovery 展示。每个已部署来源按本窗最近一次成功的整窗、无实体限制查询记录交付状态。分页和 mini 筛选完成度只表示数据交付进度。跨窗交接应单独说明实际深查过的实体和抽样范围。
各已部署来源在窗口公开时提供异常数与排名第一的候选编号、得分和首个节点定位。开启预取时，在上一窗调查期间准备下一窗的索引；当前窗口视图只接收已发布的一窗。整窗无限定实体查询和续页共用索引，候选出现于概览并不代表该卡已作为证据交付。笔记动作缺少操作且夹带未声明字段时，同一条反馈列出应补的操作和应删除的字段。

模型可见的工具误用反馈使用单行格式 `错误类型: 错误原因; 完整重试指令`。能确定操作分支时，末句明确指出同级应保留、补充及删除的参数；需要模型填写的值按 schema 说明，不代填。
反馈中的 JSON 字段名和字符串值统一使用双引号，键值示例使用 JSON 成员语法，如 `"operation": "note"`。
嵌套 `updates` 的重试说明定位到具体更新及字段。放弃一次发布只移除对应的更新项。跨工具续页反馈指明原工具，并给出只含 `"page_token"` 的参数对象。

告警复核返回 investigation_followups，按既有案件、依据记录、问题和下一步组织未完成调查。其与提案 verdict 独立，allow 可同时包含后续调查。拒绝时整份响应随错误反馈交付，通过时放入工具结果 payload.alert_review，进入正常消息、查询记录及交接流程。复核输入增加同案件跨窗已展示记录目录，目录不提供未引用记录正文。调查仍通过已有任务和查询工具展开，未自动创建任务或遍历节点补查。

复核预算直接复用主 Agent 的 max_input_tokens 与 max_output_tokens（含思考和最终输出），配置中不再维护独立 output_ratio。生成失败先于业务 schema 判断，同一提案和证据最多两次尝试，保持模型原思考设置。pending_alert_reviews 保存完整未提交提案和处理状态，并进入上下文、历史及恢复快照。跨窗目录复用案件历史查询回执，既有告警来源提供原始交付正文。非阻断措辞修正由 corrections 给出完整 replacement_reason，主模型明确重提完全相同的修正提案时复用裁决，实质变化重新复核；缺少参与证据仍阻断，不能凭措辞降格放行。

待复核正文在复核产生时一次注册为已有 read_records 字段续读材料；工作视图只展示稳定 review_id、状态、案件与 read 入口。未变化状态不重复追加完整提案，原始理由和来源通过已有字段续读恢复。旧快照在恢复时一次补齐入口。

复核输入使用注册工具的原描述和参数合同，并明确数据源不提供的观察类别。issues.next_action 为可执行的现有查询动作或 null；investigation_followups.next_action 必须符合现有查询合同，仍由主模型决定何时调用。原有响应 schema 校验同时检查这些动作，不逐节点增加检查。校验失败的具体反馈进入同一复核的下一次已批准尝试。missing operation 可确定且其他必需字段齐全时，误用反馈给出保留原参数的完整修正 JSON，由模型显式重提。

本地 vLLM 主调查通过官方 `tool_choice="required"` 使用注册表完整合同，保留 operation 分支的 required、const、字段范围与分页互斥；API 调查继续使用供应商工具接口。参数约束不代替来源、可见时间或事务校验。`uniqueItems` 仅在 vLLM 语法投影中移除，接收端仍按原合同校验。返回的生成 token ID 保存在 trace，不从思考文本补造动作。

复核建议携带已有查询工具合同中的 `next_action`，模型同时收到工具职责和不可提供的文件正文、网络载荷、外部信誉边界。复核输出包含整批 `assessment`，分别列出观察链、带原始来源的攻击依据和替代解释／限制；这是整批因果判断，不新增逐节点运行时审查。原复核 JSON 校验一次收集本次输出错误，按已批准的重试次数反馈给复核模型。vLLM 对完整字段施加 JSON schema 约束，跨字段判定关系仍由原接收合同校验。

复核的跨窗交付目录按原查询合并，保留每个原始记录 ID、共享查询范围及完整回读入口，不截断历史记录或证据正文。建议中的 read_records.record_ids 仅允许本次已提供的记录身份，CALL 路径仍通过其原有 result_ref／fragment_ref 参数读取；限制只作用于已有复核输出 schema，不增加事件或节点扫描。

调查运行根据当前分区的原始关系词表生成 `relation_types` 枚举，模型和执行前校验共用该合同。复核为 allow 且仅有措辞建议时，主调查模型可原样重提以保留原文，也可采用建议的完整理由。两者均复用此次复核；改变证据或参与者会触发新复核。
