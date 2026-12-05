# 工具设计

当前调查行为恢复为 35B `26120302` 对应的 `382748d`。保留的例外仅为当前四个 detector（velox、orthrus、nodlink、magic）、各类型从 1 开始的连续编号、增量 Alert 修改、mini-agent 英文澄清模板，以及取消最终 report 的一句输出说明。实验目录、Alert 版本写盘、计时与独立评估使用最新版；取消调查续跑检查点。 此后经确认增加上下文装配复用和估算选页；固定页消息语义及摘要触发公式保留，具体边界见 memory.md。

更新日期：2026-12-02。本文规定当前统一工具设计及对应本地实现。上下文排列与摘要规则统一见 [Memory 与 Context](memory.md)。

## tool_route与information_need新增合同

完整操作矩阵和协议见[tool_route方案](tool-route-plan.md)。本节描述本次新增合同，不表示旧实验已经使用。原工具名不变，按时间/条件读取事件、实体events/neighbors、检测器发现及实体搜索走mini-agent；精确event_ids、record_ids、定向分数、实体属性、正常比较、记忆和控制操作直接返回。语义路由不以context将满为触发条件。

`information_need`与其他参数一样在注册表唯一维护类型和英文description，推荐描述：`The investigation information needed from the candidate results. State the behaviors, relationships, context or counterexamples to retain. This guides relevance selection only; it does not expand the query scope or establish maliciousness. Required for a first semantic-selection request; omitted for direct reads and page_token-only continuation.` 文档中文含义是：说明本次调查要从候选结果中获得什么信息、保留哪些行为/关系/上下文/反例；不改变硬查询条件，不构成恶意判断。

按ID命中也有明确边界：node_uuid用于events/neighbors时只界定候选集合，仍需information_need进行内容选择；精确event_ids与record_ids表示明确回读，不接受information_need；检测器node_uuids定向分数不筛掉请求对象；属性搜索仍先执行原精确属性匹配，再在匹配结果中筛选，不变成全库自然语言搜索。续页只提交page_token，程序恢复原需求与边界。输出保留原始内容和来源，单独声明候选范围、mini-agent阅读范围、主Agent展示范围及原文回读入口。

## 唯一动作协议


工具由注册表唯一维护 name、description、parameters，按稳定顺序通过请求独立的 tools 字段提供。system 维护固定调查目标、证据原则、跨工具选择标准和输出结构；具体工具用法、参数及结果语义由 tools 维护，不复制完整参数合同。摘要调用没有工具目录，只返回 summary。

## System prompt 的告警要求

system prompt 要求 Agent 及时通过 manage_alert 提交有证据支持的节点 UUID、逐节点角色与来源，并维护事件范围、行为解释、关联案件和未决问题。只在 prose、笔记或摘要里提到实体不算检测提交；检测器异常分数也不直接构成恶意依据。首次告警不结束调查，后续在原案件内修订。

正式输出为提交的 Alert 及其版本，不生成最终报告。每步仍输出唯一原生工具调用；context 布局由 memory.md 定义。

System 按身份、Gaol、Doing tasks、Using your tools、Style 组织。Gaol 说明攻击参与节点的预测目标、告警所需内容和实际计入口径；工具部分只指导选择，不重复工具定义和参数合同。固定 prompt 不写当前时间、进度或服务器路径，运行信息由 user 上下文提供。

## 展示、选择与执行

工具展示遵循环境实际可用性、消融与窗口阶段，不建立额外的工具发现调用或多层目录。

1. 窗口需要首次 detector 线索时，只允许 query_detector。
2. 普通调查阶段展示可用的调查、记忆和控制工具，模型自行选择；不根据等待任务隐藏记忆维护能力。
3. 必须提交窗口时只展示 advance_time，其 updates 使用同一注册表中的记忆更新合同，不另维护一套参数定义。

这属于基于运行控制的阶段性展示，不是先给简要目录再展开 schema。普通调查步骤直接注入可用工具的完整参数合同，没有 describe_tools 或 discover_tools 入口。按需发生在案件、证据、定向查询和结果页的选择上。System 提供可反复切换的线索筛选、取证、判断修订、告警与持续调查指引，不新增硬编码 phase，也不按调查叙述强制隐藏工具。

每个工具说明统一交代用途、合法输入、结果含义及后续使用边界。完整工具名和参数由当前 tools 提供；通用输出仍是 一次原生工具调用。时间、分页和来源的格式有明确说明：时间范围为 UTC [start,end)，entities 属性读取只接受 operation 和 node_uuid，精确 event_ids 查询只提交 event_ids，续页只提交 page_token。条件约束和错误纠正以实际反馈为准，不通过提示词新增运行检查。

## Detector 与定向取证

四个 detector 按十五分钟事件时间窗推理；query_detector 读取已经发布的对应方法结果，不由 Agent 决定启动哪个模型。目录说明评分对象、能力和可查询范围。选择 detector 表示选择哪一路线索用于调查，各路评分保持原尺度，异常分数不等于恶意证据。下一窗口可在 Agent 调查当前窗口时预取，未发布结果不可查询。

模型决策前可在 `environment.detector_processing` 查看各方法的当前已发布窗口。`new_score_rows` 是发布的评分行数，`anomaly_candidates` 是其中按该方法原生规则入选的行数，对应未加实体过滤、未经 mini-agent 筛选的候选总数。发布评分时在原循环中累计一次。旧窗口若没有冻结这个数，保留缺省，不回扫或填零。

`window_discovery` 记录本窗整段、无实体过滤的最近成功发现查询。尚无此类回执时显示 `not_queried`，即使发布的候选数为零也如此。查询后显示调用编号、当前来源页与筛选进度；页内选中零条、整窗候选为零和还有页可读含义不同。`latest_scoped_query` 单独标明最近的定向查分、类型过滤或其他时间范围的成功调用。候选数只用于选择下一步，各 detector 仍可用于定向查分，推进窗口不要求查遍所有方法。

query_detector 在同一接口内支持两种用途，不增加平行工具：

- 未提供实体条件时，按 detector_id、时间与可选 entity_types 查询异常线索，按该方法原评分排序。
- 已知实体时，增加 node_uuids 条件，在已发布评分中定位该实体相关结果，不翻全局排名。定向结果保留评分、阈值判定、评分对象与事件范围，包括可用的阈值以下评分；图/边级分数只能说明实体属于该评分对象，不能伪造为节点独立分数。不为此重新推理或创建虚假的异常卡。

定向结果区分“有评分但未异常”“已发布范围内无对应评分”“目标窗口尚未发布”，未发布不提前暴露。多个实体仍受输入与页预算约束，entity_types 与实体条件取交集；各 detector 分数不混合排名。首次窗口线索获取仍走当前窗发现查询，不能靠查询一个旧实体绕过该阶段要求。

底层先按方法、发布边界、时间和实体索引过滤，再排序与生成有限结果；实体类型过滤不先物化全部卡片。索引随窗口评分发布构建，续页复用冻结候选与游标。现有异常卡 record_id 保持唯一；定向评分返回可回溯原评分定位信息，不作为原始恶意证据，Agent 必须继续取证。

read_audit_events 在可见范围按事件与端点条件过滤后分页，不依赖逐页扫描整个窗口来找稀有行为。query_entity_events 定向读取实体及关联事件；read_records 取回已有证据正文；compare_normal_profile 使用可用的正常参考；search_observed_entities 搜索可见实体。查询范围、完整扫描与已展示页分别解释，未读页不支持排除攻击的结论。

## 案件、任务与记忆工具

结案（manage_case operation=close）直接要求outcome、conclusion和sources；完成任务（update_investigation operation=revise_task,state=done）直接要求conclusion和sources，不再接受conclusion_note_id或completion_note_id。来源格式为[{"record_id":"EV-..."}]，需已实际读取；案件与任务保存相同结论正文及引用，案件产物及后续上下文消费这些字段。无笔记组也使用同一合同。

新建笔记用 operation=note，只填内容、判断与来源；新建任务用 operation=task，只填问题及必要的状态、等待条件和已有来源。新建 schema 不提供 note_id/task_id；程序生成编号并通过记忆变更返回。修改笔记用 revise_note 选择已有笔记；修改当前任务用 revise_task，程序从当前案件推导任务 ID，只有选择其他任务时才提供已有 task_id。新建案件同样不提供 case_id。case_id 仍可用于选择已有案件，hypothesis_ids、sources 等表示已有来源，不能从文本自动猜测；同批新建的笔记不能立刻被另一更新引用。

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

更新告警只提交变化的 summary、add_nodes、edit_nodes、remove_nodes，并明确 alert_id；无需为保留未修改节点而回读或重传整个告警。修改前需要确认目标成员时沿用 read_memory 的案件读取。每个提交版本仍保存完整节点集合，并在 changes 中保留本次增删改及删除原因。攻击停止活动不应撤回正确告警；撤回仅用于结论被推翻。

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

当前工具描述和参数schema保持唯一来源，适配层只添加OpenAI兼容接口的function包装。调查只接收一个原生工具调用并映射成内部action；不要求额外的动作摘要，也不新增工具参数。嵌套advance_time更新继续走原有子操作合同。校验、错误大类、单行反馈和执行计数保持现有规则，仅格式纠正文字从正文JSON改成原生调用要求。

GLM 网络暂时故障的重试由模型客户端负责，不计为新工具调用或新调查决策；单次逻辑请求最多尝试 30 次，成功取得响应后的格式或参数拒绝仍按原工具反馈与预算处理，不混入网络重试。

工作集按当前任务关联。调用 'update_investigation'，提交 {"operation":"retain_material","members":[{"record_id":"EV-…","event_id":"…"}],"reason":"跨页核对时间"}。成员也可选 node_uuid 或 neighbor_uuid。用 {"operation":"release_material","members":[…]} 释放同一成员；来源仍可回读。

## 调查用量与连续失败提醒

新实验不设置整次运行的决策次数、工具调用次数、累计输入token、累计工具输出字节、累计检索实体或事件数量上限，也不设置每窗口普通动作上限；用量继续统计。单次context容量及分页大小保持原职责，不作为累计停止条件。

`defaults.budgets.consecutive_rejection_reminder_interval` 默认为5。连续失败达到该次数后，模型输入的 `scope.loop_control.correction_reminder` 要求重新阅读所选工具的完整描述、JSON参数schema及最新feedback，修正请求或改用其他可用工具/动作。成功执行清零；新窗口清零。提醒持续到成功或窗口切换，不限制工具目录、不强制调用 'advance_time'，不自动推进窗口或因失败次数停止。

当前不保存调查检查点；历史检查点及冻结配置不修改，旧实验使用精确历史源码读取。

## mini-agent候选页与部分筛选

启用mini-agent的语义筛选查询按mini-agent完整请求的实际输入token容量合并底层读取块，不设置候选页的固定条数上限。tool_limits对应的条数用于每次底层读取；只要合并后完整请求仍能容纳就继续读取。若下一整块无法容纳，保留当前候选页，下一块通过查询续页取得；首块过大时按完整候选拆批。按事件ID或节点ID精确读取、'read_records'回读沿用各自tool_limits；主Agent的交付页仍按自身context缩小。异常卡内部的成员分页和邻居示例事件数量不因此自动扩大。

查询续页token绑定原工具、原information_need、查询条件、时间范围及可见边界；续页不重新套用当前窗口或默认页大小。mini-agent每批接收明确的当前页范围和批内编号，无需凭对话记忆推断位置。

筛选中断时返回此前成功选择的原文，`selection_complete=false`，`reading_progress.processed`只计成功完成的候选；失败批次不计为已处理，空交付不表示没有相关信息。选择及进度只在同进程内保存。`resume_selection`继续当前查询页且跳过成功批次，普通结果页的next_page_token也指向该恢复入口；`source_continuation`独立指向下一查询页，`raw_read`用于无筛选回读当前原始页。原查询失败仍是查询失败，不伪装成部分成功。

内部子模型请求失败、格式纠正耗尽或单个候选装不进context，都作为本次筛选中断反馈交回主Agent；不丢弃此前结果，也不因此结束实验。该反馈通过action_feedback生成，实验轨迹记录origin=tool_feedback，主Agent输入不增加origin字段。部分筛选带失败反馈时仍计入主循环连续失败提醒，避免因已交付部分材料而清空失败计数；模型语义澄清报告的合同另按确认方案实施。

### 从调查问题选择读取方式

| 已知信息 | 调用与交付 |
|---|---|
| 节点及待调查行为 | 'query_entity_events' 的 {"operation":"events"} 读取时间线，{"operation":"neighbors"} 读取按邻居汇总的关系、时间及示例事件 |
| 只知道节点，想查运行中已保存的原始证据 | 'read_records' 的 {"node_uuid":"A"} 搜索可见 EV 卡，包括未展开成员。加入 relation_types 或 time 后逐事件精确过滤。仅在显式提供 information_need 且启用 mini 时进行语义筛选。结果携带所属 EV，previously_displayed 列出此前已交付的成员 |
| 正在处理的任务 | 'read_memory' 的 {"operation":"task"} 返回当前就绪任务、相关笔记和来源定位；task_id 可指定其他任务 |
| 确切卡片或事件 | 'read_records' 的 record_ids 读取卡成员；'read_audit_events' 的 event_ids 精确读取原始事件 |

'update_investigation' 的 finding 沿用现有格式。检测器事实引用 ANOM，行为事实引用 EV。程序检查来源存在并已展示；受支持的恶意判断要求有 EV。'manage_alert' 还要求每个预测节点至少出现在一张所引 EV 的已展示成员中，其余引用可补充行为链背景。行为是否支持恶意结论由主 Agent 在 reason 中说明。

mini-agent 返回 {"status":"completed","selected_indices":[]} 表示可判断但无匹配。另一种结果为 {"status":"needs_clarification","issue":"需求片段：…；当前材料：…；具体障碍：…"}。程序核实第一段来自原需求，并校验格式；后两段是供主 Agent 对照原文复核的判断。合法澄清直接交主 Agent。非法格式、越界、重复下标和实际输出截断先在 mini 内纠正。单候选超容量和服务错误分别返回具体原因。已成功批次继续有效，实验轨迹单独记录 origin。

`read_records` 的 `fragment_ref` 分支读取当前运行已经展示过定位符的冻结字段。示例参数为 `{"fragment_ref":"<复制返回值>","path":[0,"observation"],"offset":0}`。省略 path 表示整个冻结值。返回 `json_text` 和 `next_read`，字符区间以右端点为开区间。读取子字段时，证据成员资格仍以完整卡片展示记录为准。

## 实验产物与独立评估

调查输出为 `predictions/agent/investigation/alert_history/<alert_id>/version-000001.json` 等完整版本，最高版本表示该 Alert 当前状态；收尾保存 `cases.json`。不生成 `report.md`、`alerts.json` 或单体 `investigation.json`。每次发布、修订或撤回均保存版本，原 Alert ID 与版本不由程序合并。

主、mini-agent 不保存调查恢复检查点；中断后从头调查。事务预演和失败回滚的内存 snapshot/restore、同进程分页、筛选进度和摘要继续保留。Trace 每个完成调用写一次，不随每条事件重写。

`results/agent/node_comparison.json` 比较各 Alert 首次正式发布版本节点并集与最终 active 节点并集，分别给出节点清单及 TP、FP、FN、Precision、Recall、F1。`per_attack.json` 保存官方攻击时间、首次正确检出及 Agent 工作 TTD；`window_timings.json` 分离 Agent 调查、前置准备与跨窗等待。缺失时间标记不可用，不使用数据窗口差替代。计时与标签只进入实验记录和独立评价，不注入模型上下文。

事件时间 TTD、调查工作 TTD、静态覆盖及各方法结果目录统一见[评估比较协议](comparisons.md#评估结果的含义与位置)。

非法 relation_types 在现有工具参数入口返回 INVALID_ARGUMENT，字段为 action.arguments.relation_types，并列出当前数据源允许的完整关系名称；不自动补 EVENT_ 前缀，不进入底层查询后再以 tool_error 终止。该修复是本次明确批准的历史行为例外。

增量修改拒绝同一节点跨字段重复修改、添加已有节点、修改或删除不存在节点、空改动及删除最后节点（应使用 retract）。这些沿用既有增量实现，不新增逐节点校验流程。提交失败由现有记忆事务回滚，不增加版本。update/retract 仍显式要求 alert_id；案件状态与焦点沿用 26120302 的恢复行为，不带回后来的案件状态解耦设计。

主 Agent 普通展示页通过轻量估算选择，再对最终完整请求精确计数；估算与失败候选不会增加已读覆盖。超出软目标但低于硬上限时直接接受，只有硬超限才缩页。records、memory 页和片段回读仍返回真实续读入口，不删除未展示证据或改变引用规则。配置、官方来源与缓存边界见 [memory.md](memory.md#上下文装配复用与快速选页2026-12-05)。

### 原生调用的参数与纠错

主模型选择工具后，直接提交该操作的具名参数。历史或返回结果中的 `tool_name` 标识工具，`arguments` 对象里的字段才是该次调用要填的参数。写新笔记时顶层提交 `operation` 和 `notes` 数组，每条笔记填写 `kind`、`text`、`sources`。使用当前案件，或显式选择已有的 `case_id`。开案时提交 `operation`、`question`、`sources`。

`query_entity_events` 首查属性用 `operation=entities` 和 `node_uuid`；查事件或邻居时选 `events` 或 `neighbors`，启用语义筛选时还要填写要验证的具体问题 `information_need`。根据本页已读范围和选中数决定是否续查。续页时调用返回入口指定的工具，仅传该入口的 `page_token`。原始页范围、选中数以及继续本页筛选、进入下一源页和回读原文的定位符见上节。

参数校验失败时，已确定的操作同时报告顶层缺失和多余字段。游标与首查参数混填时，反馈先说明续页的单参数形式。缺少操作时按当前工具开放的操作列出必填组合。反馈用于下一次决策，运行时仍校验模型实际提交的调用。
