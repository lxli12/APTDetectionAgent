# tool_route：需求驱动的材料筛选与上下文生命周期方案

状态：已按确认意见接入本地实现，已通过本地生命周期与完整调用检查点回归，验证边界见第14节；未部署服务器。更新：2026-12-02。本文规定现行新增合同，真实模型/GPU与完整调查验证另行记录。

## 1. 目标与已确认边界

主Agent继续调用现有工具，并在需要语义筛选的操作中表达本次信息需求。`tool_route`在工具背后调度只读、临时、单任务mini-agent；主Agent接收原始结构化材料，不接收代替调查的观点报告。不提供独立的`select_material`工具，也不要求主Agent首次调用时填写内部材料定位符。

语义筛选与容量控制是两件事：路由按工具操作、运行状态及权限决定，不以context将满作为唯一触发条件；展示和分批额度控制一次读取、处理和返回的体积。允许筛选的非空查询即使结果较小，也遵循同一协议，不在预算宽裕时悄悄绕过筛选。空结果无需调用mini-agent，但必须准确返回查询范围和空结果状态。

调查仍按状态视图运行，使用原生tool calling；mini-agent不修改案件、笔记、任务、告警，不扩大数据可见边界，不自由调用查询工具，不生成下级Agent，也不单独开展SFT/RL。滚动摘要使用一份累计摘要。仅显式指定mini-agent模型时启用新路由；未指定则使用原直接工具合同。不额外引入通用编排框架。

## 2. 实现参考与适用范围

| 来源 | 已有机制 | 本方案采用与不采用的部分 |
|---|---|---|
| [RECOMP论文](https://arxiv.org/abs/2310.04408)、[作者抽取代码](https://github.com/carriex/recomp/blob/main/run_extractive_compressor.py) | 区分选择原文的抽取式压缩和生成摘要的抽象式压缩 | 采用需求相关的原文选择思想；其压缩器经过训练，不把论文效果直接当作本项目免训练mini-agent的效果 |
| [RLM论文](https://arxiv.org/abs/2512.24601)、[作者仓库](https://github.com/alexzhang13/rlm) | 长输入保留在外部环境，通过分解和子模型调用处理材料 | 采用外部材料、有限批次的思想；不引入其自由代码执行、递归调度或完整架构 |
| [OpenAI Agents SDK官方代码](https://github.com/openai/openai-agents-python/blob/main/src/agents/agent.py) | `as_tool()`组织子Agent调用，`is_enabled`控制运行时工具开放 | 参考程序门控、结构化输入输出与主Agent保留控制权；本项目将子调用隐藏在原查询工具后，不直接照搬独立Agent工具 |

下文的APT记录投影、操作路由、范围协议和生命周期均为项目设计，不是上述论文已验证的APT实现。

## 3. tool_route的职责与调用位置

```text
构造本轮可用工具schema：tool_route决定允许的操作分支
    ↓
主Agent生成原工具调用及必要的information_need
    ↓
复用同一操作规则校验参数、可用性和预算
    ↓
原工具按原有实体、时间、关系、方向执行查询
    ↓
tool_route绑定候选来源和可见边界
    ├─ 直接操作：原有有界结果直接返回
    └─ 筛选操作：mini-agent读取有限批次、返回选择位置
                     ↓
              程序提取原始对象并生成展示/覆盖信息
    ↓
context展示 → 主Agent判断 → 按需提交memory或继续查询
```

`tool_route`负责路由规则、候选来源定位、子请求调度、有限选择映射、筛选进度及原文回读定位。原工具负责事实读取；模型适配层负责API/vLLM、模板和输出转换；context负责本轮展示；memory负责持久调查状态。不得在各工具、context和学习入口分别复制筛选规则。

规则既用于实际发送的schema，也用于执行许可。不能只改prompt或隐藏工具列表。未通过校验计入决策统计，工具执行次数保持原值；通过校验进入执行后计工具调用，执行失败仍计入。

## 4. 逐操作路由与information_need合同

以下是第一版明确路由。筛选操作的首次请求必须提供非空`information_need`；不使用规模阈值决定是否要求该字段。

| 工具/操作 | 路由 | 首次请求的information_need | 选择单位及语义约束 |
|---|---|---|---|
| `query_detector`，未提供`node_uuids`的发现操作 | mini-agent筛选 | 必填 | 整张异常卡的已有展示页；保留分数、粒度、限制、节点及事件，不将子图分数解释为逐节点分数 |
| `query_detector`，提供`node_uuids`的定向分数操作 | 直接 | 不接受 | 返回请求对象的原分数与无分数状态，不筛掉低分或无分数对象 |
| `read_audit_events`，按时间及可选过滤条件查询 | mini-agent筛选 | 必填 | 原始事件及理解事件所需的端点属性 |
| `read_audit_events`，精确`event_ids`读取 | 直接 | 不接受 | 原有精确读取及分页，不再筛选一次 |
| `query_entity_events`，`operation=entities` | 直接 | 不接受 | 指定实体的原属性 |
| `query_entity_events`，`operation=events` | mini-agent筛选 | 必填 | 原始事件及端点属性 |
| `query_entity_events`，`operation=neighbors` | mini-agent筛选 | 必填 | 完整邻居条目、原范围统计和已有示例事件；不把示例当完整时间线，不重算统计 |
| `search_observed_entities` | mini-agent筛选 | 必填 | 在原精确属性查询的匹配集合内选择完整实体；不改成全库自然语言搜索 |
| `read_records`，记录原文/成员回读 | 直接 | 不接受 | 原记录格式及成员分页，保证不经模型筛选的回读通道 |
| `read_records`，结果原文回读分支 | 直接 | 不接受 | 按结果定位符读取原候选集的原文，见第8节 |
| `compare_normal_profile` | 直接 | 不接受 | 一次返回完整查询范围统计；仍保留参考缺失和窗口不匹配的不可比较状态 |
| `read_memory`，`cases/tasks/case/task/search/materials/detector_queries` | 直接 | 不接受 | 有界记忆/检索结果；不让mini-agent二次解释已提交记忆 |
| `manage_case`，`open/update/reopen/close` | 直接 | 不接受 | 原操作执行反馈 |
| `update_investigation`，`note/revise_note/task/revise_task/link` | 直接 | 不接受 | 原操作执行反馈；retain_material/release_material工作集操作另见第10节 |
| `manage_alert`，`publish/update/retract` | 直接 | 不接受 | 原操作执行反馈 |
| `advance_time`，包括其嵌套更新 | 直接 | 不接受 | 原提交反馈；嵌套更新不执行检索或子调用 |
| 任意工具的校验拒绝、错误、未就绪和预算反馈 | 直接 | 不适用 | 不经mini-agent删改、摘要或重述 |

所有续页请求只传原返回的`page_token`，不重复发送`information_need`或其他筛选条件。令牌绑定原工具、路由、硬查询条件、信息需求和可见边界，程序恢复原请求。改变需求或硬查询范围必须发起新查询，不能修改续页语义。

首次调用示例（仅为协议示意，不是真实实验）：

```json
{
  "operation": "events",
  "node_uuid": "<已观察节点UUID>",
  "time": "current",
  "direction": "both",
  "information_need": "选择与敏感文件读取、对外发送及其先后关系有关的活动，同时保留判断正常用途所需的上下文。"
}
```

对主Agent，`information_need`是原工具的业务参数；对mini-agent，它是user消息中的阅读任务。它不改变硬查询范围，不授权未发布数据，不构成隐藏的任意查询语言。mini-agentsystem固定要求按需求选择相关原文、必要上下文及反例，不编写案件结论。

## 5. 程序控制开放时机

门控在执行查询前确定，不能先依赖结果体积再决定是否要求参数。主Agent只能看到当前允许的操作分支，不能用自选开关启用mini-agent。

| 条件 | 行为 |
|---|---|
| 第4节筛选操作在当前阶段允许，子请求预算可用 | 开放要求`information_need`的schema；非空候选按该路由处理 |
| 当前要求先查询检测器 | 继续遵守已有工具限制；允许的发现查询仍执行筛选协议 |
| 原操作不在当前可用集合、正在提交、运行结束 | 不开放对应筛选分支 |
| 单次输入超出context容量 | 缩小完整候选批次；不能完整容纳单个候选时明确反馈。不存在累计输入/工具额度耗尽停止或按失败次数强制提交 |
| 空候选结果 | 不调用mini-agent，返回真实空结果及范围；不伪造“模型筛选后为空” |
| 同一冻结查询、同一需求已有成功筛选候选页 | 复用该完整页的选择；页内中断时恢复首个未完成候选 |
| 当前候选页筛选失败或未完成 | 返回已成功的成员、具体失败及恢复位置，不静默改成未经筛选的大结果 |

示例反馈使用现有单行风格；实际模型反馈语言沿用项目统一约定：`不可使用: '<操作>' 当前筛选预算不足，请使用已返回的原文回读入口或调整需求后继续调查。`不得将预算不足伪装为没有相关内容。

## 6. 候选材料与mini-agent内部协议

候选材料由原查询产生。优先复用已有结果、分页状态和索引，不为了筛选重新扫描全部数据；尚未物化的部分按原查询读取方式惰性获取。mini-agent不接收全部memory、全部历史或仅有ID而没有内容的伪材料。

每批分配固定局部序号，提供条目原文和必要端点/上下文。mini-agent只返回有限选择：

```json
{"status": "completed", "selected_indices": [1, 4, 7]}
```

需要澄清时返回 `{"status":"needs_clarification","issue":"Requirement excerpt: …; Current material: …; Specific obstacle: …"}`，第一段精确摘自 information_need。合法澄清交主 Agent 核对；格式或下标错误由 mini 内部纠正。可判断且没有匹配时，completed 的数组为空。

上述数字仅为示例，不是稳定记录ID，也不出现在主Agent返回中。批次引用和索引映射由程序绑定。结果解析只处理本次有界输出；不为原数据新增逐节点/逐事件的重复检查或完整性扫描。越界或格式错误走明确纠正/失败流程，不能静默当成无匹配。

程序从原对象提取内容：事件补齐端点；邻居条目保持原统计；异常卡第一版选择整张已有展示页。mini-agent不生成UUID、事件、属性、时间范围、分数或分页统计。默认无自由观点、恶意判断、推理报告或评分字段。它判断相关性，不替主Agent确认攻击。

批次按原记录边界与事件顺序组织，候选页大小由完整筛选请求的token数决定，页内按mini-agent实际输入预算分批，输出额度复用统一预算派生。跨批次的完整行为链不能因独立批次筛选就被声称已验证；主Agent可继续读取前后文。读完全部候选也只代表处理完成，不保证模型没有漏选。

## 7. 主Agent可见的筛选结果

外层沿用`ToolResult`，`tool_name`仍为原工具名；记录内部沿用原工具的具体结构，不统一改造成字符串报告。不同类型继续使用各自的证据/异常卡表示。

以下为结构示意，字符串占位不代表最终schema中的真实对象类型：

```json
{
  "tool_name": "query_entity_events",
  "status": "ok",
  "payload": {
    "records": ["<保留原结构的记录对象，内含选中节点和事件原文>"],
    "selection": {
      "information_need": "<本次阅读需求>",
      "source_ref": "<程序生成的稳定原结果定位符>",
      "source_scope": "<原实体、时间、方向和关系条件>",
      "source_complete": false,
      "reading_progress": "<程序记录的实际处理范围>",
      "selection_complete": true,
      "raw_read": {
        "tool_name": "read_records",
        "arguments": {"result_ref": "<同一原结果定位符>"}
      }
    }
  },
  "page": {"next_page_token": "<本工具的筛选续页令牌>", "truncated": true}
}
```

原记录ID与内容身份不变，但本次是筛选视图。`node_uuids`、`edge_ids`和实际展示对象一致；原记录的全体成员身份与数量不能伪装成本次已展示成员。原查询范围与筛选后的展示范围分别保存，不用原连续页的起止位置表示非连续选择。

需要区分三层范围：原查询取得什么、mini-agent读过什么、主Agent实际收到什么。数量和完整性由程序根据实际处理生成，未知总量保持未知。不能将mini-agent阅读的全部候选登记成主Agent已读或可直接引用的全部证据。

筛选未选中任何内容时，只返回“已处理范围内未选出符合需求的条目”的事实，不推导没有相关行为或案件正常。未经筛选的真实空查询应能与该情况区分。

`page.next_page_token`只控制主Agent看到的本次筛选结果序列：先交付已有选中内容，再处理原工具的下一候选页。原查询进度与mini-agent处理进度保存在内部及范围元数据中，不共用一组假页码。完成本候选页后交还原查询续页令牌，不在一次工具调用内继续扫描整次查询；页内筛选未完成时返回失败，交付已完成批次并返回恢复位置。

## 8. 原文回读和重新筛选

| 目的 | 入口 | 是否调用mini-agent |
|---|---|---|
| 读取已知证据/异常卡的原始成员 | `read_records(record_ids=[...])`及其原分页 | 否 |
| 核对已知具体事件 | `read_audit_events(event_ids=[...])` | 否 |
| 阅读包含未选中条目的完整候选原文 | `read_records(result_ref=...)`分支，按页返回 | 否 |
| 继续当前需求的筛选 | 原工具`page_token` | 仅处理原工具的下一候选页；页内分批由程序完成 |
| 更换信息需求 | 用原工具硬查询条件及新的`information_need`发起新请求 | 按路由执行新查询，不复用旧需求的选择；已有原文仍可直接回读 |

`result_ref`为程序提供的运行内稳定定位符，不是文件路径；首次查询不要求主Agent填写。它绑定来源工具、硬查询条件、冻结结果/分页状态及当时可见边界。主Agent只需复制返回的`raw_read`参数。该读取分支需要真实实现、schema和消费者，不能只输出不可操作的定位文字。

`read_records`以互斥分支接受`record_ids`、`result_ref`或单独续页令牌，不允许混用。结果回读复用来源类型的原始内容表示，不将分数、处理状态等伪装成证据卡。原文始终有界分页；回读未物化部分仍使用原查询冻结的可见范围，不能扩展到新窗口。

原文退出context不影响定位符；回读已保存材料不重新运行mini-agent。精确记录读取不能代替结果回读：未选中的记录可能从未向主Agent提供过记录ID，因此必须保留整个候选来源的可读入口。

## 9. 唤醒信息的专门处理

当前自动实体匹配不是语义检索。保留触发记录和完整命中定位，但不把所有命中ID复制到案件、相关案件、任务和每轮context中。

默认提醒包含案件/任务归属、订阅原因、订阅实体、实际命中窗口范围、命中数量及读取方向。旧提醒仍指向原窗口，不把过去命中改称当前活动。已关闭旧焦点未在本轮显示时，不能将其有效告警提醒作为重复内容排除。它不判断新活动价值，也不声称已读取事件。主Agent通过允许的实体事件查询表达需求，工具背后再执行筛选。焦点案件不在相关案件中重复展示。

完整命中关系留在review_matches和触发轨迹；案件、任务及相关案件只显示实体、原因、数量和读取提示，read_memory也不展开完整命中ID。任务仍按原规则从waiting转ready，告警订阅仍持续匹配；本轮不新增另一套提醒应答状态机。

## 10. memory与context的具体生命周期

| 内容 | 默认进入context | 移出规则 | 移出后保留 |
|---|---|---|---|
| 最新直接/筛选工具反馈 | 下一次主决策展示，遵守结果页预算 | 新反馈替换后，不再因“最近历史”自动重放旧正文；继续使用的内容须留在工作集 | 原结果/筛选结果引用、范围、动作记录 |
| 临时工作集材料 | 仅展示明确保留的原始材料页或成员 | 明确释放、所属任务切换或结束时移出；跨任务保留需明确表达 | 原始材料、范围与回读入口 |
| 案件 | 当前焦点的简洁状态、问题、必要结论及来源 | 切换焦点后按关联需要选择，不重复展开全文 | 完整案件记录 |
| 笔记/任务/告警 | 当前问题相关的有界视图；其他内容检索读取 | 不相关、已完成且无需当前对照的正文退出 | 正式版本记录、证据引用 |
| 旧工具动作 | 未摘要动作的简要元数据，不默认展开所有旧结果 | 并入已接受滚动摘要后退出动作视图 | 原动作、真实反馈和结果位置 |
| 旧筛选报告 | 不生成独立观点报告；选中原文按工具结果处理 | 同工具结果/工作集规则 | 选择及范围产物 |

工作集按当前任务关联。调用 'update_investigation'，提交 {"operation":"retain_material","members":[{"record_id":"EV-…","event_id":"…"}],"reason":"跨页核对时间"}。成员也可选 node_uuid 或 neighbor_uuid。用 {"operation":"release_material","members":[…]} 释放同一成员；来源仍可回读。

不要求每次查询后写笔记。形成发现、反证、任务进展或方向变化时，主Agent通过已有记忆操作提交。退出context不是删除存储，也不是宣布所有材料已读。没有提交的判断不能被程序补写成案件结论。

同一材料在最新结果、工作集、记忆视图中只展示一份正文。材料跨调用留下来必须有真实用途和明确预算；超过预算时明确要求缩小/释放或回读，不静默截断已承诺保留的内容。保留证据引用不意味着整张证据自动常驻。

## 11. 单份滚动摘要

摘要输入为：旧累计摘要＋新覆盖的动作与实际反馈＋已保存的事实、来源与阅读进度＋当前记忆参照。只从实际有权读取且当时可见的内容构造，不能把mini-agent未返回的材料写成主Agent已确认事实。

成功后用新摘要替换活动摘要并推进连续覆盖位置；旧版本留在产物中。context只有一份累计摘要，不按案件过滤而丢掉其他案件的未解决交接。摘要用案件ID区分问题，当前正式记忆负责权威状态，摘要保留历史变化、反证、未读范围和定位，不重复抄写整份记忆。

当前软阈值摘要的分母、三轮上限与逐轮重试规则见[记忆说明](memory.md#预算触发与失败处理)。


## 12. 配置、显示、恢复和学习链路

### 12.1 名称、模型与命令行入口

临时筛选角色统一命名为`mini-agent`。配置键采用Python配置风格`mini_agent`，产物角色目录采用`mini-agent`；`tool_route`是调度与路由职责，不是第三个模型角色。mini-agent可独立选择模型、物理GPU和context总容量，不再要求与主Agent使用同一模型或服务。

已接入的命令行合同如下；真实模型运行仍须在对应环境预检：

| 参数 | 消费位置及约束 |
|---|---|
| `prepare --mini-agent-model <模型注册名>` | 从现有模型注册表装配mini-agent自己的模型配置、分词器和适配器；启用时明确选模型，不静默另外加载主模型 |
| `prepare --mini-agent-context-window-tokens <整数>` | 保存mini-agent总容量，由共享预算函数派生各部分额度；未指定时使用独立默认128K，不随主Agent容量变化 |
| `check-model/run --mini-agent-gpu <物理编号> [...]` | 自管mini-agent启动时实际消费，卡数等于其TP；连接独立共享服务时省略。GPU是本次执行设备，不是服务器自动发现结果 |
| `prepare --set mini_agent.policy.vllm.service_url=http://127.0.0.1:8043/v1` | 冻结独立共享服务端点，调查仅连接，不持有服务生命周期 |
| `serve-model --role mini-agent --mini-agent-gpu <物理编号> [...]` | 从已准备角色配置启动独立服务；`max_num_seqs=2`允许跨实验并发，请求状态和轨迹各自独立 |
| `prepare/run --set mini_agent.policy.<字段>=<值>` | 使用已有覆盖语义配置所选模型支持的推理参数、路径或vLLM显存额度；不创建重复模型注册表或另一份路径配置 |

模型选择和容量在prepare阶段解析并冻结；check-model验证已冻结配置，正式run使用同一值。新实验的run覆盖如被现有合同允许，必须落入最终冻结配置；resume不能改模型、tokenizer、思考格式或context容量。新增记忆/路由检查点合同版本为6.0，旧实验使用精确历史源码读取，不将旧检查点静默迁入新合同。执行GPU可在恢复时显式重新指定，并记录实际设备。需要改变冻结语义时创建新实验。

mini-agent配置由模型注册表及该角色的独立设置派生，形成自己的`model_name/policy/context`有效快照；不复制维护模型路径或比例默认值。独立容量不继承主Agent已计算出的绝对input/output上限。模型实际容量小于请求容量时，沿用共享容量解析方式，明确记录最终有效容量，不能将主Agent容量元数据套给mini-agent。

### 12.2 相同比例、独立绝对额度

主 Agent、mini-agent 和摘要共用计数与容量派生函数，输出比例分别为20%、10%和5%。mini-agent关闭thinking；格式纠正由mini_agent.format_retry_limit单独配置，默认4次。

设mini-agent有效总容量为`C`、安全余量为`S`、正常输出比例为`r`：

```text
正常输出上限 O = floor((C - S) × r)，包含模型实际产生的thinking
正常输入上限 I = C - S - O
候选材料可用空间 = I - 本次system/user需求/范围元数据/包装等实际输入开销
```

mini-agent默认输出占10%，128K容量的正常输入/输出为117044/13004 tokens，安全余量1024；摘要用途输入/输出为123546/6502。这里只说明共享函数的派生结果，不在mini-agent配置另存一套手写默认数值。若mini-agent单次任务不需要摘要，不为用完分配比例而额外发起摘要；摘要用途额度只在对应流程实际存在时消费，不能挪来冒充正常输入容量。

普通调查与轨迹采集使用上述模型/设备配置；RL的run_training_cli也接受--mini-agent-model、--mini-agent-context-window-tokens、--mini-agent-gpu和--set。RL本地mini-agent由rollout启动器在独立专用GPU启动vLLM服务，工作进程只通过本机API请求；GPU不得与train/rollout卡重叠。train与rollout须选择一致mini-agent模型配置。

mini-agent任务是临时筛选，不需要复制主Agent的长期案件、记忆和调查循环。其跨批次进度、已选引用和必要边界信息由tool_route保存；这些内容一旦进入请求，同样计入输入预算，不能随着批次增加无限累积。

### 12.3 两端容量限制与分页

需要同时控制两个独立边界：给mini-agent的候选批次不能超过mini-agent输入额度；返回给主Agent的原文不能超过主Agent本次结果页可用额度。两者不是同一个上限。mini-agent只输出少量选择索引，并不意味着它选中的原始内容同样小。

| 阶段 | 规则 |
|---|---|
| 原工具读取候选 | 使用原查询索引、分页/批量读取，不先无限展开整次返回；原查询范围保持不变 |
| 组装mini-agent请求 | 用mini-agent实际分词器和适配模板计完整输入；按剩余额度组批，需求和范围开销不可忽略 |
| 单条材料已超过输入额度 | 明确返回长度限制，要求缩小原查询或工具候选页；不截字符串、破坏对象或静默丢字段，也不自动改写原工具读取范围 |
| mini-agent输出 | 使用独立派生的输出上限；截断、非法索引或不完整JSON不算成功选择，走有界纠正/失败流程 |
| 提取选中原文 | 由程序提取原始语义单位；形成有界交付页，按主Agent实际分词器估算/计数，而不是使用mini-agent的token数 |
| 选中内容超过主Agent页额度 | 分页交付已选原文，保存剩余选中引用；不重新让mini-agent改写原文，也不删去事件端点来挤预算 |
| 已选内容尚未交付完 | 优先交付缓存中的选中页，之后才处理原工具的下一候选页 |
| 达到候选页边界/总用量限制 | 每次交付保留冻结查询的续读位置；没有累计输入用量上限 |
| 主Agent原文回读 | 同样遵守其输入/结果页额度和原始分页语义，不因是直接路径而允许无限正文 |

主Agent传本工具的`page_token`即可继续；程序内部区分“尚未扫描的候选”“mini-agent已选但未交付的原文”“主Agent已经看到的内容”。父工具的连续输出页可以承载这些状态，但不能将它们合成一个虚假的阅读覆盖范围。跨批次选择结果主要以引用保存，不把所有已选原文再次复制进下一次mini-agent请求。

先使用已有结果序列化/分页信息及共享请求计数流程；不得为了估算批次大小在每轮重新扫描全部记录或增加逐事件审计。一个无法交付的巨大状态字段首先要修正状态投影，不用额外mini-agent调用掩盖。

### 12.4 GPU选择与服务生命周期

自管本地mini-agent必须显式消费`--mini-agent-gpu`，不能继承“所有可见GPU”或自动寻找空卡。主Agent及mini-agent各自的`vllm.tensor_parallel_size`决定分片数，运行时卡列表决定物理放置与内部编号。独立共享服务由`serve-model`明确选卡，调查客户端省略mini-agent选卡，不加载第二份权重。启动器只处理本次明确指定的角色设备；用户白名单不包含某张指定卡时，启动前报错，不自动扩大范围。

主Agent和mini-agent模型、设备、服务配置完全可复用时，可以共用同一个vLLM服务，按各自请求额度串行调用并分开记录用量；同模型只是不充分条件，不能忽略tokenizer、适配器和实际服务容量差异。不同模型或不同设备使用各自服务。指定同一GPU不代表自动有足够显存：若需两个服务，还须明确各自显存配置和检测器余量，不能通过串行请求假装两份常驻权重不占显存。服务策略已确认：冻结policy（除派生max_tokens）及设备相同、现有服务容量足够时复用；否则独立启动。RL使用上述独立服务路径。

跨普通实验共享4B时使用独立服务端点，而不是让其中某个调查持有另一个调查依赖的服务。两个客户端分别保存消息、种子序号、筛选进度与用量；结束或恢复其中一个不关闭服务。独立服务日志在服务所属实验的`runtime/services/mini-agent/`，普通调查重置不删除它。具体三卡启动、并发与恢复命令见[开发说明](development.md#三卡双实验与共享mini-agent)。

mini-agent推理参数沿用所选模型配置，可用`--set mini_agent.policy.generation_options.<字段>=<值>`覆盖已有字段。筛选请求关闭thinking，需要支持该开关的模型。

API mini-agent使用所选模型已有国内端点及凭据配置，不使用GPU；原工具/检测器仍使用原执行设备，不因mini-agent选择另一张卡而迁移。check-model应分别检查主Agent与mini-agent，全部通过再启动正式调查。

### 12.5 实验根目录与角色产物

实验根保持`outputs/<dataset>/agent/<exp_name>/`，绝不改成`outputs/<dataset>/mini-agent/`，也不另造一份实验。目录复用现有`MethodPaths(实验根, 角色)`的分类规则，只改变类别目录下的角色名。

```text
outputs/theia_e3/agent/qwen35_27b_128k_tc_26120202/
├── results/
│   ├── agent/                 # 主Agent配置、检查报告等
│   └── mini-agent/            # mini-agent有效配置、检查报告、资源/筛选汇总
├── traces/
│   ├── agent/calls/win-XXXXXX/
│   └── mini-agent/calls/win-XXXXXX/
├── runtime/
│   ├── agent/                 # 主调查检查点及执行设备
│   ├── mini-agent/            # 模型运行信息、筛选进度检查点及执行设备
│   └── environment/           # 原共享调查环境，不复制给mini-agent
├── logs/
│   ├── agent/
│   └── mini-agent/
└── predictions/
    ├── agent/                 # 主Agent正式调查与告警输出
    └── mini-agent/            # 筛选结果输出，仅在有对应产物时生成
```

服务器示例路径因此为`/data1/lexinLi/APTDetectionAgent/outputs/theia_e3/agent/qwen35_27b_128k_tc_26120202/traces/mini-agent/`。本地、主机、容器路径继续通过现有路径配置解析，不把该绝对示例写成新默认值。

“结构与主Agent一致”指分类目录、按窗口组织的调用记录、配置/检查点/日志的职责一致，不为mini-agent伪造案件或告警。`predictions/mini-agent`只承载选择结果和来源，不输出具有主Agent调查含义的恶意节点预测。具体文件名与已有通用记录格式对齐；不复用含义不符的调查完成判定。

mini-agent每次模型请求具有独立调用编号，并关联主Agent决策、父工具调用、候选来源、需求和批次。窗口编号沿用父调查，多个筛选请求不能覆盖同窗文件。主记录保存来源引用和最终交付，子记录以parent_call_id反向关联父工具调用，mini-agent记录自己的真实输入、选择输出、错误、用量、模型和设备信息；不把完整子轨迹再复制进主context。

冻结配置的权威来源和mini-agent角色配置展示应由同一解析结果生成，恢复不得任意选择其中一份。模型检查、正式run初始化、清理和resume必须同时识别两种角色；清理仍局限同一实验内的相应类别，不能扩大删除根目录、旧实验或共享环境。检查成功的模型服务若正式run需要重启，生命周期必须明确记录，不能把配置检查等同于完整调查成功。

### 12.6 显示、恢复、用量和学习

主Agent界面显示原始内容、需求、阅读范围、是否处理完成及回读/续读参数，不显示内部局部索引、服务器路径或mini-agent隐藏思考。日志显示源工具、批次进度、选中量、输入输出token和耗时；完整调用材料保存引用，不连续打印大批原文。

有效原工具调用仍计一次主Agent工具调用，其内部mini-agent模型请求不伪装成额外主Agent调查决策。mini-agent请求次数、token、耗时和重试在独立角色产物中记录，并纳入实验总开销。原工具事实读取和筛选完成状态分别记录，筛选失败不能否认原查询已经执行，也不能登记未展示证据。

主调查检查点在完整父工具调用后保存或引用路由配置、候选来源与可见边界、需求、已完成候选页、已交付成员、工作集引用和当前摘要；mini-agent角色检查点保存同次处理状态和模型状态引用。两者必须对应同一已提交阶段，不各自从互不一致的“最新文件”恢复。恢复复用父工具已经提交的成功结果；检查点边界保持完整工具调用，页内中断将重做当前未完成候选页，不承诺精确恢复未提交批次；不重新查询未来范围。

SFT使用主Agent当时真实输入，mini-agent请求不作为主Agent生成目标；RL rollout和从中间状态重跑复用同一路由、模型配置、用量与恢复规则，不事后回填筛选或记忆。mini-agent本身不额外开展SFT/RL。

## 13. 已确认实现与验收范围

本方案明确的方向：原工具名不变；筛选操作必填information_need；程序控制开放；mini-agent只选材料；原文由程序组装；精确读取直接返回；所有正文可退出context并有实际回读入口；一份滚动摘要。

已确认并接入：mini-agent模型须显式选择，GPU和context总容量由命令行控制；预算派生函数共用、输出比例独立；同实验根下按角色存放产物；兼容服务复用；RL本地mini-agent使用独立专用GPU服务；候选按现有工具页处理；保留/释放与结果原文回读均有实际入口。具体实验模型及显存配置由运行命令选择，不代表已完成GPU实测。本文不授权修改服务器。

本地验收覆盖以下合同；历史失败实验按原源码离线核对，不能使用新检查点合同恢复旧实验。真实模型筛选质量和完整调查仍需新实验验证：

1. 路由表每个操作的schema、实际执行分支和可观察结果一致；直接分支不误调mini-agent。
2. mini-agent看到实际内容；主Agent收到节点/事件原文及必要端点，分数和统计语义不变。
3. 查询范围、子阅读范围、主展示范围不混淆；空候选、未选中、未处理和处理失败可区分。
4. 未选中原文、旧筛选结果和移出context的材料都能通过返回的入口读回；续页不扩范围。
5. 巨大唤醒ID列表不再通过memory视图重复进入context；context中只有一份滚动摘要。
6. 恢复前后材料身份、进度和主输入一致；子调用用量、错误反馈、GPU限制与学习轨迹实际消费闭环。
7. 使用有明确调查目标的片段比较直接阅读与筛选，检查关键证据和反证是否丢失，不能只以压缩比例或训练loss判断正确。
8. mini-agent模型、GPU和context命令行参数均到达实际消费者；不同容量独立派生绝对预算，不继承主Agent过大的显式上限；两端分页都满足各自模型的实际模板计数。
9. 所有角色产物位于同一`outputs/<dataset>/agent/<exp_name>/`内，mini-agent写入分类下的mini-agent目录，主Agent产物不被覆盖；设备白名单、模型检查、服务清理和恢复链路完整。

验证优先使用已有一次性产物和批量统计，不新增逐节点/逐事件的热路径检查或非核心公开审计脚本。历史实验保留原源码与冻结配置；新协议不能覆盖解释旧产物。

## 14. 2026-12-02生命周期修正与验收入口

本节对应真实调用入口；验证范围及尚未验证的环境见文末，不以文档声明替代测试。案件目录及全文索引复用case_view，只输出保留材料计数和read_memory(operation=materials)入口；显式materials读取按原保留页分页，可按record_ids选择，同一记录多页不会被合并成未读整卡。按所选成员释放，任务切换只改变展示资格，不删除来源。

检测器导航仅展示查询、记录和分页定位；与当前结果的重叠用节点/事件数量表达，不输出逐成员关联清单。context按read_memory页额度展示，并发放真实detector_queries续页；read_memory(operation=detector_queries)可显式读取历史导航。完整原始成员继续通过read_records读取。

完整主调用的提交顺序为：模型返回→登记实际展示→校验和事务预演→提交memory→执行工具→接收证据/更新焦点任务→记录查询→关闭决策轨迹→保存主检查点（含memory、environment、主模型和mini-agent状态）。成功advance_time先保存pending_advance检查点，再开放下一窗、匹配唤醒并保存window_start检查点。页内筛选不单独提交。恢复只使用主检查点引用的子状态，归档未提交尾部；同窗已提交调用不重做。

新实验默认主Agent262144、mini-agent131072；容量可独立覆盖，输出比例独立。既有实验保留其冻结容量。检查点合同6.0拒绝旧形状混入；旧实验使用精确历史源码。

本地验证已覆盖真实APTDetectionAgent.step、ActionValidator、环境工具执行、MemoryController事务与实际JSON检查点写入：连续工具调用后检查提交序号/计数；制造主/mini-agent未提交尾部后重新装配恢复，确认context一致且已提交筛选不重做；在advance_time提交与开放下一窗之间中断，确认pending_advance恢复不重做工具；累计摘要替换后随下一完整调用提交、恢复只保留一份活动摘要；已结束错误调用的显式resume保留原成本并进入后续决策。模型响应与外部检测器数据源使用本地替身，不代表真实模型质量、服务器GPU性能或完整RL训练通过。

压缩后重建与首次构建使用同一分页路径，避免历史缩短后却因关闭工具结果分页而停止。历史查询保留实际raw_read入口；导航的原查询页元数据不登记为本轮已读原文。

截至本次本地验证，11项生命周期/恢复回归通过，包括共享模型服务的主/mini-agent请求序号恢复；另有工具协议、路由、GPU限定和原生SFT/RL模板回归通过。共享服务时只在主policy快照保存请求序号，子状态不重复覆盖。

## 已落实的候选页与中断恢复

语义筛选候选页只按mini-agent实际输入token容量动态组装，不设置固定候选条数上限；底层按tool_limits读取块，完整请求装得下就继续合并下一块。下一块超预算时通过查询续页继续，精确读取和主Agent原文回读保持原tool_limits。查询续页恢复原information_need、查询参数、读取粒度及可见边界。

筛选页内成功批次保留索引和processed进度。后续批次失败时仍交付已选原文，标记selection_complete=false；resume_selection或结果页next_page_token恢复当前页，source_continuation进入下一查询页，raw_read回读已取得的原文。这三个入口不能混用。父检查点持久化selection_progress；恢复当前页不重新筛选成功批次。原始查询的下一页不因本页mini-agent完成而自动读取。

请求过长时分别检查空候选请求和单候选请求。前者提示缩短需求或查询范围，后者标出冻结来源页中无法完整筛选的候选位置，交主 Agent 通过 `raw_read` 核对。已完成批次继续有效。格式纠正优先附加错误说明，装不下附加消息时使用原系统模板中的格式要求重新尝试，重试次数沿用既有配置。


## 2026-12-06：1206 进程概览与冻结分组

本次保留现有 11 个工具名，在 query_entity_events 增加 operation=overview；read_records(result_ref) 共用分组原文读取，启用 mini 时额外传 information_need 才触发全组相关性筛选。不增加 process_overview 等公开工具名，它们只是实现函数。

调用链为 registry → query_graph → process_overview → DatasetAdapter.process_activity → group_page；筛选链为 ToolRoute.invoke → select_group → select_batches → group_page。后端按对端节点、关系、方向计数，保存首末时间及按 (event_ns, edge_id) 排序的首个原始事件。children 仅包括向外 EVENT_CLONE；不是全部进程间关系。flows 按原始 netflow UUID 区分，不合并端口或掩盖 NA。files 同时提供逐关系子组。成员按原始 UUID 排序，操作按关系、方向排序。

分组冻结查询范围、可见边界、序号和完整成员。首次展开 flow_distribution 通信目录，原始 flows 和其他组返回定位与全量统计；统计不代表主模型已经阅读所有成员。分页单位是 counterpart 成员，不是事件。无 information_need 的读取不调用 mini；筛选只投影原始成员，不改写事实，不判定恶意。原始组和筛选组使用不同定位，筛选中断保留成功批次，已有选中列表不原地改变。展示裁剪继续绑定同一个冻结列表。旧 events/neighbors 的查询、样例顺序和页合同保持原实现。

overview_groups 保存于同次调查的环境状态中；当前1206没有完整调查恢复入口，本次不新增无人消费的恢复字段或宣称提供断点恢复。实际交付的页和 mini 请求仍由原 trace 路径记录。新工具协议不回写历史实验；训练导出使用实际请求中注册的 schema 和原始工具消息，不添加第二套工具协议或编排框架。

依据：Anthropic 2025-09-11《Writing effective tools for agents》，Choosing the right tools、Returning meaningful context、Optimizing tool responses、Running an evaluation：https://www.anthropic.com/research/writing-tools-for-agents 。沿用按调查问题设计返回、限定职责和真实任务评价；具体 APT 分组及冻结分页为本项目实现。DuckDB arg_min 使用显式复合排序键，避免同时间事件的样例由执行顺序决定：https://duckdb.org/docs/stable/sql/functions/aggregates 。

2026-12-06 后续已实现：events/neighbors 增加 peer_node_uuids 硬过滤；正常画像改为一次完整统计；通信目录按原始地址和目的端口汇总，并保留原始流节点下钻。仍不通过强制降低 mini 保留比例解决检索问题，未删除工具。


## 2026-12-06：精准检索与通信目录

`peer_node_uuids` 仅用于实体 events/neighbors：outgoing 为 node_uuid→peer，incoming 为 peer→node_uuid，both 为二者并集，自环不重复计数。schema、工具参数、计数、邻居汇总与稳定事件分页共用 DatasetAdapter._event_filter，过滤发生在 mini 之前。UUID 指原始节点，不是网络地址。省略参数保持原范围；空数组不属于公开合法输入。

`compare_normal_profile` 使用 outgoing_profile 一次按原始目的索引及关系聚合，按频次计算 event_count、fanout、rarity 和 destination_novelty，缓存同范围的统计。rarity 使用与正常参考训练相同的关系频次加权公式，与逐事件浮点累加可能有尾数差异。移除 profile_event_read_limit 和分页请求分支，不保留无人消费的旧配置。processed_events=total_events、truncated=false 表示已统计全范围；参考缺失、特征不可计算及查询时长不匹配仍由 compare_reference 判定不可比较。该统计卡不携带未展示的原始事件ID，事件明细通过已有查询工具读取。

`flow_distribution` 是 overview 的通信目录，不是新工具或新的实体类型。目录按原始 src_addr、dst_addr、dst_port 的精确值分组，按规范JSON键稳定排序；不规范化缺失值、NA或端口，不把图事件方向改写为网络连接方向。每行显示原始流节点数、事件数、首末时间及按关系/方向的统计，并返回 member_read。member_read 使用 read_records 读取冻结的原始UUID、完整网络属性和代表事件；原始 flows 定位仍可直接读取。

目录页、原始成员页和 mini 筛选命中共用 group_page 及既有游标。目录只返回 distribution，不生成虚构的EvidenceCard或节点；下钻的原始成员才生成证据卡。mini 对目录的候选单位是通信组，对原始成员的候选单位仍是节点。展示裁剪保留目录续页，未显示的成员不能当作已经进入模型输入。read_records 仅能读取数据集提供的证据元数据，不能返回 XML 等文件的字节内容。

设计依据沿用 Anthropic《Writing effective tools for agents》(2025-09-11) 中按问题选择工具、明确职责与返回有效上下文的原则；SQL采用DuckDB已有GROUP BY/count/min/max机制及原始索引映射，不接入新的Agent框架。正常训练参考和检测器未改；工具schema变化会自然进入新运行的模型请求和训练轨迹，旧实验仍用其冻结源码读取，不把旧分页参数加入新协议兼容分支。


调查笔记和任务来源可引用已展示的成功查询，例如 `{"query_ref":"CALL-000181"}`。可用 `read_memory(operation="query_receipt", query_ref=...)` 读取原查询及其已展示的返回。引用仅说明该次查询的实体、时间、关系、筛选和分页范围。当前页为空或没有异常候选不能证明整个时间范围没有事件。恶意告警仍需引用已展示的 EV。正常画像参考可用性见公开状态的 `schema.normal_reference_available`。

进程 overview 仅适用于 subject，file 和 netflow 可使用 neighbors 或 events。异常详情的 score_target 标明评分粒度和原始对象，本页事件还会展示交互对端。模型工具参数从严格执行合同派生，记忆操作显式选择 operation，批量推进的每一项并列提供 tool_name 和 arguments。


调查工作视图按发现维护笔记，同一结论仅扩展已验证范围时按原 note_id 修订，历史版本由既有记录保存。已释放窗口的判别问题保持 ready，只有依赖未来数据的任务才进入 waiting。后续平静窗口不能关闭历史链条缺口。

完整筛完的来源页通过 selection.excluded_event_counts 报告被排除的逐事件候选关系和数量，仅报告非零项。分组、邻居和异常卡的单位不同，不换算成原始事件数。中断页保留进度与 raw_read，续读完成后按整页计算。

告警复核读取当前数据能力和所引交付。每个未获支持的节点返回 gap_type：queryable 表示可查询，uncited_record 需要已知记录定位，unavailable 表示数据源不提供。复核看不到完整查询史，不能断言从未查过。按节点反馈后仍按原事务原子提交。

告警复核提示词统一位于 `apt_detection_agent/prompts/alert_review.txt`，由 `ContextBuilder.build_alert_review` 通过缓存的 `load_prompt` 加载，响应合同继续由上下文构造器根据实际提案派生。


复核模板按证据边界、参与判断、缺口处理和决策输出组织。每个问题增加 issue_type（participation 或 claim_precision）和 next_step。事实措辞过度须指出可支持的替代表达；不可取得的遥测须给出降格主张、现有审计替代观察或保留假设的出口。复核请求传入本次注册表的实体查询、记录读取、记忆读取和实体搜索合同，避免自行编造参数名。原子提交规则仍适用，措辞修正也由主模型重提。

任务完成指引要求核对目标范围与已查成员、剩余分页和未决分支。因果链可支持协同参与者，不要求各节点重复同一攻击行为，也不按父子关系自动判恶意。上述为通用规则，不使用实验节点、地址或标签。
