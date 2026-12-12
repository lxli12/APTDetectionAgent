# 调查工具合同

模型可见 schema、执行器和输出合同由 environment/tools/registry.py 单一注册。工具保留 query_detector、query_entity_events、read_audit_events、search_observed_entities、read_memory 和控制入口；精确回读统一为 read_detail。旧读取工具、正常画像比较和专用参考生成流程已删除。历史实验使用归档源码恢复，新接口不接受旧参数别名。

## 发现与狩猎

query_detector 发现指定检测器的冻结线索；提供 node_uuids 时精确返回这些实体的分数与状态，不筛除低分或不可评分实体。不同检测器的粒度和评分保持原定义，不融合分数。

search_observed_entities 按公开属性名和值精确匹配，并限定请求时间内存在可见活动的实体（默认每页 100）。read_audit_events 按时间、关系、实体类别和已有网络条件检索时间线（默认每页 100）。二者独立，均不能用自然语言代替硬过滤。已知事件通过 read_detail 精确读取（默认每页 50 成员）。

## 实体调查

query_entity_events 提供四种操作。

| operation | 输入 | 结果与边界 |
| --- | --- | --- |
| process_overview | 进程 node_uuid、可选 time | 完整子进程、文件、通信分布；首屏附带 `files/EVENT_EXECUTE`、`writers` 与 `children` 的有界预览，执行文件写入者另查已释放历史并返回 writer_lookup_range。 |
| file_lineage | 文件 node_uuid、可选 time | 写入者与执行者分别聚合；从每个执行者首次匹配执行起统计双向通信，不展开事件组合。 |
| flow_peers | flow node_uuid，或 dst_addr 与整数 dst_port；可选 time | 完整参与进程目录、方向、计数、首末时间和原始流定位。 |
| timeline | node_uuid，可选 time、peer_node_uuids、direction、relation_types | 硬过滤后的原始时序事件，按配置页大小（默认 100）直接分页，绕过 filter agent。 |

time 默认当前窗口，显式范围遵守左闭右开、源日期和冻结可见边界。写入者目录保留真实时间，不把执行后写入自动解释为执行来源。通信分布按 src_addr、dst_addr、dst_port 分组，保留原始进程、流 UUID、源端口和操作。目录统计及代表事件不是完整时间线，不推断内外网或恶意性。

## 精确回读

read_detail 只接受单个 ref，复制返回的 read、member_read 或 next_read。

| ref.kind | ref.id 的来源 | 附加字段 |
| --- | --- | --- |
| record | 已返回 EV/ANOM ID | 无 |
| member | 节点证据结果 `citable_evidence` 返回的原始 EV ID | `member` 对象含且仅含 `event_id`、`node_uuid`、`neighbor_uuid` 之一 |
| event | 已观察事件 ID | 无 |
| group | 冻结成员组或 filter agent 原始结果定位 | 无 |
| page | read_detail 返回的分页游标 | 无 |
| fragment | 已返回 JSON 分片定位 | 可选 path 和 offset |

分页结果中的 `page_status="last_page"` 表示这次查询已到末页。它不保证此前所有成员均已展示，也不代表调查已经完成。还有后续内容时，复制当前结果中的 `next_read` 原样调用；不要自行增加偏移。上下文裁剪保留最新页的范围、续读动作和纠错反馈。若看到 `records_deferred`，可通过正文的分片入口读取该页内容，无需重新发起来源查询。 游标仅用于导航，不可填入来源的 `record_id` 或 `query_ref`。

fragment.path 使用对象键或零基数组索引；offset 为序列化 JSON 的零基 Unicode 字符位置。跟随 next_read 直到完成。读取元数据和事件，不提供文件字节、网络正文或信誉。

窗口打开时已在 `detector_discovery` 展示的跨检测器重合节点与各检测器首条节点自动进入可见观察集合，首步即可直接调用 `query_detector`（含定向 `node_uuids`）。精确回读、实体组合目录与 timeline 均绕过 filter agent。使用 `read_detail` 展开含原始事件或实体的 `ANOM` 记录时，同步生成可引用的 `EV` 证据卡。成员实际展示后才进入可引用集合，后台保存与目录计数不构成已展示证据。续页冻结原查询范围、可见边界和顺序。发现、狩猎、属性搜索和记忆列表仍使用各自 page_token-only 续页；read_detail 的 page 引用用于其自身回读分页。

`detector_discovery.first_candidate` 是候选预览，提供分数、节点和当前窗的 `inspect` 调用。启用 Filter Agent 时，此调用包含发现查询所需的 `information_need`。使用实际交付的 `ANOM` 记录 ID 回读或引用证据。交接摘要保留该窗候选范围和查询进度。

`query_entity_events(operation="timeline")` 重查已真实完整交付的同一冻结查询页时，返回 `RESULT_REUSED` 回执，不重新读取事件或增加证据覆盖。若有下一页，复制回执中 `page.next_read` 的工具名及完整参数对象，只传 `page_token`。未完整交付的页仍可读取，变更查询范围或筛选条件会建立新的查询。复用回执不会清零循环计数。

## 调查记忆

`read_memory(operation="evidence")` 按 `node_uuid` 搜索已保存的 EV 成员。`time` 和 `relation_types` 可选。省略这两个条件时，结果可包含已存实体属性、邻居摘要和事件。默认精确分页。Filter Agent 启用时，可显式传入 `information_need`，在同一冻结匹配集合内筛选相关成员。筛选结果保留原始 EV 引用及可用的原文回读入口和来源续页。空筛选结果只表示本批未选出匹配需求的成员。

旧工具正文从主调查或摘要输入裁剪后，仍可按 `EV` 原文入口读取。历史动作提供 `query_ref` 时，可以用 `read_memory(operation="query_receipt", query_ref=...)` 恢复当时已交付的结果。筛查续跑、下一来源页和原页回读各使用其返回的参数。覆盖范围以实际交付回执为准。

`observation.payload.citable_evidence` 只列当前请求节点在本次实际交付的成员。每条 `read_detail` 动作的 `ref.id` 是可用于告警 `sources.record_id` 的原始 EV ID，`ref.member` 精确定位该成员。判断节点角色仍须查看证据内容。告警引用被拒绝时，反馈提供出错节点和来源，并优先给出提交来源或案件材料中已经展示的可引用 EV。缺少适用引用时，反馈给出按节点回读入口。

## 告警提交与纠错

每个独立攻击事件用 `manage_alert(operation="publish")` 发布一条告警。不同事件可以共享实体。同一事件使用原 `alert_id` 更新，通过 `upsert_nodes` 补充或修订，通过 `remove_nodes` 移除。每个节点列出 UUID、理由和包含该节点的已展示 EV。一个事件支持两端的攻击角色时，两端分别列入 `nodes`，可以共用理由和 EV。

提交后，程序从告警引用的证据边中提取一端已入选、另一端尚未入选的 UUID。存在候选时，`cited_endpoints_outside_nodes` 按关系分组，`report_scope` 提示核对范围。展示上限沿用 `read_detail.record_members_per_page`，截断时回执注明范围不完整。批量提交通过 `alert_reports` 返回各告警回执。只有模型提交的节点进入预测集合。

纠错字段使用从零开始的数组下标，例如 `action.arguments.upsert_nodes[0].sources`。按提示修正来源并保留已有的有效条目。`CALL-` 标识用于查询回执，`record_id` 使用实际记录 ID。复核动作校验失败时，反馈定位到对应案件及义务。预算允许时，重试携带上次可解析的复核结果和纠错提示，空间不足时仅追加提示。

如果 `advance_time.updates` 携带无法解析的 JSON 文本，反馈会标明语法错误和字符位置。数组内项目不符合工具合同也会指出失败字段。两种情况均可逐条提交待执行的更新并核对回执，调查完成后用空参数调用 `advance_time`。

案件、任务、材料、查询回执和全文检索继续由 read_memory 提供。检索命中是定位，需读取原始材料才能引用未展示内容。来源仍使用 record_id/query_ref；结构化 ref 仅表达读取动作。

## filter agent 与原文

启用 filter agent 时，检测器发现、属性搜索和事件狩猎要求完整 information_need；定向分数、实体组合查询、timeline 与精确回读直接执行。filter agent 批次对重复实体去重为 `entity_catalog`，单批最多选出 `record_members_per_page` 条最相关候选，保留原始入口、候选范围、阅读进度和遗漏信息。筛选未返回不证明源数据不存在。

源分页、filter agent 处理与主模型展示分别记账。合页沿用现有 token 容量规则，未新增筛选阈值、扫描上限或模型预算。

同一份冻结筛选结果的首段和 `read_detail` 续页合并已展示区间。筛选中断后，`resume_selection` 沿用原来源页，并只交付本次新选中的成员。各次生成的冻结结果独立记账。最后一次筛选完成后，较早结果中尚未交付的成员仍须补读；完整回读同一冻结原始页也可以结清该来源页对应的读取义务。

同一需求、硬范围、来源页和冻结可见边界的筛选已完成时，再次调用返回 `RESULT_REUSED` 回执，保留原结果定位、来源覆盖、处理进度和完整 `source_continuation`，不重复交付正文、不重新调用 filter agent、不自动推进来源游标。顶层动作反馈同步使用该原因码。空选择同样可复用；未完成的筛选仍走既有继续处理路径。原始成员继续通过 `raw_read` 回读。来源续页必须复制返回工具名及完整参数对象，不能混入初始查询字段，也不能用回读已产出的成员代替来源翻页。

重复通信数量沿用 `process_overview` 的既有按对端、方向和关系聚合，以及通信分布的成员下钻。统计计数表示实际发生的事件次数，不把不同事件 ID 合并成同一事件；需要时间顺序时使用硬过滤的 timeline。

业务合同继续要求 `information_need` 含非空白字符。集中生成适配器对 `pattern=\S` 字符串移除生成端的 pattern/minLength，避免 XGrammar 0.2.9 将该模式生成为单字符或将带长度约束的字符串转义错误排除；接收端仍校验原合同。其他模式不改写，未添加长度阈值或字母到自然语言的映射。

## 恢复、复核与训练

环境保存 overview_groups、page_queries、page_keys；记忆保存分片及展示回执。恢复延续冻结状态，不以新窗口重新解释旧查询。超限上下文提供 fragment 引用。reviewer 的 query_contracts、目录读取动作及建议动作 schema 来自当前注册表。

SFT/RL 共用工具合同、模型适配及状态消息。旧 trace 不作为新合同可直接执行的动作。注册、返回入口、校验、执行、filter agent、复核和训练同步迁移。

## 验证范围

回归覆盖公开 schema、旧参数拒绝、filter agent 开关、四种操作、五类引用、已存证据搜索、分页与跨窗冻结。原始统计和代表事件以冻结 Parquet 与真实 trace 对照。语法、工具运行、完整模型实验分别报告；离线通过不代表检测效果提升。独立回归脚本和结果保存在开发目录，不进入发布源码。

### 切窗与未决处置

`advance_time.updates` 按顺序接受调查更新、告警更新和已有案件的结案。可在同批先完成任务再结案；开案、重开、更新案件问题仍使用独立调用。运行时先按顺序暂存 updates 涉及的记录，随后检查全部当前可执行的开放动作义务，并对本轮有非告警调查变化的未关闭案件统一执行独立处置复核（纯告警变更沿用来源和事务校验）；无需主模型先写 benign 笔记或创建任务。正常覆盖不足不要求全部翻页。拒绝后执行反馈里的有界动作，或完成/明确取消任务后调用 `manage_case(operation="close", outcome="inconclusive", conclusion=..., sources=...)` 显式延期，再推进；结案不改变告警状态。延期不等于良性结案，义务仍提供回读/重开入口。允许开放案件交接不产生良性标签。

处置失败使用 `DISPOSITION_REVIEW`；服务或生成失败使用 `DISPOSITION_REVIEW_UNAVAILABLE`，不伪造缺证原因。相同状态复用有效裁决，生成失败不缓存为证据判断。

### 冻结页与调查交付

成员页的后台范围与模型实际收到的范围可能不同。终端按同一调用编号记录这两个范围。后端一次返回 50 项而请求只展示 1 项时，续读位置按已展示成员前进。冻结分片的覆盖按引用、JSON 路径和字符区间记录。重复读取已完整交付的同一路径后缀会收到 `RESULT_REUSED`。连续原样调用不再携带相同正文，换到其他来源后仍可以精确回读。若完整正文仅含一条记录，反馈可附其 EV/ANOM 标识；只有原文给出、且环境曾签发的证据续页入口才会出现。

处置复核需要一个能改变判断的问题和对应动作。读取冻结成员组时，`source_subject` 指明该组的实际来源。系统根据冻结组与指定游标给出 `page_scope` 的成员起止位置，按展示回执结清这一个范围。调查仍可自行读取后面的页。已完全展示的页不能再作为新的必读义务。

已提供的 `attack_stage` 必须匹配枚举。若多写一个连续字母且删除后唯一匹配，拒绝反馈给出正确拼写，保留原节点、理由与来源。
