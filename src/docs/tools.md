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
| timeline | node_uuid，可选 time、peer_node_uuids、direction、relation_types | 硬过滤后的原始时序事件，按配置页大小（默认 100）直接分页，绕过 mini。 |

time 默认当前窗口，显式范围遵守左闭右开、源日期和冻结可见边界。写入者目录保留真实时间，不把执行后写入自动解释为执行来源。通信分布按 src_addr、dst_addr、dst_port 分组，保留原始进程、流 UUID、源端口和操作。目录统计及代表事件不是完整时间线，不推断内外网或恶意性。

## 精确回读

read_detail 只接受单个 ref，复制返回的 read、member_read 或 next_read。

| ref.kind | ref.id 的来源 | 附加字段 |
| --- | --- | --- |
| record | 已返回 EV/ANOM ID | 无 |
| event | 已观察事件 ID | 无 |
| group | 冻结成员组或 mini 原始结果定位 | 无 |
| page | read_detail 返回的分页游标 | 无 |
| fragment | 已返回 JSON 分片定位 | 可选 path 和 offset |

fragment.path 使用对象键或零基数组索引；offset 为序列化 JSON 的零基 Unicode 字符位置。跟随 next_read 直到完成。读取元数据和事件，不提供文件字节、网络正文或信誉。

窗口打开时已在 `detector_discovery` 展示的跨检测器重合节点与各检测器首条节点自动进入可见观察集合，首步即可直接调用 `query_detector`（含定向 `node_uuids`）。精确回读、实体组合目录与 timeline 均绕过 mini。使用 `read_detail` 展开含原始事件或实体的 `ANOM` 记录时，同步生成可引用的 `EV` 证据卡。成员实际展示后才进入可引用集合，后台保存与目录计数不构成已展示证据。续页冻结原查询范围、可见边界和顺序。发现、狩猎、属性搜索和记忆列表仍使用各自 page_token-only 续页；read_detail 的 page 引用用于其自身回读分页。

## 调查记忆

read_memory operation=evidence 按 node_uuid 搜索已保存 EV 成员。可选 time 和 relation_types 只约束事件匹配；省略筛选时包括已存实体属性、邻居摘要和事件。匹配集合冻结后分页，不新查数据源，不调用 mini。

案件、任务、材料、查询回执和全文检索继续由 read_memory 提供。检索命中是定位，需读取原始材料才能引用未展示内容。来源仍使用 record_id/query_ref；结构化 ref 仅表达读取动作。

## mini 与原文

启用 mini 时，检测器发现、属性搜索和事件狩猎要求完整 information_need；定向分数、实体组合查询、timeline 与精确回读直接执行。mini 批次对重复实体去重为 `entity_catalog`，单批最多选出 `record_members_per_page` 条最相关候选，保留原始入口、候选范围、阅读进度和遗漏信息。筛选未返回不证明源数据不存在。

源分页、mini 处理与主模型展示分别记账。合页沿用现有 token 容量规则，未新增筛选阈值、扫描上限或模型预算。

同一需求、硬范围、来源页和冻结可见边界的筛选已完成时，再次调用返回 `RESULT_REUSED` 回执，保留原结果定位、来源覆盖、处理进度和完整 `source_continuation`，不重复交付正文、不重新调用 mini、不自动推进来源游标。顶层动作反馈同步使用该原因码。空选择同样可复用；未完成的筛选仍走既有继续处理路径。原始成员继续通过 `raw_read` 回读。来源续页必须复制返回工具名及完整参数对象，不能混入初始查询字段，也不能用回读已产出的成员代替来源翻页。

重复通信数量沿用 `process_overview` 的既有按对端、方向和关系聚合，以及通信分布的成员下钻。统计计数表示实际发生的事件次数，不把不同事件 ID 合并成同一事件；需要时间顺序时使用硬过滤的 timeline。

业务合同继续要求 `information_need` 含非空白字符。集中生成适配器对 `pattern=\S` 字符串移除生成端的 pattern/minLength，避免 XGrammar 0.2.9 将该模式生成为单字符或将带长度约束的字符串转义错误排除；接收端仍校验原合同。其他模式不改写，未添加长度阈值或字母到自然语言的映射。

## 恢复、复核与训练

环境保存 overview_groups、page_queries、page_keys；记忆保存分片及展示回执。恢复延续冻结状态，不以新窗口重新解释旧查询。超限上下文提供 fragment 引用。reviewer 的 query_contracts、目录读取动作及建议动作 schema 来自当前注册表。

SFT/RL 共用工具合同、模型适配及状态消息。旧 trace 不作为新合同可直接执行的动作。注册、返回入口、校验、执行、mini、复核和训练同步迁移。

## 验证范围

回归覆盖公开 schema、旧参数拒绝、mini 开关、四种操作、五类引用、已存证据搜索、分页与跨窗冻结。原始统计和代表事件以冻结 Parquet 与真实 trace 对照。语法、工具运行、完整模型实验分别报告；离线通过不代表检测效果提升。独立回归脚本和结果保存在开发目录，不进入发布源码。

### 切窗与未决处置

`advance_time` 的公开参数不变。运行时先预演 updates，随后检查全部当前可执行的开放动作义务，并对本轮有非告警调查变化的未关闭案件统一执行独立处置复核（纯告警发布/更新/撤回由告警复核负责，不触发处置复核）；无需主模型先写 benign 笔记或创建任务。正常覆盖不足不要求全部翻页。拒绝后执行反馈里的有界动作，或完成/明确取消任务后调用 `manage_case(operation="close", outcome="inconclusive", conclusion=..., sources=...)` 显式延期，再推进；该案仍有活动告警时须先撤回，否则 close 返回 STATE_CONFLICT。延期不等于良性结案，义务仍提供回读/重开入口。允许开放案件交接不产生良性标签。

处置失败使用 `DISPOSITION_REVIEW`；服务或生成失败使用 `DISPOSITION_REVIEW_UNAVAILABLE`，不伪造缺证原因。相同状态复用有效裁决，生成失败不缓存为证据判断。

已确认的补充语义：良性排除义务建立后出现通过告警复核的有效告警，切窗（或再次良性结案）可重审原义务。账本保存具体告警版本的复核凭据；仅有 active 状态不构成凭据。复核必须在 release_obligations 中明确列出不再影响结论的义务、理由和已展示来源，状态保存为 waived，区别于实际执行后的 resolved。仍有必要的义务继续保留；同一已复核告警不反复触发重审，纯摘要修改沿用原参与节点批准身份。独立发布有效告警不额外经过这道处置门控，旧义务在下次切窗检查；混合提交仍保持原子性，失败不能把尚未提交告警支持的豁免写入真实状态。
