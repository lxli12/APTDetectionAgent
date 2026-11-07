# Memory：调查记录、事务与跨窗口检索

实现核对：2026-10-31。新合同采用五类高层调查操作；保留替换整个 Memory 的接口，不实现内部 M0–M4 变体。

## 1. 程序与模型的职责

| Harness 确定性维护 | 模型显式决定 |
|---|---|
| 收录观察、身份校验、去重、查询历史和版本 | 哪些线索构成案件、怎样解释证据 |
| 事务预览、原子提交、引用和状态检查 | 攻击/正常假设及其修订 |
| Trigger 索引、匹配、配额、案件调度 | 缺口、等待条件、恢复理由和调查选择 |
| 检索、上下文预算、持久化和恢复 | provisional nodes、结案及告警提交/更新/撤回 |

模型不重写卡片正文，不负责存储索引和去重。原始事实与模型解释分开；训练标签和评价奖励不进入调查 Memory。

模型接口采用唯一当前合同：`memory_ops` 的每项写 `operation` 与 `arguments`，各项引用进入 arguments；`update_case` 的引用位于每条 changes 内。harness 生成新记录 ID，已有记录更新仍须明确 ID；案件归属只在唯一时补全。内部规范化事务与模型提议职责独立，模型不填写内部路由。

## 2. 记录与投影

Observation Records 是已返回的 EvidenceCard、AnomalyCard、KnowledgeCard。重复读取保持原生产者身份；同 ID 内容变化会被拒绝。完整 ToolResult 存在独立原始对象中。

Investigation Records 保存案件、假设、缺口、告警及实体/候选视图的版本变化，带序号、来源、事件时间、前序 hash 和内容 hash。memory_records.rebuild_views 可从版本记录重建读视图；恢复校验投影和记录一致。Hypothesis 修订引用旧版本，不递归复制完整历史。

Execution Records 是 decisions、MemoryTransaction、工具执行、Context、错误及完成事件。Trigger 订阅记录保存版本和状态，反向索引与期限队列可重建。查询摘要从实际查询记录生成，不是模型凭空填写的“已完成工作”。

当前首版使用内存字典和 JSON Checkpoint；接口允许数据库实现提供自己的 preview/transaction/snapshot。逻辑分层不要求多个数据库。

## 3. 高层动作

| 操作 | 参数和含义 |
|---|---|
| open_case | 以此前已观察的证据或异常及实体建立案件。 |
| update_case | changes 使用判别类型：hypothesis、evidence_assessment、anomaly_assessment、provisional、knowledge；依据写在各项变化内。 |
| add_or_resolve_gap | add 描述问题、frontier、关系和等待条件；resolve 引用已有 gap_id 与解决证据。 |
| defer_or_resume_case | defer 说明理由和未来条件；resume 恢复等待案件；reopen 重开已关闭案件。恢复时取消原案件等待订阅。 |
| close_case | benign 或 inconclusive、理由及证据边界。等待条件由 defer 操作管理。 |

emit_alert/update_alert/retract_alert 保留显式输出合同。底层细粒度 reducer 为程序内部实现，不再出现在模型操作词表。merge/split 未开放到新版 Policy。

建立攻击假设时，同一事务后须存在竞争的正常解释，二者可暂为 open。benign 结案需要证据支持的正常假设；inconclusive 表示明确证据边界下无法判断；deferred 表示等待可描述的新信息。结案不代表 GT 正确。

## 4. Trigger

| 类型 | 模型表达 | 程序执行 |
|---|---|---|
| entity_activity | 已观察 node_uuid，可选 relation | 按新释放边的端点及关系匹配。 |
| attribute_match | 白名单 field 和具体 value | Harness 计算匹配 hash，按新活动实体属性匹配。 |
| time_deadline | 未来数据时间 review_at | 期限队列到期触发。 |

独立 relation 不再是模型可选类型。属性白名单使用实际节点字段：path、cmd、src_addr、src_port、dst_addr、dst_port；每个环境本身固定 partition/host。属性值无需模型计算 hash。

默认每案 32、每运行 4096 个活跃订阅，位于 components.memory.options.trigger_limits，可配置。超限在提交前拒绝新增，原订阅及 Memory 事务前状态完整保留。取消订阅后可重新激活；已命中订阅保持一次性状态，恢复不会重复命中。稳定 ID、版本、激活/结束时间和命中事件引用均保存。

Harness 为有效告警的 `predicted_malicious_nodes` 自动建立实体活动订阅（`anchor_nodes` 是其子集）。自动订阅与案件、缺口订阅共用每案／每运行配额；新增或更新告警导致超限时，整个 Memory 事务回滚，既有告警与订阅保持不变。订阅归属于告警 ID，不随案件调度状态变化而取消；撤回告警或移除关联实体会取消尚未触发的对应订阅。同一告警、同一实体沿用稳定订阅身份，遵循现有一次性触发语义，重复同步不会重复唤醒。

实体/属性使用反向索引，deadline 使用堆；只匹配新增窗口，过滤激活前事件。命中仅将案件标为 ready_for_review，并记录 wake_reason/matched_observation_refs；不增加恶意结论。后续取证仍经过正常工具流程。默认调度跳过 deferred 和终结案件，优先唤醒/缺口及较久未处理的案件，同分按稳定 ID。

配额验证使用本地合成压力测试：4096、16384 个订阅分别匹配 10 万条合成事件，并验证重建和单次触发。默认采用其中较保守的一档；这不是 CADETS 全流容量或检测质量证明。

## 5. 一轮更新时序

```text
已有观察 → Retriever → ContextBuilder → Formatter → 模型联合提议
→ 校验引用/工具/范围并预览 Memory 事务
→ 原子提交 Memory → 执行工具 → 保存原始观察
→ 确定性收录/唤醒/查询记录 → 事件完成 → 独立 Checkpoint
```

非法联合提议整体拒绝；已合法提交的 Memory 更新不会因为后续工具执行失败而消失。同一 decision_id 的同一 Memory 事务可幂等重放，不同内容重用 ID 会被拒绝。

## 6. Retriever 与 Context

Retriever 选择已有记录；ContextBuilder 决定卡片分页、表示与预算；Formatter 生成供应商可读消息。ContextPackage 区分 included_record_ids（本轮已呈现）与 addressable_record_ids（索引中可取回）。仅在索引出现的证据 ID 不能直接成为本轮语义判断依据，先 fetch 再解释。

L0 为合同和能力，L1 为焦点案件、卡片、假设、缺口、近期查询及当前观察，L2 为其他案件和历史 ID 索引。压缩不会删除持久事实。最小必要输入仍超过预算则明确终止。

温度由程序维护：focus hot、等待/待复查 warm、关闭/非活跃 cold；达到配置归档时长后 archived。归档只改变呈现，不物理删除观察。首版没有向量检索、自动语义遗忘或由 LLM 维护索引。

## 7. 替换与恢复

Memory Protocol 要求调查读视图及 capabilities、ingest、preview、transaction、wake、snapshot/restore、查询摘要和生命周期接口。其他 Memory 机制可实现这些接口或提供适配器，主循环不识别其数据库类型。

Checkpoint 在窗口结束、载入下一窗口前保存调查状态、Trigger、预算、循环及策略状态和审计边界，初始化保存起点。窗口内只保留审计，不承诺恢复到半个窗口；中断后从最后完成窗口的状态重做下一窗口。detector 的完成位置独立保存，已完成评分复用，后台预计算不扩大 Agent 可见范围。新合同不恢复旧格式检查点。


焦点更新由 `Memory.set_focus(case_id, now)` 负责：检查案件存在性、实际变化时更新版本及记录。调用时机仍在工具返回后；工具执行失败不会回滚此前已提交的 Memory 事务。`context_view(start)` 生成独立的窗口内视图，ContextBuilder 不修改持久 Memory 集合。

## Context 选择配置

八项默认选择限制统一位于 configs/agent.yaml 的 defaults.context.limits；运行配置可用 context.limits 覆盖，ContextLimits 只校验字段和正整数类型，不另藏数值默认值。load_runtime 将合并后的完整值冻结到 effective_config.json；仅接受 context.limits，不再接受顶层 context_limits/context_budget 别名。安装包同时携带该 YAML。

模型实际消息现在包含 references.basis_refs，与校验使用的集合一致。L2 索引只表示可取回记录；这不改变 Memory 的事实存储或引用资格。消息中移除运行 ID 和知识清单 hash，运行追踪与冻结身份仍保留在后台产物。Formatter 版本提升为 json-messages-v2；新旧消息合同不能视为同一实验配置，已有停止实验不直接续跑。
