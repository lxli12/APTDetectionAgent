# 工具合同与模型接口

核对日期：2026-10-31。模型接口版本为 5；执行器使用规范化的内部合同，事件格式版本为 3。历史产物只读，不重写旧实验请求。

## 模型可见的 9 个入口

| 入口 | 模型选择 | 返回与边界 |
|---|---|---|
| `query_detector` | detector_id、可选 entity_types、时间范围、分页 | 冻结检测器已经释放的异常评分及 AnomalyCard。异常分数不等于恶意结论。 |
| `read_audit_events` | 可选 node_types、时间范围、分页 | 按时间读取一页原始审计事件并形成 EvidenceCard，不做随机抽样。 |
| `query_entity_events` | view=attributes / timeline / neighbors、实体、时间范围 | 分别读取属性及相邻事件、按时间排序的事件、一跳因果邻居；neighbors 还选择 direction。 |
| `compare_baseline` | node_uuid、feature_set、可选时间范围 | 将当前出向活动与冻结正常训练参考比较，返回 event_count、fanout、rarity、destination_novelty 等实际选择的统计。须检查 reference 样本量、comparison_complete 和截断。 |
| `search_observed_entities` | attribute_name、attribute_value、时间范围 | 只搜索本次调查已观察实体；不是任意数据库全局搜索。 |
| `read_records` | record_type=evidence / anomaly、record_ids、分页 | 重新取回已保存记录。索引身份不等于已经读过记录。 |
| `query_attack_knowledge` | operation=search / get_object / expand_relations / read_saved；对应 query / attack_id / knowledge_ids | 统一冻结 ATT&CK 检索、对象读取、一跳关系与知识卡取回；知识不是事故行为证据。 |
| `fetch_case_digest` | case_id | 读取已呈现案件的当前状态，不自动取回其所有事实。 |
| `advance_time` | 无 | 推进到下一完整 15 分钟数据窗；最终窗后返回 window=null。 |

实体入口的三个视图都可能覆盖同一事件：用 edge_id 去重，不能将重复返回算成多份独立证据。原始事件页和检测器卡也可能指向相同事件，但前者提供观察，后者提供冻结模型评分。正常参考比较回答“与正常训练参考有何差异”，检测器查询回答“冻结模型给哪些对象什么分数”，两者不互相替代。

`describe_detector` 不向模型暴露，能力随 system 上下文提供。底层旧执行器名称保留用于领域实现与历史读取：sample_background；inspect_entity / get_entity_timeline / trace_provenance；fetch_evidence / fetch_anomalies；search_attack_knowledge / get_attack_object / expand_attack_relations / fetch_knowledge。scan_statistical_anomalies 是内部可选能力，不在当前模型目录内。不要把内部注册表数量当成模型可选工具数量。

## 请求格式与 harness 职责

```json
{
  "schema_version": "5",
  "decision_summary": "本次选择的目的与依据",
  "memory_ops": [],
  "next_action": {
    "tool_name": "query_detector",
    "arguments": {"detector_id": "实际目录中的ID", "time_scope": "current_window"}
  }
}
```

记忆操作使用 `{"operation":"open_case","arguments":{...}}`。工具与记忆的引用均位于各自 arguments：basis_refs 只为工具选择提供依据；evidence_refs / anomaly_refs / knowledge_refs 为对应记忆判断提供依据。update_case 的引用在 arguments.changes 的各项内，不能在外层笼统附加。

harness 生成决策和新建记录 ID；仅当唯一明确时推导 focus/case_id；根据入口和实体推导执行阶段、目标层级及默认时间语义；从冻结任务补全分页限额。省略 time_range 只表示当前窗，历史范围必须显式给出，不能通过省略字段查询全部历史。已有 gap / alert / hypothesis 的更新必须提供实际 ID，不能自动生成另一个 ID 代替更新。

模型仍负责实体、detector、历史范围、方向、引用和判断。harness 不编造证据、不自动开案、不把失败请求改成另一项调查。显式参数原意保留，并按合同拒绝非法值。

模型目录由 [registry.py](../src/env/tools/registry.py) 呈现，响应 schema 由 [schemas.py](../src/env/schemas.py) 根据同一目录构造；底层输入/输出合同见 [registry.py](../src/env/tools/registry.py)，领域类型见 [schemas.py](../src/env/schemas.py)。messages 包含目录与 schema；APIClient 不另发另一套原生 tools 参数。

## 阶段暴露与前置条件

[agent.yaml](../configs/agent.yaml) 中 context.tool_exposure 明确配置 monitor / focused 两类入口。无案件阶段保留取得开案依据、取回保存记录和推进时间的工具；案件解释阶段允许 ATT&CK 查询，实际知识服务和依据仍须满足运行时约束。每轮结合真实已部署能力与已观察目标筛选，未部署工具不会出现在 schema 中；没有实体或保存记录时不暴露实体查询、保存记录取回与案件摘要。messages 中示例使用当前实际 ID，空状态不展示虚构卡片或实体占位符。未知取回目标在执行前拒绝，不能成为 KeyError。工具门控不代替案件状态、引用或可见性检查。

## 结构化返回与失败

ToolSpec.output_schema 验证实际 payload；每个模型入口列出其各视图的 returns schema。统一 ToolResult 包含 status、payload、page、卡片 ID、usage、error 与 feedback。EvidenceCard 是观察；AnomalyCard 是线索；KnowledgeCard 是知识；Hypothesis / Assessment 是模型解释，走记忆事务。

feedback 包含稳定 code、可定位时的 field、message、requested_action、visible_until_exclusive、tool_executed、memory_committed。格式或状态拒绝不会执行工具或提交记忆；通过验证后记忆先提交，随后工具错误不能写成记忆未提交。未知内部异常仅返回安全错误，详细堆栈进入工程日志。

| 状态 | 含义 |
|---|---|
| ok | 实际执行成功，不代表良性或历史覆盖完整。 |
| invalid | 具体请求违反合同或状态约束。 |
| not_ready | 依赖资源不可用。 |
| budget_exceeded | 预算触限。 |
| tool_error | 工程执行失败，不是空调查结果。 |

时间为整数纳秒 `[start,end)`，右端不含。page.cursor 绑定原查询与可见前缀；保存证据用 next_offset / offset 分页。truncated=true 不能当成完整历史；空页也不能自动当成无活动。限额来自冻结的 EpisodeTask.tool_limits，单跳关系展开是合同语义。

## 执行与审计链

模型原始 JSON → schema 5 → harness 确定性解析 → 规范化事务与工具动作 → ActionValidator → Memory 事务 → ToolRegistry / Environment → 实际结果 → 记忆取回与下一轮上下文。

原始模型输出、完整请求、规范化动作、实际反馈分别保留。轨迹校验依据序列化上下文重算 harness 解析，核对事务及实际工具，不能直接信任已保存的补全字段。失败请求也进入 query_summary，原 arguments 不因校验未返回 decision 而丢失。

contexts 保存模型实际消息；observations 保存实际返回页的完整内容寻址对象；events.jsonl 用 hash/bytes/schema 引用。完整指查询实际返回页，不代表导出整个数据集。报告逐 decision_summary、原请求、实际反馈说明成功与失败；不得推测未保存的模型内部思维。

局部纠错/阶段预算触限时，local_recovery 选择其他案件或推进窗口，保留案件与未解问题；它不是模型决策。只有持久检查点提交前缀计为持久进展。全流结束仍须独立 evaluate，不能只凭进程退出成功宣称检测完成。
