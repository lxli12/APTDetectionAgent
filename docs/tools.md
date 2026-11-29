# 工具设计

更新日期：2026-11-29。本文为待确认后实施的统一设计；本轮只更新文档。上下文排列与摘要规则统一见 [Memory 与 Context](memory.md)。

## 唯一动作协议

模型返回一个 JSON 对象，字段顺序为 decision_summary、action；action 包含 tool_name、arguments。decision_summary 简述本次动作依据或目的，action 选择一个可用工具。执行器负责参数解析、工具执行及结构化反馈。不增加 `<tool_call>` 标签，不同时支持另一种模型输出格式。

工具由注册表唯一维护 name、description、parameters，按稳定顺序放在正常决策 user 消息的 tools 首位。system 只描述输出结构与通用规则，不再重复完整参数合同。摘要调用没有工具目录，只返回 summary。

## 展示、选择与执行

工具展示遵循环境实际可用性、消融与窗口阶段，不建立额外的工具发现调用或多层目录。

1. 窗口需要首次 detector 线索时，只允许 query_detector。
2. 普通调查阶段展示可用的调查、记忆和控制工具，模型自行选择；不根据等待任务隐藏记忆维护能力。
3. 必须提交窗口时只展示 advance_time，其 updates 使用同一注册表中的记忆更新合同，不另维护一套参数定义。

这属于阶段性展示。按需主要发生在读取的案件、证据和结果页，不假称每个普通调查步骤都会智能筛选全部工具 schema。参数说明保持简洁；不同工具不重复通用时间、分页和证据规则。

## Detector 与定向取证

四个 detector 按十五分钟事件时间窗推理；query_detector 读取已经发布的对应方法结果，不由 Agent 决定启动哪个模型。目录说明评分对象、能力和可查询范围。选择 detector 表示选择哪一路线索用于调查，各路评分保持原尺度，异常分数不等于恶意证据。下一窗口可在 Agent 调查当前窗口时预取，未发布结果不可查询。

read_audit_events 在可见范围按事件与端点条件过滤后分页，不依赖逐页扫描整个窗口来找稀有行为。query_entity_events 定向读取实体及关联事件；read_records 取回已有证据正文；compare_normal_profile 使用可用的正常参考；search_observed_entities 搜索可见实体。查询范围、完整扫描与已展示页分别解释，未读页不支持排除攻击的结论。

## 案件、任务与记忆工具

manage_case 管案件生命周期；update_investigation 保存发现、假设、问题与关联；manage_alert 管节点级告警；read_memory 读取目录、案件、任务和搜索结果。当前状态持久化在 Memory，摘要仅用于历史交接。

案件焦点独立于任务是否 ready。唯一任务进入 waiting 时保留未关闭案件的焦点，允许继续维护该案件；读取另一个案件或任务可显式选择调查对象，不自动唤醒任务。

案件归属统一解析：显式 case_id、已有 note_id/task_id/alert_id 等目标的唯一归属、当前焦点。显式 ID 与目标归属必须一致；无法确定归属时才要求 case_id。不得猜测无焦点时应写入哪个案件。目录与全局搜索不强制案件归属，manage_case.open 由程序生成案件 ID。

advance_time.updates 只包含允许的记忆更新，不包含读取；与普通记忆动作共用解析与执行合同。它不创建案件，不引用同批尚未产生的新 ID；整个更新列表提交后才推进窗口。任务 waiting 不应导致同案件提交突然失去默认归属。没有变化时允许空 updates，不强迫模型重复写记忆。

## 反馈与按需内容位置

工具反馈统一进入正常决策的 observation，依次组织动作、status、feedback、payload、page。payload 保存实际结果与记录引用；page 保存查询范围、已展示位置和可靠续页信息。错误反馈说明失败字段、执行与提交状态，以及可操作的修正方式；拒绝动作不伪装成执行成功或空结果。

续页传回上次返回的 page_token，复用冻结查询参数与可见边界，不扩大到后来窗口。读取记忆返回的正文与取证返回一样放在 observation.payload，不在上下文末尾追加第二套记忆区。后续工作集由 investigation 和 history 的固定位置承接，记录正文不重复。

## 实现与评价边界

`environment/apt_env.py` 管执行与可见性；`environment/tools/interface.py` 管调用和反馈类型；`registry.py` 管合同、阶段可用性与分派；detector、graph、reference 实现对应工具，Memory 模块实现记忆操作。直接调用本地环境，不增加 RPC 工具服务器。

独立 detector 测试复用相同冻结窗口推理，不调用 LLM 或重新训练；评价位于 `evaluation/eval_det_base.py`。Agent 评价位于 `evaluation/eval_agent.py`，不重复生成 detector 专属产物。真实动作、拒绝及修复反馈保留供训练筛选与成本分析，非法动作不直接作为正确监督目标。数据集名称和测试标签不属于工具目录或摘要输入。
