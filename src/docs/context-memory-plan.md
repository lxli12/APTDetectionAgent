# Context、Memory、推理缓存与反馈调整方案

当前执行配置按 `configs/agent.yaml` 冻结。主调查的输出比例为 20%，输入装入目标由 `context.input_fill_ratio` 独立设置为 80%；mini-agent 输出比例为 10%，关闭 thinking。历史摘要使用自己的输出额度与重试配置。本文早期方案中的算例保留作设计记录，当前生命周期与参数见 [调查记忆](memory.md) 和 [工具合同](tools.md)。


状态：生命周期、完整调用检查点及本地恢复回归已通过；真实模型/GPU及完整训练尚未验证，未部署服务器。更新：2026-12-02。新实验主Agent默认256K、mini-agent默认128K；第5节保留此前256K容量设计及算例，属于历史说明。服务器保持只读，未部署新源码或修改环境。

## 2026-12-02补充设计

主Agent默认容量256K、mini-agent默认128K，摘要目标40%、最近1次决策、摘要总尝试5次。新增需求筛选与单份滚动摘要的实施边界见[tool_route方案](tool-route-plan.md)；下文历史算例中的256K与当前主Agent默认数值相同；50%、3次及主Agent128K等旧约定不作为当前规则。

## 1. 已确认约束

| 范围 | 约定 |
|---|---|
| 语言 | 终端、代码注释、文档字符串及公开文档中文；模型prompt、工具说明、环境反馈及纠错英文 |
| 容量 | 主Agent新实验默认总容量262144、mini-agent131072，安全余量1024；输入、输出从剩余容量按比例派生 |
| 日常整理 | 每轮按APT任务目标整理工作区、消除重复展示，不等待摘要阈值 |
| LLM摘要 | 输入预算80%触发，40%为压缩后目标；尽量低频且保留继续调查所需信息 |
| 思考 | 调查使用各模型真实支持的最高档；只有开关的模型为on；摘要能off则off，否则GLM-5.3用low |
| 恢复 | thinking与effort继承冻结设置，不接受resume覆盖；设备仍由当次命令行分别指定 |
| 超限 | 取消自动省略历史的降级；无法构造合法输入时stop并保留断点 |
| 消融 | 重新定义，不沿用含义混杂的disable_*；形式为no_<明确组件名> |
| 编号 | 修复事件ID、记录ID、分页位置的实际读回链路，不只改提示词 |
| 摘要长度纠正 | 把上次摘要交回模型压缩，最多5次调用（首次1次＋重试4次）；最后结果可用才接受，否则stop |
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
| no_memory_retrieval | 主动read_memory入口 | 自动有界回忆、read_records与原始事件查询 |
| no_event_wakeup | 事件／事件时间条件自动复查与订阅同步 | 手动读取、更新待办；不自动完成等待任务 |
| no_case_context | 案件与相关案件自动context视图 | 身份、输出归属；主动检索仍独立控制 |
| no_alert_context | 历史告警自动context视图 | 正式预测发布、更新、撤回和账本 |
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
| Qwen3.8补充 | ms-swift4.6文档称其模板支持xhigh/medium/low，与Qwen3.5只有thinking开关不同；当前通用local路径未据此完成3.8强度适配，需实际模型与模板验证 |

资料：[ms-swift4.6 Qwen系列实践](https://swift.readthedocs.io/en/v4.6/BestPractices/Qwen3_8-Best-Practice.html)、[vLLM混合缓存设计](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/)。不以模型可导入代替CUDA生成及完整实验验证，不在学校服务器反复访问GitHub或Hugging Face安装依赖。

兼容性补充来源：[vLLM v0.19.1 CUDA依赖](https://github.com/vllm-project/vllm/blob/v0.19.1/requirements/cuda.txt)、[v0.19.1 GPU安装要求](https://docs.vllm.ai/en/v0.19.1/getting_started/installation/gpu/)、[NVIDIA CUDA小版本兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。版本配对、二进制可加载、实际CUDA生成和完整256K实验是不同层次，不互相代替。

## 13. 新旧实验隔离与验证范围

本轮修改了工具参数合同及消融字段，旧conclusion_note_id／completion_note_id、disable_*不作为新入口的兼容别名。旧实验必须使用独立归档的精确历史源码读取／恢复；不更改旧产物、不新增commit白名单，也不因合同不匹配自动重做旧实验。新实验采用新源码重新prepare。不能把“保留冻结数字”误解为任意旧协议均可由新源码恢复。

检查覆盖配置派生、CLI组合、直接／嵌套工具schema、领域执行、持久字段、检索和报告，以及RL摘要off模板。当前本机没有Torch与GPU，使用轻量真实函数和受控接口验证；实际vLLM扩展加载、A800上256K生成、长样本训练及完整检测实验尚未运行。

## 14. 普通Agent的vLLM后端

本地源码已接入项目管理的单卡/TP多卡服务及独立共享服务客户端。普通Agent直接调用vLLM的OpenAI兼容HTTP接口，不经过ms-swift训练scheduler。RL原有rollout服务继续由其学习入口管理。本轮未在服务器运行修改后的项目入口，具体操作见[三卡双实验](development.md#三卡双实验与共享mini-agent)。

| 配置／参数 | 实际消费与范围 |
|---|---|
| `policy.backend` | 固定为`vllm`，模型工厂在装配时消费；不再提供后端选择参数 |
| `--llm-gpu N [M ...]` | 自管模型必填；数量等于`tensor_parallel_size`，顺序决定TP内部编号，协调进程GPU范围为空 |
| `policy.vllm.tensor_parallel_size` | 真实传给vLLM的TP分片数；与执行卡数量在启动时核对 |
| `policy.vllm.service_url`、`served_model_name` | 指定本机独立服务地址和模型名；客户端不启动/关闭服务，启动时读取一次模型名与容量 |
| `serve-model --role mini-agent --mini-agent-gpu N` | 从已准备配置独立启动共享服务；两个调查分别记录请求和使用量，服务设置`max_num_seqs=2`允许两条请求并发 |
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

断流、服务错误不静默重采样。调查检查点保存下次请求序号，每个请求（包括摘要）以固定实验seed＋序号生成；服务KV缓存不保存，恢复后重新建立。该机制保持请求种子序列，不承诺跨后端、跨vLLM版本、不同kernel或重新建立缓存后的输出逐token一致。模型路径、后端版本、服务参数和生成参数进入policy_ref；端口、PID、日志位置和物理GPU不作为模型身份。旧Transformers采样状态不能由vLLM恢复。

本地验证采用真实HTTP模拟服务和真实SSE解析／响应解析代码，覆盖启动环境、摘要参数、请求序号、模型／adapter选择、断流、启动失败和进程组清理；它不加载vLLM引擎，不等同于GPU推理验证。服务器尚未安装／升级依赖、启动服务或写入任何内容。

参考：[vLLM0.19.1服务参数](https://docs.vllm.ai/en/v0.19.1/cli/serve/)、[固定版本Qwen推理parser](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/reasoning/qwen3_reasoning_parser.py)、[Qwen3.5-27B官方recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-27B)。recipe当前默认硬件为H200，不能把该页面配置视为A800实测结果，也不照搬其升级最新版或开放全部GPU的示例。

### 工作集超长与断点续读

主 Agent 先用实际消息和工具定义计数，缩小展示页。单页里的字段仍超出装入目标时，把模型可见的 JSON 值冻结，返回可执行的 `read_records` 调用。该入口适用于当前案件、任务、历史参数、工具反馈和观察正文。冻结值随展示回执提交并进入检查点。字段恢复不依赖查询时的当前焦点。

`fragment_ref` 定位一次不可变展示，`path` 是对象键或从 0 开始的数组下标组成的数组。每次返回所选值的 JSON 文本切片、字符区间 `[start,end_exclusive)`、总字符数和 `next_read`。复制下一次调用即可继续，拼接完成后再解析 JSON。切换 path 后偏移从 0 开始。只读路径或片段可以用于核对细节。对原始证据，程序在完整展示记录数组或其中一张完整卡片后登记其实际成员，展示定位符本身不产生证据引用资格。

历史摘要根据本批动作涉及的记录 ID 取当前状态，逐项按完整摘要请求容量装入。超长单动作以连续 JSON 文本片段进入多次摘要，累计摘要带下一字符位置，最后一段通过才推进已覆盖决策数。固定系统消息、工具定义及最小续读信封仍要求服务具备相应的最小上下文容量。
