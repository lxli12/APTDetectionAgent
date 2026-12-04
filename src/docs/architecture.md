# Agent 总体设计

系统 baseline 通过独立入口保留各自作者流程；它们复用共享数据、模型接入和独立指标，不替换本项目 Agent，也不进入现有 SFT/RL 调查循环。流式与离线比较及产物隔离见 [comparisons.md](comparisons.md)。

更新日期：2026-12-02。本文与 [Memory 与 Context](memory.md)、[工具设计](tools.md) 构成统一设计，对应本地实现。命令与产物操作另见 development.md 和 repository-layout.md。

## tool_route与mini-agent实施边界

本次增加的需求驱动筛选设计见[tool_route方案](tool-route-plan.md)，实施状态以该方案及实际代码为准。原工具负责硬查询，tool_route根据操作规则开放information_need并调度mini-agent，程序投影原始内容，主Agent判断并提交memory。路由位于工具执行与模型可见结果之间，schema与执行许可共用规则；不新增独立select_material工具或第二套调查循环。

## 阶段与职责

配置与数据 → 共享图准备 → 四个 detector 各自特征化、训练与正常校准 → 冻结装载 → 按窗推理与发布 → Agent 调查与提交 → 独立评价。

共享数据准备由 `scripts/data_process.sh` 独立运行，`scripts/run_detectors.sh` 对指定方法做特征化、训练和冻结发布。训练只使用正常 train/validation；测试不反向选择模型或阈值。研究分区保留在实验配置，具体运行由数据集参数选择，数据集名称不传给 Agent。

四个 detector 通过统一训练入口和冻结接口接入。Agent 运行时按 detector_inference.workers 并发各方法，单方法跨窗口顺序执行并继承规定的时间状态。四路第一窗发布后，Agent 调查第一窗，同时可预取第二窗；预取结果在窗口推进前不可见。十五分钟是事件时间区间，不是推理必须持续的时长。独立 detector 测试复用同一窗口推理，不需要 LLM，也不重新训练。

`preprocessing/` 负责数据与共享图、特征准备；`detectors/` 负责方法模型、训练、冻结与推理；`environment/apt_env.py` 负责窗口、工具及可见性；`agent/` 是唯一调查框架；`learning/` 与 `evaluation/` 分别适配学习和独立评价。

`agent/model_adapter.py` 是模型和训练框架的统一格式适配边界。Context 生成固定的 system/user 消息；API 请求转换、供应商思考参数映射、官方 tokenizer 模板调用、回答解析和训练 assistant 消息转换由该模块维护。策略客户端负责传输或生成，学习模块负责样本与 rollout，不各自复制模板转换逻辑。

普通本地Agent统一使用vLLM服务。`agent/vllm.py`只负责自管/独立共享服务生命周期、流式传输及请求种子序号管理；消息和thinking转换仍由`model_adapter.py`维护，工具执行与调查流程不进入服务进程。模型用`policy.vllm.tensor_parallel_size`指定分片数，`--llm-gpu 5 6`指定有序物理卡；检测器另选卡。配置`service_url`时客户端不加载权重，独立`serve-model`进程持有服务，两个实验各自保留历史、请求序号与轨迹。协调进程不暴露GPU。后端、服务设置和生成预算首次运行冻结，KV缓存不属于调查检查点。完整三卡命令见[开发说明](development.md#三卡双实验与共享mini-agent)。

## Agent 核心与执行顺序

System 固定说明身份与检测目标、证据边界、按进度选择工作的原则、工具反馈与记忆提交、窗口结束条件和单次原生工具调用。运行时工具 schema 通过独立 tools 传入，可见窗口、案件与任务进度放在 user 上下文，不将动态值拼到稳定 system 前缀。工作方式可在取线索、取证、修订判断、告警和跟进之间反复切换，不另加固定攻击阶段或工具发现协议。

教师生成、策略测试和同策略强化学习共用 Agent 与环境的同一 loop，不另外复制调查过程。外层循环处理窗口，窗口内反复执行以下 step：

1. 读取已发布窗口与上一动作反馈，聚合告警实体的新活动并按条件唤醒等待任务；提醒不自动重开旧案或切换焦点。
2. 选择工作集并分配输入预算；必要时执行独立语义摘要或缩小对应结果页。
3. 按固定分区顺序构造正常决策上下文，调用策略模型。
4. 解析唯一原生工具调用，有记忆操作时提交事务，再执行工具；提交实际展示与记忆变化。纯读取动作不创建空事务。
5. 保存动作、反馈、用量和状态，继续当前窗口或执行 advance_time 提交。

案件焦点不等于 ready 任务。任务 waiting 不清除案件焦点，不阻止补充笔记与告警；切换案件由 Agent 显式选择。只有实际窗口推进才释放下一窗口数据。

API 网络重试在一次模型调用内部完成，复用相同请求，不提交记忆、不执行工具，也不新增调查决策编号。等待和退避由 `defaults.api` 配置；摘要格式纠正由 `defaults.context.compaction` 独立配置。终端报告窗口、调查决策、模型请求、工具结果、用量和错误原因，原始响应及失败尝试证据保存在调用产物中。

## 告警后的持续调查与跨案关联

首次告警 → 保存有效告警与证据、持续订阅告警实体 → 新窗口聚合活动提醒 → 按实体索引找到相关旧案 → 按需读取新旧证据 → 判断延续、新攻击、正常活动或关系未决 → 更新原案或建立关联新案。

告警 active 表示结论未撤回，不表示攻击仍在发生。结案不撤销有依据的历史告警，也不终止其实体订阅；没有新活动时不强迫 LLM 重读旧案。等待任务订阅命中一次后转 ready，告警实体订阅则持续匹配后续窗口。撤回告警或从告警中移除节点时，取消相应订阅，不影响其他告警对同节点的订阅。

历史关联覆盖开案种子、后续有证据支持的案件实体和告警节点，包括已关闭案件。精确实体重叠只提示关系，不能证明两段活动属于同一攻击。原行为链继续发展时跟进原案；有证据支持新的攻击过程时新开案件并关联旧案；关系未决时保存假设与问题，不强行合并。已关闭旧案只有经 Agent 明确决定才重开，实体命中本身不改变案件状态。攻击真实编号和结束时刻不向 Agent 提供。

## 上下文与语义摘要

正常决策消息为 system 与 user，tools 独立声明，user 固定顺序为 environment → scope → investigation → history → observation。静态合同在前、当前边界和工作集居中、最新反馈在后。按需读取内容填入相应分区，不任意追加新区域；investigation 内固定为 focus_case → current_task → notes → alerts → related_cases → materials → pending_reads；具体格式与按需读取位置唯一规定在 memory.md。

摘要是独立的历史整理调用，输入固定顺序为 scope → retained_memory → relevant_summaries → actions，不携带正常调查工具目录。输出只包含 summary；程序添加准确范围元数据后保存。展示摘要时范围在前，正文按调查焦点、关键证据、判断修订、执行与覆盖、已提交决策、未决问题、续接位置的顺序交接；无有用内容的段落省略，具体职责见 memory.md，完整提示词在 history_compaction.txt。重点保留反证、失败与修复结果、真正未决的工作及继续调查的前提，不复述全部动作，不把提议写成执行，也不以历史状态覆盖正式记忆。提示词示例不得取自数据集或实验日志。

历史保留由 `defaults.context.compaction.keep_recent_decisions` 唯一配置，默认保护最近一条决策免于摘要，超长字段可分段回读；不删除最新工具反馈或正式记忆，也不强制每轮摘要，实际参数保存在本次冻结配置。触发按输入压力和实际历史贡献判断；若压力来自任务、笔记或工具页，处理相应工作集。具体输入输出限额、触发和失败规则统一见 memory.md，不在本文件维护第二份默认值。

摘要调用不占正常 step_index、窗口动作数或主决策 token 总额度，拥有独立标识和用量，实验总成本仍包含摘要与失败重试。学习模块不把摘要当作调查动作目标。摘要复用同一已装载模型，独立管理前缀缓存，不增加常驻权重；缓存命中不减少上下文 token 占用。

## 身份、告警产物与独立评价

| 身份 | 唯一含义与使用环节 |
|---|---|
| campaign_id | 数据集真实攻击的标签身份，沿用 labels-manifest.json 中的 CSV 相对路径；标签加载、逐攻击指标与匹配输出统一使用此名，不另存数字别名，不向策略模型公开 |
| case_id | Agent 创建的调查案件身份；承载问题、笔记、任务与案件关联，允许尚未确认或最终正常的案件 |
| alert_id | 案件内正式告警的身份；版本更新、撤回和最终节点提交以此为准 |

Agent 通过现有动作维护案件和告警，不生成最终 Markdown 报告，也不将 Case 编号为 Attack。正式输出位于 `predictions/agent/investigation/`：`alert_history/<alert_id>/version-000001.json` 等逐份保存完整版本，`cases.json` 单独保存案件最终状态。版本文件保留 summary、节点 reason/sources、证据及状态；全局 history_index 保留跨告警提交顺序；每个告警的最大版本即最新状态，评估从同一次历史读取中派生，不额外保存最新状态文件。具体合同见 memory.md。

`evaluation/eval_agent.py` 读取结构化产物而非解析 Markdown。节点级主指标使用整个数据集运行结束时最终 active 告警的节点 UUID 并集 P，与固定测试节点总体 U 内的恶意标签集合 G=(∪G_c)∩U 比较，其中 G_c 为各 campaign_id 的原始标签节点集合：TP=|P∩G|、FP=|P−G|、FN=|G−P|、TN=|U−(P∪G)|。沿用统一节点身份表示，Agent 与独立 detector 均通过 evaluation_scope 将节点级真值限制在 U 内；图外标签不参与节点级 TP、FN 或其他混淆计数。预测集合必须属于 U，不静默丢弃范围外预测。现有范围元数据仅供离线说明标签范围，不属于 Agent 可见信息或检测结果。跨窗口、跨告警或跨案件重复 UUID 只计一次；撤回或移除的节点不计入，除非仍在其他有效告警中。历史上曾经告警过的节点并集不是 P。结案不等于撤回，不要求正确拆分案件才能计算节点指标。

告警历史用于检测时间、更新与撤回分析；案件关联用于解释调查组织，二者不改变节点级主指标。逐 campaign 的命中、节点覆盖与告警集合匹配继续使用原始 G_c；其中节点覆盖的分母为 |G_c|，与节点级真值取交集的范围处理不同。这些只是辅助指标，不能仅凭共享 UUID 宣称识别了独立攻击。TTD 需有对应攻击时段的新报告依据；只有节点集合不足以判定时标记不可判定，不把负延迟截成零或误记为提前发现。事件时间发布延迟与墙钟计算耗时分别报告；未提供相应标签的攻击链、边级归属不伪造指标。

完整数据集评价与限定窗口分支明确区分。片段结束时的最终有效集合可报告累计覆盖，但必须标注窗口范围及继承状态，不能称为全数据集完整运行结果，也不能把继承告警当作片段新增发现。标签只在独立评价或授权奖励阶段加载。

产物复用现有职责：案件与告警放 predictions/agent/investigation，配置、metrics.json 与 resources.json 放 results/agent，最终运行信息放 runtime/agent，实际操作与摘要调用放 Trace。评价仅加载告警及版本，不加载案件正文，不重跑 detector、不重新调查、不重复生成 detector 专属指标。

## 检索与实际开销

调查循环根据已有定位信息选择工具：已知记录直接读取，已知实体定向查询评分或关联案件，未知对象先查当前窗高分线索，自由文本问题搜索已保存记忆。目录分页只用于浏览已缩小的结果，不依赖翻完整列表寻找目标。

记忆索引在记录变更时增量更新，评分索引在窗口发布时更新；查询先按实体、时间及方法过滤再排名和限量物化。复用已冻结查询结果与记录，不在每次搜索重建全库词频、不在每次续页重扫评分。工具耗时与查询/续页次数沿用 Trace 和 resources 汇总，验证代表性数据规模下的检索耗时与返回量，不以减少返回条数代替实际效率验证。具体接口与记忆索引分别以 tools.md、memory.md 为准。

## 配置与资源

发布目录为 `src/`，源码、配置和默认值一起同步；环境与产物位于外层运行目录。路径只由 `configs/paths.yaml` 定义，root 指向外层，metadata 指向外层 data/metadata；种子、窗口和研究分区在 experiment.yaml；数据、方法选择和原方法参数分别位于 preprocessing.yaml、detectors.yaml、detectors/。训练设备与 Agent 推理并发分别配置，不跨阶段混用。公共 CPU 和词向量线程由 execution.yaml 管理。

`configs/models.yaml` 集中保存模型名、API 地址、密钥环境变量名、供应商参数映射、tokenizer 和容量元数据；prepare 与轨迹采集可通过 `--models-config` 选择注册表。所有策略模型使用 `configs/agent.yaml` 的统一 256K 主 context 预算，摘要子配置也只在此维护。模型实际容量仍约束请求，不能因模型声明容量更大而放大统一预算；教师与学生不因角色另设隐式预算。学习资源需同时考虑 detector、模型权重、KV 和输出预留，具体卡分配以当前学习配置为准，不以理论容量代替实测吞吐。

## 记录、运行状态与身份隔离

准备与 detector 实验根目录为 `outputs/<datasets_name>/<exp_name>/`；Agent 调查根目录为 `outputs/<datasets_name>/agent/<exp_name>/`，并用必填 `prepare_path` 引用 `outputs/<datasets_name>/<prepare_path>/` 下的准备资源。exp_name 必须显式指定。数据与冻结中间资源、日志、运行状态及预测分门别类；配置、指标与资源统计集中在 results 下的对应方法目录。

正常决策与摘要 Trace 分别标明调用类型和各自标识，不能以文件目录位置把摘要误计为一次调查决策。不保存 Agent 或 mini-agent 调查检查点；调查从第1窗开始，摘要、记忆和分页在同进程内延续。检测器历史缓存保留，未来缓存仍不可见。

Memory 的持久状态与 Context 的候选投影分离，交付后才提交展示回执。标签只进入独立评价与授权学习奖励，模型可见内容统一剔除数据集和实验身份，保留 OS 与合法可见证据。

## 实施顺序与验收

实现按唯一配置与输入布局、摘要与独立记账、案件与订阅、索引检索、报告与评价、prompt 与学习消费方的顺序衔接。复用已有模块，不新增平行接口、协议兼容层或没有实际调用方的定义。

验证重点是：默认保留数为 0 时最新反馈仍可用；摘要保留反证、未决分支与真实覆盖；waiting 不丢失案件归属；同一告警实体跨多个窗口仍能提醒，同一进程内不重复播放已处理提醒；旧案后续确认实体可被关联；命中不自动重开或合案；正常与摘要请求顺序稳定；重试不消耗调查配额；所有实际调用成本可汇总；后续决策复用已提交摘要。小样本流程验证不作为真实数据效果或全天运行吞吐结论。

本地验证使用合成事件与确定性策略，覆盖实际工具事务、报告生成、独立评价、摘要失败重试与冷却、主决策额度隔离。真实模型输出质量、代表性数据规模的检索开销、GPU 前缀缓存收益和长时吞吐仍需实测，不由这些功能验证推断。

## 调查工具调用协议

调查输入继续使用当前状态视图，不改成完整追加式消息历史。实际可用工具由工具注册表唯一派生，作为独立tools传给模型官方模板；状态正文不重复保存工具定义。每次调查必须返回一个原生tool call，适配层只还原内部action，不生成或要求独立动作摘要。工具名称、参数、使用规则、事务、反馈与预算语义保持原有实现。历史压缩仍输出原有summary JSON，不提供调查工具。

模型适配集中在agent/model_adapter.py，普通API、vLLM、模板计数、SFT导出与RL复用；上下文模块负责领域状态，模型模块负责传输，环境负责校验和执行。工具调用格式失败继续作为决策拒绝反馈，不执行半成品或默取多个调用中的第一个。

### 调查资源产物

Agent 的五份统计文件位于 `results/agent/`。

| 文件 | 内容 |
| --- | --- |
| metrics.json | 评估范围、最终节点与攻击及告警匹配指标、Agent 调查 TTD 分布、评估状态 |
| per_attack.json | 按 campaign_id 合并最终节点覆盖、首次正确告警及版本、实际输出 UTC、调查 TTD、官方攻击起止 UTC 和最终匹配告警 |
| resources.json | 主模型决策、历史摘要、mini-agent 用量与资源峰值；Agent 工作、前置工作、实际等待分别汇总 |
| tool_use.json | 按工具、分支、显式可选参数和已知 detector 统计成功数、尝试数及执行前拒绝。空返回页按实际交付成员数或分页范围统计并记录可测页数。未提取节点或边的查询另计 |
| node_comparison.json | 各 Alert 首次正式发布节点并集与最终有效并集、各自 TP/FP/FN 节点清单及六项指标；逐告警首次/最终版本的数据边界、实际发布 UTC 和累计工作秒数；首次正确检出引用 per_attack.json |
| window_timings.json | 按窗口号记录数据范围、实际开放/关闭 UTC、调查时长与累计起点、告警版本输出时间、前置工作、实际等待和 detector 明细 |

窗口计时在内存中累计，窗口边界与收尾保存 window_timings.json，不新增逐决策检查点。首次窗口在服务及调查初始化完成后开始计时；后续窗口从 detector 结果向 Agent 开放起计时，到推进下一窗口或调查终止时停止。上下文构建/压缩、主/mini-agent 调用、工具查询、调查记忆、重试、调查其他案件和告警输出均计入 agent_seconds。窗口边界统计写出、初始化、等待下一窗口准备以及收尾评测不计入。固定配置仅在运行汇总记录；未测阶段省略，实测零产出保留。

Agent 调查 TTD 使用单调时钟累计工作时间：首次正确告警版本的累计调查秒数减去官方攻击开始所在半开窗口 [window_start_ns, window_end_ns) 开放时的 agent_elapsed_start_seconds。跨窗口累计全部调查工作，排除各窗口之间的准备等待，不按案件归属裁剪时间，不仅计算最后告警窗口。不要求 1×实时回放，不包含攻击开始到完整窗口可用之间的数据等待，不能称为端到端在线 TTD。

本批完整版本文件原子写出并完成同步后，记录 published_at_utc 和 agent_elapsed_seconds，保存在所在窗口的 alert_publications 中。同批多个告警共用输出时点；同一告警在一次事务内修改多次，各中间版本仍归档供阅读，但只有该事务最终对外状态获得发布计时并参与首次正确检出。emitted_at/updated_at 仍是数据可见边界，不改成实际 UTC，也不再用于项目 Agent 的 TTD。opened_at_utc、closed_at_utc 和 published_at_utc 是本次真实执行 UTC，官方攻击 UTC 属于数据时间；二者不能直接相减。

独立评估按 alert_history 的真实提交顺序寻找首次正确版本：当时为 active，预测命中该攻击节点，且该版本的支持边在官方攻击时段内涉及被预测的 GT 节点。仅使用该版本当时提交的证据，不借用后续证据；后来删除命中节点或撤回告警不抹去首次正确检出。最终节点指标继续使用最终 active 告警并集，因此最终未检出与历史上曾正确检出可以同时成立。缺少起始窗或输出计时则将 agent_investigation_ttd_seconds 设为 null 并标记 timing_unavailable，不退回窗口时间差；未检出标记 not_detected。汇总同时报告可测 TTD 数、未检出数和计时不可用数。旧实验仍由精确历史源码解释。

前置工作 preparation 从读取窗口到评分、状态与索引发布完成，分别记录 source_read_seconds、detector_seconds、publication_seconds、total_seconds 及实际起止 UTC；后台预取的耗时正常记录。缓存模式只记录本次缓存读取，不把源实验的推理时间当成本次计算。preparation_wait_ms 是请求窗口时阻塞等待后台任务的实测时间，起止时点分别为 preparation_wait_started_at_utc、preparation_wait_completed_at_utc；原 publication_wait_ms 是包含结果读取与视图交接的整体接收耗时。resources.json 分别汇总 preparation 和 preparation_wait，Agent 工作分布为 runtime.windows，总工作秒数为 runtime.active_seconds。前置工作可能与 Agent 并行，实际等待与前置工作也有重叠，三者不可直接相加。

Trace 事件先在内存中累积；每个决策在 decision_end、每个摘要在 context_compaction、显式中断在 decision_interrupted 时各写一次调用 JSON，不逐事件重写。窗口事件在切窗或收尾时一次写入 window.json；mini-agent 重复进入同窗不重置调用编号。已结束调用的路径及事件引用保持原格式，后续查询、训练和评估直接读取。进程被强制终止时，未结束调用及尚未写出的窗口事件可能缺失，不为调查续跑保存半轮检查点。

首次/最终节点对比只在独立 Agent 评估时生成，不增加调查热路径写入或校验。`node_comparison.json.first_publication` 汇总每个 Alert 首次正式对外发布版本当时为 active 的节点，即使后来删除节点或撤回仍保留在首次并集；`final_active` 使用每个 Alert 最新版本中 active 告警的节点并集，主指标保持此口径。两者均对同一固定总体和恶意真值评分，含 tp、fp、fn、precision、recall、f1，重叠 UUID 只计一次。最终指标直接复用主评估结果，不重复计算。每个阶段保存预测并集和 TP/FP/FN 节点列表，不额外输出逐告警或逐节点文件。

同一事务内只有最终对外状态具有正式发布计时，首次发布按已有 alert_publications 选择，不能把事务内中间版本冒充首次发布。若只有归档版本而无任何该告警的发布计时，使用首份归档版本作内容对比，并明确 selection_basis=first_archived_version_timing_unavailable，实际 UTC 和工作时间为 null，不声称已恢复精确发布时间。每个告警的 final_version 是其最后一次提交，不额外生成“最终确认”或用实验结束时间替代；撤回版本仍展示时间，但 included_in_final_union=false。

对比文件 alerts 中的 first_publication/final_version 分别保存 version、status、visible_until_utc、published_at_utc、agent_elapsed_seconds 和 timing_status。visible_until_utc 是数据时间；published_at_utc 是本次执行时间，二者不可相减。官方攻击开始/结束、首次正确检出的实际 UTC 与 Agent TTD 唯一保存在 per_attack.json 的 first_detection；对比文件通过 first_correct_detection 引用该位置，避免复制整份逐攻击结果。无告警时输出空并集及真实 FN；缺少计时不补造，未命中的攻击仍为 not_detected。

调查语义合同按实体角色、未读分支和 Alert 提交组织，见 tools.md 的“调查角色、覆盖与提交约定”。方法用途来自各 detector 的 spec.description，运行循环、记忆/工具协议和评价边界复用现有实现；本轮仅修改模型可见文字，不增加逐节点校验、强制方法轮询或额外模型调用。
