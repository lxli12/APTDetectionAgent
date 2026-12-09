# Detector 与系统 baseline 的统一比较协议

每次新增 detector、baseline 或改变适配规则，都必须同步更新本文：来源、保留机制、对齐修改、评价边界和验证状态缺一不可。方法来源与固定版本唯一维护于 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)，具体算法参数唯一维护于对应配置；本文解释差异，不另建一套默认配置。

## 实验对齐要求

1. **输入与划分**：所有方法复用项目共享预处理、原始 UUID、关系方向、事件过滤及固定日期划分，不重新运行作者的解析器。detector 和 baseline 内部学习组件只使用 benign train；词表、标准化、词向量及模型资源只从 train 拟合。benign validation 用于已预先确定的选模或阈值规则。test 标签只在独立评价阶段加载，不进入工具、提示词、模型选择或阈值选择。
2. **研究分区**：Agent-Train / Agent-Test 是学习与泛化研究分区，不等同于每个数据集内部的 detector train / validation / test 日期。当前部分正常训练日期晚于首个测试日，实验属于离线拟合后冻结回放，不宣称严格按时间上线泛化。
3. **时间与图**：主比较使用完整 UTC 十五分钟窗口。模型特征化、同端点聚合、采样及方法内部过滤可以独立保留，但不改写共享原始数据。查询、度数和重复计数不能读取尚未发布的数据。作者使用日图或整库统计时必须记录窗口适配，不能宣称论文原设置的等价复现。
4. **预测与评价**：独立 detector 复用 `evaluation/eval_det_base.py`；系统 baseline 复用 `evaluation/metrics.py::evaluate_run`。系统的节点主指标使用最终有效告警 UUID 并集，与固定测试总体内真值比较，报告 TP/FP/TN/FN、Precision、Recall、F1、MCC。跨窗 UUID 去重。调查对象、查询命中和证据端点不能自动当作恶意节点。攻击覆盖、告警集合匹配和时延沿用现有定义，不能把节点重叠说成完整攻击链重构。
5. **时延与成本**：流式调查系统用首次有证据支持的告警版本计算事件时间 TTD；项目 Agent 另外计算调查工作 TTD。独立 detector 按评分发布窗口计算候选延迟，离线重构仅报告实际计算成本。逐项定义、可比条件和结果位置见下文。
6. **模型与情报**：系统 baseline 的 LLM 从项目 `models.yaml` 注册表按命令行选择，所有角色的实际模型与生成配置冻结保存。CTI 的许可范围作为实验条件，不与权重或评价规则混合；允许目标攻击情报的结果必须单列，比较方法获得相同情报条件。禁用 CTI 时不加载情报库、不开放检索工具，也不在提示词示例中保留目标攻击答案。
7. **实现与环境**：保留作者模型、特征、损失及有依据的超参数；缺失项明确标明补充来源。所有组件使用外层统一环境，不覆盖当前 Python、Torch/CUDA、PyG 版本。公式检查、小样本闭环、真实 CUDA 执行和完整数据实验分开报告，不能由导入成功推断实验效果。

本次仅合入 `src_27b_26120504` 的 baseline／detector 链路；项目 Agent 保留 `src_26120302_1206_3` 的窗口工具历史、发现索引、邻居聚合和恢复语义，不以服务器 Agent 的旧实现覆盖。以下原有上游机制说明来自合入版本；其历史验证不自动视为本次组合后的验证。

执行细节见 [detector 协议](detector-experiment-protocol.md)、[仓库结构](repository-layout.md) 和 [工具协议](tools.md)。新增方法时，本文是必更新的比较记录。

## 评估结果的含义与位置

以下路径相对于项目输出根目录。Agent 使用 `<数据集>/agent/<实验>/results/agent/`，LLM 或调查系统 baseline 使用 `<数据集>/baselines/<实验>/results/<方法>/`，独立 detector 使用 `<数据集>/<实验>/results/<方法>/`。同一实验的 `predictions/` 保存预测原文，`results/` 保存评价结果和资源统计。仅使用相同测试范围、图节点总体、真值版本和信息权限的实验做效果对比；限定窗口实验须报告实际范围。

| 评价问题 | 计算方式与解释 | 分类结果 |
|---|---|---|
| 全程找到了哪些实体 | 系统取最终活动告警提交的 UUID 并集，detector 取全部过阈值评分行的 UUID 并集。与测试图内所有攻击真值节点的并集比较，交集为 TP，仅预测为 FP，仅真值为 FN，其余测试节点为 TN。跨窗同一 UUID 只计一次。告警提前命中同一 UUID 也可贡献静态 TP。 | Agent 的 `metrics.json` 与 `node_comparison.json`；后者分别列首次发布并集与最终有效并集。detector 和系统 baseline 的 `metrics.json` 及 `true-positive-nodes.csv`、`false-positive-nodes.csv`、`false-negative-nodes.csv`。 |
| 覆盖了哪些攻击 | 对每起攻击，预测集合与其真值节点有交集即记覆盖；交集大小除以该攻击真值节点数为节点覆盖率。攻击召回是已覆盖攻击数除以总数。这是 ORTHRUS、PIDSMaker 式节点覆盖，不能据此推断命中时刻。 | Agent 的 `per_attack.json` 中 `detected` 和 `node_coverage`；其他方法的 `metrics.json` 中 `per_attack`。 |
| 最终告警如何对应攻击 | 在最终活动告警与攻击之间做一对一匹配，优先最大化有节点交集的匹配个数，再按重合节点数打破平局。报告匹配数、剩余告警及未匹配攻击；共享一个节点不能证明还原了攻击步骤。 | 系统的 `metrics.json → alert_graph`；Agent 的 `per_attack.json → <campaign> → final_matched_alert_id`。独立 detector 不构造告警图。 |
| 调查系统在回放到哪一窗时首次给出有效证据 | 对每起攻击，遍历正式保存的告警历史版本：版本当时 active、更新窗末端不早于攻击起点，并且该版本所引用的一条证据边在攻击区间 `[start,end)` 内，其端点是该版本提交的真值节点。取最早合格版本的**更新窗末端**减官方攻击起点，单位秒。后来移除节点仍保留首次检出；攻击结束后回溯出攻击期证据也可合格。同窗并列用告警 ID、版本号选择展示样本，同窗延迟相同。无命中时为 null。 | Agent 的 `per_attack.json → <campaign> → event_time_detection`；流式调查 baseline 的 `metrics.json → per_attack_ttd[] → event_time_detection`。两者均在 `metrics.json → streaming → event_time_detection` 报告命中数、总攻击数和已命中样本的时延分布。 |
| Agent 实际调查了多久才正确报告 | 准入仍需该版本自己的攻击期证据。时钟从攻击起始窗开放时的累计调查秒数开始，到合格告警版本实际发布时的累计调查秒数截止。缺起始窗或发布时间记录时无法据此计算秒数。此指标用于相同运行条件的 Agent 版本对照。 | `per_attack.json → <campaign> → first_detection.agent_investigation_ttd_seconds`，结合 `window_timings.json` 的窗口及版本发布记录。 |
| 独立 detector 何时首次提供相关线索 | 首个过阈值评分行包含该攻击的真值节点，且评分发布窗末端 ≥ 攻击起点；用窗末端减起点。该口径不验证调查证据边，Agent 又以 detector 作为输入，因此只解释线索何时可用。 | detector 的 `metrics.json → first_hit`、`detection_delay_seconds`、`campaign_hits`。 |
| 实际运行成本 | 分别报告调查、工具、模型调用及资源耗用；预取与调查可以重叠。离线重构能读取整个输入，没有逐窗在线 TTD。 | 对应方法的 `resources.json`；Agent 另有 `tool_use.json`、`window_timings.json`。 |

例如攻击在 18:30 开始，第 5 窗 17:45 的版本只命中共享节点，仍可贡献最终节点覆盖；若到 18:45 才首次提交带合格证据的版本，事件时间 TTD 为 900 秒。18:30 窗末端等于起点本身不足以证明检出，因为该窗释放的事件均早于 18:30。若没有合格版本，静态覆盖仍可能为真。只有输出逐窗正式告警且保存当时证据的调查系统才能填入同一事件时间列。该指标衡量数据可见边界，不测机器耗时，也不证明证据边本身是已标注恶意边。

流式 baseline 的旧字段 `per_attack_ttd[].ttd_seconds` 仅在最终有效告警的持续命中版本中寻找首报。跨系统新表应读上述共同的 `event_time_detection.ttd_seconds`。旧实验指标按对应历史源码解释；缺少新字段的旧文件不应填作零。攻击级汇总时同时列出分母和未检出数，避免只比较已命中的延迟。静态覆盖依据可参照 [ORTHRUS 原论文](https://www.usenix.org/system/files/usenixsecurity25-jiang-baoxiang.pdf) 和 [PIDSMaker 指标说明](https://ubc-provenance.github.io/PIDSMaker/guide/evaluation/)。

## 已接入 detector

| 方法 | 保留的机制 | 为统一协议做出的调整 | 边界与状态 |
| --- | --- | --- | --- |
| VELOX | PIDSMaker 对应版本的词向量、线性编码及关系预测网络。 | 正常 train 拟合词向量；固定末轮；正常 validation 最大损失阈值；共享十五分钟图、UUID 与独立评价。 | 已有训练与冻结推理入口；不是按测试指标选最优轮次的上游实验。 |
| ORTHRUS | 作者分词、Word2Vec、时序邻居、注意力和边损失。 | 正常 train 拟合特征；固定末轮；正常 validation 最大边损失；时间状态按既定重置/继承规则运行。 | 已接入；不将测试标签用于轮次或阈值选择。 |
| NODLINK | 双 FastText、随机 VAE、稳定性加权分数与流式图状态。 | 按训练损失选模，训练分数 Q80 校准；训练与推理统一进程名查找和稳定性权重；原生文本身份映射回公开 UUID。 | 已接入；内部十秒图更新不改变外层十五分钟发布；不是固定单节点确定性 AE。 |
| OCR-APT detector | 分类型关系卷积、一类学习、关系度数与空闲时间特征、异常子图处理。 | 空闲时间缩放只拟合 train；按类型固定末轮；正常 validation 分类型 Q99.9；子图只访问当前窗口；项目固定种子。 | 已接入。此 detector 不包含作者的 LLM 攻击重构、叙事和报告；完整系统另列于下表，不能将二者混用。 |
| FLASH | 官方 THEIA 的 CBOW、GraphSAGE、训练节点剪枝、连续快照和置信度接受规则。 | 所有分区使用预先固定的 THEIA 参数；共享三类节点、日期和图；train-only 词向量；保留二十快照和固定 0.53 门槛，不用正常 validation 重新拟合。 | 已接入；不采用嵌入回收数据库，不声称复现所有数据集的独立 notebook。 |
| MAGIC | 实体类型图、掩码 GMAE、结构重构与正常训练嵌入 kNN。 | 共享类型/关系及窗口；同有向端点取首边；固定末轮；完整正常 train 参照；正常 validation 最大分数替代攻击标签/测试均值选阈值；DGL 运算改写为 PyTorch/PyG。 | 已接入；短图掩码和样本不足按已记录规则处理，不声称随机序列与 DGL 逐位相同。 |
| ProvFusion | 双 GMAE、因果 MLP、三视图分数和七路多数投票。 | 作者实际日图改为十五分钟图；train-only Word2Vec；类别权重由当前 train 按论文公式计算；完整 validation 对齐三路分布，替代上游首图/末图校准；PyTorch/PyG 替代 DGL。 | 已接入；保留发布代码实际归一化和不等号规则。部分分区使用 README 再生成配置或预声明扩展配置；本地小样本闭环不代表完整服务器效果。 |

更细的数值运算适配、参数和已验证范围见 [detector 协议](detector-experiment-protocol.md)。既有 detector 产物能否复用，以其冻结配置、资源和输入协议一致为准；新增系统后处理不自动要求重新训练 detector。

## 系统级 baseline 与运行入口

系统 baseline 分别位于 `baselines/provseek/`、`baselines/ocr_apt/`、`baselines/provagent/`；共用命令、数据发布、调用记录、预测投影和独立评价位于 `baselines/` 外层。共用数据循环只推进可见范围，不接管方法内部角色编排。训练产物继续位于准备实验，调查产物与项目 Agent、detector 测试分开。

| 方法 | 保留机制 | 统一协议调整 | 实现与环境边界 |
| --- | --- | --- | --- |
| ProvSeek | 作者 smolagents 1.6.0 ToolCallingAgent / CodeAgent；调查、草稿正则提取后的定向跟进、安全复核；查询内低频桶和事件 AE。 | 正常 train 重训 AE，validation 最大误差阈值；原整库统计改为证据所在十五分钟窗口统计；类型查询改为原始 UUID 工具；最终明确恶意判断转统一告警；禁止从查询命中集合直接产生阳性。 | `workflow.py` 保留作者角色循环，不套项目 Agent；仅此方法需要 smolagents。没有使用作者附带 AE 权重或标签 CSV。 |
| OCR-APT | 已冻结的分类型 detector、异常子图；作者 IoC 提取→分报告→按八阶段汇总 IoC→综合报告→关键 IP/进程/文件补查一跳上下文→报告增强。原始提示词保留在方法目录。 | 共享三类实体、原始事件、UTC 分钟聚合、十五分钟可见边界；正常训练与阈值不变；新增独立的明确恶意 UUID 输出投影，叙事提及和全部子图成员不自动算阳性。 | 复用现有 detector；`cached` 读取已有完整项目评分，`native` 调用原常驻推理后端。向量模式复用服务器已有 LlamaIndex Core 分块器，保留作者的 1024 分块与 top-k=1；嵌入端点改用智谱 `embedding-3`（OpenAI 风格 `/embeddings`，2048 维，按 64 条分批），精确余弦检索和项目生成客户端替代第三方索引/供应商适配。`full_context` 使用完整相关文档，单列为不使用向量检索的适配，不作为默认路径。 |
| ProvAgent | 论文 §4 的身份/行为 InfoNCE、正常身份原型和半径、最近身份一致性；§5 的 Analyst→Investigator→Leader 假设验证→Reporter；正常参照按属性与行为两路查找。 | Word2Vec、GNN、原型和正常行为库仅用 train；身份半径优先用正常 validation，某身份没有验证实例时保留 train 半径。共享十五分钟图，原型和最近正常实例均冻结。流式保留跨窗有效报告；离线按原论文独立日级范围调查。 | **根据论文重实现，非作者源码复现**。官方仓库返回404，用户已明确授权自行重实现。只用已有 Torch、NumPy、Gensim 和项目模型接口；不引入 DGL、Faiss 或新 Agent 框架。不得把论文效果当作本实现结果。 |

### ProvSeek 具体调整

事件特征保留作者事件类型、源/目标类型、log1p 重复计数/出度/入度、两端属性长度，以及可选数据库类别。网络仍为输入→64→16→64→输入，中间 ReLU，评分为逐事件均方重构误差。作者没有提供训练脚本：补充 Adam、lr=0.001、weight_decay=0.00001、12轮，来源为已核对的 PIDSMaker NODLINK 配置；固定末轮、validation 最大误差采用本项目既有规则，batch size 是明确的工程配置，不能称为原作者训练参数。

`--cti disabled` 不加载情报、不创建 RAG 工具；`allowed` 才读取明确给定的作者档案中的 CTI 文本和 ada-002 向量，使用精确平方 L2 替代 Chroma 存储检索。两组使用同一冻结 AE 和评价函数；提示词均移除原始代码中具体测试攻击的 few-shot 答案。提供的向量库只有六个 TC 数据源，不能据此声称覆盖 OpTC 专用情报。嵌入端点和密钥环境变量由方法配置控制。

只对实际查询到的低频候选执行 AE，并复用已有分数；统计在事件所在窗口一次生成，不重复加载权重，不预计算整段测试分数。保留作者草稿路径/IP/进程提取、Firefox 排除、跟进 Agent 不开放 RAG 以及 Safety flagged/rewrite 分支。去除 Gradio 的额外界面补查。各窗重置作者内部消息，携带上一窗报告和有效告警，已发布历史证据仍可查；这项流式适配不等于原作者交互式全历史设置。

### OCR-APT 具体调整

已有 detector 模型和正常阈值直接复用，不因补齐系统后处理而重新训练。输入来自当前项目的异常子图及原始边，保留作者同秒动作去重和按分钟计数；全文/向量两种检索设置均在模型调用前执行真实 token 预算。向量模式复用作者 `SentenceSplitter(chunk_size=1024, paragraph_separator="\n")`，显式注入项目当前模型的 token 计数器和相同的 Punkt 分句算法，避免默认初始化额外下载编码表或 NLTK 数据；这会使分块边界随项目 tokenizer 改变。各文档的 IoC 提取与总结保留阶段消息，综合阶段也共享阶段历史。项目统一容量替代作者独立的旧 context/memory 数值，不静默截断超过预算的材料。

作者三次关键 IoC 上下文尝试和 IP→process→file 顺序保留。进程/文件补查使用同一次逻辑选择的两种类型上下文，显式记录这一数据访问适配。原生 IoC 文本存在性过滤保持在提取之后；没有新增逐事件审计或 UUID 歧义检查。最终 JSON 投影是评价适配调用，额外 LLM 成本计入总量，不把 Markdown 的所有提及当作恶意判断。

`cached` 不读取检测测试 `metrics.json` 或标签，仅消费冻结评分与窗口完成元数据；按已有分片窗口索引读取一次，不在每窗或每次补查重扫评分目录。记录为缓存复用开销，不能冒充 detector 冷推理。`native` 使用已有 `load_backends` 和 `WindowResult`，原生每窗资源与子图保存在本次调查的 `predictions/ocr_apt/detector/`。两种来源都不修改原 detector 产物。

### ProvAgent 论文重实现的明确选择

论文 §6.3 明确讨论的选定值包括 Word2Vec 32维、GNN 32维、2层、lr=1e-5、容忍率0.02。本实现采用这些值；其余不声称为官方默认：

- 式4允许一般聚合函数；选择有向入邻居加自身的均值聚合、线性层与 ReLU，不额外加反向边。
- 表1身份解析固定为进程路径 basename（缺失时命令首词）、文件 basename、远端服务端口（缺失时源端口）。语义摘要使用自身属性 token 加时间排序的一跳关系；平均 Word2Vec token 得到语义向量。操作计数 L2 归一；空闲时间 min/max/mean 按式2在节点内 min-max 缩放，单事件/恒定统计取零。
- 未公开训练轮数与正负例实现：使用12轮、Adam、weight_decay=1e-5（PIDSMaker 常用配置来源），temperature=0.1、batch=1024、每步两个独立窗口图属于预先声明的重实现选择。跨这两个图抽取同身份正例，排除自身和未选中的同身份实例作为负例；不为单例伪造正例。无任何正例的训练不能发布成已训练模型。
- 原型和正常实例参照均来自 train，按式7的经验顺序统计计算半径；改为优先 validation 的距离分布，缺失身份才回退 train。未知身份明确按异常处理，这是论文未定义边界的补充规则，不是作者结论。最近原型与正常实例均分块精确计算，不物化全实体×全参照距离矩阵。
- 正常参照的组成按论文附录 B.2 收敛：Analyst 提示词只写 "Run two comparisons: FAISS most-similar node and label-matched benign peers"，最近正常行为节点原文为单数、同伴数量未给出。本项目取最近正常行为参照 `nearest_count=1`、同标签良性同伴 `peer_count=10`，两者均为 `configs/baselines/provagent.yaml` 的可配置默认值，不写死在代码里；论文未给数字，它们属于工程选择。论文同样未规定证据事件量，本项目按项目分页口径补充 `clue_event_limit=100`（线索只带最近 100 条一跳事件）与 `reference_event_limit=100`（每个参照取该窗口内最早的 100 条），两者均为可配置值；该截断不改变评分、原型或告警投影口径，只限制每次 analyst 调用的输入规模。
- MAI 保留四角色职责及正常同伴/最近行为双参照；完整 prompt 不可得，当前提示词按论文重写。Leader 可以撤销 IoC、提出有具体 UUID 的假设，由 Analyst 再验证；Reporter 只投影已验证结论。额外轮数上限耗尽属于**未完成失败**，不输出阴性完成指标。
- 离线沿用论文 §7 的日级独立调查和每日单 campaign 假设，历史上下文限定当日；流式按十五分钟发布，保留上一窗报告与有效告警，已发布历史证据仍可补查，属于明确扩展，不宣称复现原论文日图指标。EPD 的训练与推理均使用项目十五分钟图。

## 协议、模型和指标

`--protocol streaming`：复用现有完整十五分钟日历和 TimeGatedReplayEngine；方法只访问已发布事件。最终有效告警 UUID 并集调用原有 `evaluate_run`，保留告警版本、时间证据要求以及原有节点/攻击/告警图/TTD 口径。

`--protocol offline`：仍沿用相同共享预处理和 train/validation/test，整个测试段发布后才开始 LLM 取证；ProvAgent 内部保留日级边界。节点和攻击指标调用现有 `evaluate_node_submission`；告警图与流式/项目 Agent 复用同一个 `alert_graph_metrics` 和 `graph_matching`。没有在线告警发布时间，因此 TTD、在线窗口延迟、实时系数为 null，不填0、不用报告时间反推。两组不能混排为同一可见性下的主表。

`--llm-model` 接受现有 `models.yaml` 注册名；所有角色、子调用、补查和最终投影统一复用项目 API/vLLM、tokenizer、thinking 和256K默认预算。`--set` 只覆盖对应模型配置并冻结保存。所有实际生成调用累计输入、输出、缓存及可得的思考 token；缺失统计保持 null。嵌入用量单独保存；未配置真实价格/未取得子服务 GPU 数据时不补造美元或 GPU 时间。工具次数标明单位：ProvSeek 是作者框架动作（包括 final_answer/代码动作），其他固定流程是明确的数据访问操作，不能将不同动作粒度冒充同单位收益。

2026-12-08，本地模型适配迁入 `models/`，作者框架桥接归入 `baselines/model.py`。Qwen 的 HTTP 历史消息与本地计数使用相同转换，原生工具继续使用 auto；新服务由官方插件入口装载共享解析器。各 baseline 的作者循环、共享数据与划分、训练与校准、CTI 权限、输出评价沿用本文对应说明，本轮不改变这些实验协议。验证覆盖适配导入、真实调查响应离线解析与模板计数，不包含 baseline 整轮实测或 SFT/RL；不能据此宣称各 baseline 的实验结果已重新验证。

默认调查使用 CPU 执行小型 AE/EPD；原生 OCR 子进程通过 `--detector-gpu` 选卡。本地 LLM 通过 `--llm-gpu` 和已有 vLLM 配置选卡；协调进程不暴露 GPU。统一框架步骤与子图资源保留真实来源，不能由 CPU 主进程计数推断子服务完整显存。

## 命令与产物

从 `src/` 启动，脚本使用外层 `.venv/bin/python`；`PYTHON` 可按现有脚本惯例覆盖。准备与训练分开，脚本默认先无标签运行再独立评价，失败不加载标签。也可显式指定 `run` 或 `evaluate`。

```bash
# 复用已准备的正常共享图；训练模型留在准备/训练实验中。
bash scripts/eval_base_llm.sh train --baseline provseek \
  --datasets_name theia_e3 --prepare_path 26112802
bash scripts/eval_base_llm.sh train --baseline provagent \
  --datasets_name theia_e3 --prepare_path 26112802 --gpu 5

# ProvSeek 两个 CTI 组，共用同一 AE。
bash scripts/eval_base_llm.sh --baseline provseek \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name ps_no_cti \
  --llm-model glm-5.3 --protocol streaming --cti disabled
bash scripts/eval_base_llm.sh --baseline provseek \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name ps_cti \
  --llm-model glm-5.3 --protocol streaming --cti allowed --cti-archive /path/to/provseek-anonymous-DDDD.zip

# OCR 完整系统：复用已完成的 detector 测试评分，不重新训练。
bash scripts/eval_base_llm.sh --baseline ocr_apt \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name ocr_stream \
  --llm-model glm-5.3 --protocol streaming --detector-source cached --retrieval full_context
# 改用原生冻结模型时，选择 native 并传 --detector-gpu 5。
# 保留原向量检索时用 --retrieval vector，并提供配置对应的嵌入 API 密钥。

bash scripts/eval_base_llm.sh --baseline provagent \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name pa_offline \
  --llm-model glm-5.3 --protocol offline

# 单独重评已经完整结束的调查，不重跑 detector 或 LLM。
bash scripts/eval_base_llm.sh evaluate --baseline ocr_apt \
  --datasets_name theia_e3 --exp_name ocr_stream
```

运行前配置 LLM 密钥环境变量；本地模型改用注册名并传 `--llm-gpu N [M ...]`，不同时传 API 模型卡。CTI/向量检索的嵌入模型独立于生成模型，不因替换 LLM 自动改动。

```text
outputs/<dataset>/
├── <prepare_or_fit>/                  共享准备与冻结训练资源，原布局不变
│   └── artifacts/<method>/            model、features、state、calibration
└── baselines/<exp_name>/              与 agent/<exp_name> 平行，互不覆盖
    ├── artifacts/<method>/            ProvSeek allowed 的 CTI；不保存方法专属 universe
    ├── results/<method>/              config.yaml、run.json、resources.json、metrics.json、TP/FP/FN CSV
    ├── predictions/<method>/          investigation.json、report.md、window-*.json、detector/
    ├── traces/<method>/calls/win-*/    call-*.json：真实模型输入、响应、用量与耗时
    ├── traces/<method>/tools/win-*/    实际取证操作与反馈
    ├── traces/<method>/steps/win-*/    作者框架步骤（适用时）
    ├── logs/<method>/                 run.log；自管模型另有 vllm.log
    └── runtime/<method>/              已发布证据库和自管 LLM 服务目录
```

目录都从 `MethodPaths` 与 `paths.yaml` 的 outputs 根派生，不在每个方法重复维护路径。`run.json` 的 complete 只在全测试段结束、结果和资源保存成功后写入；失败保留现场，不能评价成完整运行。目前 baseline 不支持断点续跑，重跑使用新实验名。`true-positive-nodes.csv` 只保存 TP，与现有 detector 口径相同，不是所有预测阳性节点。

## 合入来源版本的环境与历史验证记录

2026-12-04只读核对学校服务器：Python3.11.18、glibc2.31、Torch2.10.0+cu128、PyG2.8.1、NumPy2.2.6、Gensim4.4.0、transformers5.20.2、LlamaIndex Core0.14.25；smolagents 及其声明依赖 markdownify、duckduckgo-search 未安装，后两者列入安装输入，但不启用网页搜索工具。阿里云、清华 smolagents simple 索引均返回200且包含1.6.0。未安装依赖、未上传源码、未运行真实实验。

统一环境安装输入为 `requirements-baselines.txt`，递归引用基础依赖，仅补齐实际使用的框架；保留现有正确版本，不安装作者旧 Conda 环境，不新增 DGL/Faiss/CUDA 扩展。OCR-APT 全文模式与 ProvAgent 不需要额外的 smolagents 或嵌入 API；ProvSeek 才加载 smolagents。读取到镜像和版本元数据不等于完整依赖解析、CUDA执行或真实实验已验证。

合入来源版本记录过下列小样本功能验证（本次未重新执行这些完整链路）：ProvSeek 的真实 AE 训练、作者特征与 MSE 对照、真实 smolagents 角色循环，以及 CTI 开/关乘 streaming/offline 四组均通过；ProvAgent 的词向量、对比训练、原型推理、正常参照读取与四角色调查闭环通过；OCR-APT 的已有评分分片读取、原生报告阶段、显式恶意节点投影通过。三种方法均接入现有独立评估并保存分类产物，离线 TTD 不伪造时间。LLM 响应和嵌入 API 在这些测试中受控替代，合成图不代表真实检测效果。

来源版本还记录过原生 SentenceSplitter 与向量检索、定向 GNN 均值公式、分块最近邻与全距离计算的一致性、评价函数拆分前后的结果一致性、共用训练命令的暂存发布和已有权重保留。OCR 原生后端以真实 `WindowResult` 数据结构替代后端进程检查接线与遥测保存，未执行 CUDA。调查轮数耗尽会失败；失败运行在读取标签前被评价入口拒绝。脚本帮助入口、Shell 语法、Python 语法与新模块中文文档字符串检查通过。

尚未验证学校环境完整依赖安装、真实模型 API、自管 vLLM、原生 OCR CUDA 推理和全量数据实验。尤其不能将本地 CPU 闭环或服务器包版本核对视为这些验证已完成。

## 尚未接入

DUPIN 和 ProvX 仍未接入：原方法包含攻击标注训练，与当前 benign-only detector 权限不同；不能静默改成无监督方法后仍称原方法。其可行性分析不构成实施或正式效果证明。

## Agent 调查能力描述（2026-12-05）

来源版本中 VELOX、ORTHRUS、NODLINK、MAGIC 的 spec.description 按实际评分对象、可补充的调查信息和证据回查方式重写。保留原作者模型、特征、正常训练/校准、窗口及冻结资源、输出粒度和评分公式，独立 detector 与 baseline 对齐协议不变；共享数据、划分、CTI 权限与评价口径沿用本文。变化仅作用于新准备实验的 Agent 可见能力文字及 system/tool 调查约定，未宣称攻击类型专长或实测互补增益；历史实验读取其冻结描述。局部模拟只验证目录到上下文的调用链、工具合同和已提交输出，不代表真实模型/生产数据效果。

## 2026-12-07 统一总体及本地合入范围

唯一生产入口是 `data_process.sh` 的共享准备阶段，输出 `outputs/<dataset>/<prepare_path>/artifacts/shared/universe.json`。Agent、detector、ProvSeek、ProvAgent、OCR-APT 的正式评价读取同一份纯 UUID 列表；通用评价入口使用 `--prepare_path`，不再接收任意 `--universe` 路径。完整测试日期、关系白名单、原始索引和源日边界复用回放数据读取，不用方法内部采样或调查实际覆盖节点改变评价总体。评价不改变原有训练、校准、CTI 权限、预测投影及节点／攻击／告警／时延定义。

用户确认 baseline 权重统一位于原共享准备目录，取消独立训练实验目录：ProvSeek／ProvAgent 训练使用 `--prepare_path`，不接受 `--exp_name`；运行和评价使用保存的同一 `prepare_path`。OCR-APT 系统复用 detector 的缓存或冻结原生推理。训练、完整模型调查和学习奖励的运行时可见状态不因共享总体改变。

已有纯 UUID 总体直接复用；缺失时 `--universe-only` 只读测试 Parquet 并补总体，不重做数据处理、特征化和训练。detector `--evaluate-only` 只读取已有评分、窗口及资源记录重算效果指标，不启动推理或改写原资源成本。历史结果保留，格式不同的实验用精确归档源码，不新增旧路径回退。

本次验证范围单独记录于开发流程；服务器完整训练、GPU 推理、真实外部模型生成、CTI API 和嵌入服务未因代码合入而重新验证，不把已有报告或历史验证当作本次实验结果。

本次保留本目录 `configs/agent.yaml` 的默认 detector 选择：VELOX、ORTHRUS、OCR-APT、NODLINK；合入 ProvFusion 注册不会自动替换 Agent 的选择、提示词、消息协议、采样或恢复机制。仅补齐 baseline 模型适配函数和可选日志位置。实际本地验证及所用依赖差异见 [开发流程](development.md#2026-12-07-本地验证范围)。

## 历史思考回传适配（2026-12-09）

供应商对多轮历史中 assistant 思考字段的要求不一致，统一在 `models/configuration.py` 的 `HISTORY_REASONING_POLICIES` 登记：DeepSeek 与 GLM 为 required，Qwen 为 optional，未登记家族按 ignore 处理。`providers.py::chat_payload` 按该策略保留或剔除请求消息的 `reasoning_content`，本地 vLLM 继续由 Qwen 模板单独处理；`baselines/model.py` 的 smolagents 桥接以轮次标识旁路保存本模型产生的思考并在后续请求补回，因为 smolagents 1.6.0 的 `ChatMessage` 只有 role/content/tool_calls，无法承载该字段。该适配只改变传输字段，不改变各 baseline 的提示词、角色循环、数据划分、训练校准、CTI 权限与评价口径。Gemini 的 thought signature 与 OpenAI Responses 的 reasoning items 需要各自的字段映射，尚未接入。验证范围限于代码路径与请求构造，未包含真实 API 整轮实验。

## OCR-APT 嵌入供应商替换（2026-12-09）

作者原始实现使用 OpenAI `text-embedding-3-large`（`SIM_TOP_K=1`、`chunk_size=1024`、`ChatMemoryBuffer token_limit=50000`）。学校服务器不能依赖境外端点，本次仅替换嵌入供应商为智谱 `embedding-3`（`https://open.bigmodel.cn/api/paas/v4/embeddings`，默认 2048 维，密钥变量 `ZHIPU_API_KEY`），并按供应商单批 64 条限制分批请求；分块大小、top-1 检索、提示词、报告流程与评价口径均保持作者设置。`full_context` 仍作为不使用嵌入 API 的备选模式，不再作为默认。该替换改变了向量空间，因此与使用 OpenAI 嵌入的历史结果不可直接比较。验证范围限于端点连通与请求构造，未包含真实调查整轮运行。
