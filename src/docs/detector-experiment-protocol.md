# Detector 实验边界

2026-11-29。实验边界、主方案及 15 分钟窗口要求已确认。代码按统一训练入口实现；真实数据联合运行与硬件吞吐仍需验证。

## 已确认原则

- 模型、特征、损失、优化参数逐项对照固定版本原码。
- 特征拟合与模型训练使用 benign train；验证与测试复用冻结特征资源。
- checkpoint 选择使用可在 benign validation 上成立的准则。原准则依赖攻击标签时明确替换规则并记录适配。
- 部署阈值可由 benign validation 确定；分位数和方法选择在测试前固定。正常验证集不能估计攻击召回。
- 测试标签只进入独立评估，测试指标不能选择 checkpoint、阈值或参数。
- 按方法明确状态重置、预热和继承；分别检查词表、归一化、权重和时间状态。

## 本地实现

| 方法 | 训练与校准 | 实现 |
|---|---|---|
| VELOX | 固定末轮，benign validation 最大重构分数阈值。 | detectors/training.py::train_velox、models/velox.py |
| ORTHRUS | 原生 6 轮末轮，benign validation 最大边损失阈值。 | detectors/training.py::train_orthrus、models/orthrus.py |
| NODLINK | 最低训练损失轮次，按在线稳定性加权分数计算 benign train Q80。 | detectors/training.py::train_nodlink、features/nodlink.py、models/nodlink.py |
| OCR-APT | 按类型独立训练固定末轮，benign validation 按类型 Q99.9。 | detectors/training.py::OCRAPTTrainer、models/ocr_apt.py |
| FLASH | 统一采用官方 THEIA 参数，保留 20 个连续快照；任一快照类型正确且置信度 >0.53 即正常。正常验证只统计固定门槛结果，不重拟合阈值。 | detectors/training.py::train_flash、features/flash.py、models/flash.py |
| MAGIC | 官方实体模型 50 轮固定末轮；正常 train 嵌入构建 kNN 参照，正常 validation 最大分数为阈值。 | detectors/training.py::train_magic、features/magic.py、models/magic.py |

固定上游版本、授权和方法适配见 THIRD_PARTY_NOTICES.md。训练和冻结推理不导入 baseline/。

FLASH 复用 `data_process.sh` 的共享数据、三类节点和既定日期划分；Word2Vec 只使用 benign train，validation 与 test 各自只编码当前窗口。保留有向多重边、完整两跳入邻居、官方按批置信度公式和训练节点剪枝，不使用嵌入复用数据库。类别数由统一词表确定，空向量维数取模型实际维数。所有分区使用同一 THEIA 参数配置，属于公共流程适配，不宣称复现每个数据集的独立 notebook。20 个快照保存在 `artifacts/flash/model/weights.pt` 的 `snapshots` 字段；特征在 `features/word2vec.model`、`features/train/` 和 `features/validation/`，固定门槛在 `calibration.json`。`results/flash/fit.json` 记录快照数量。评分为没有快照接受时的 1，或接受快照中最小的 `1-confidence`，不是异常概率；被接受的节点分数小于 0.47。推理没有动态图历史，只在续算状态保存窗口游标。

FLASH 使用同一训练和测试入口的 `--detector_name flash`。Agent 默认仍为原四个方法，启用 FLASH 时显式修改 `configs/agent.yaml` 的 `defaults.detectors` 或使用对应配置覆盖；推理设备在 `configs/execution.yaml` 中已注册。

MAGIC 同样通过训练和独立测试入口的 `--detector_name magic` 选择，直接使用现有 `data_process.sh` 的固定划分与图存储。三类节点和关系采用共享词表，单窗有向端点对保留首边；不会再次调整共享事件方向。训练保留官方实体模型与优化参数，逐窗图更新，选定固定末轮；参照包含全部正常训练节点窗口嵌入，不截断或去重。CADETS E3 的 k=200，其余注册分区默认 k=10。标准化与正常 kNN 均距只从 train 拟合；validation 最大分数冻结后，测试用严格 `score > threshold` 判断。原码按攻击召回选阈值和 PIDSMaker 按测试分数均值选阈值都不进入本流程。

`artifacts/magic/features/train/`、`features/validation/` 保存类型图；`model/weights.pt` 保存末轮网络，`model/state/knn-reference.npz` 唯一保存训练参照、均值、标准差及正常均距，`calibration.json` 保存阈值。实际算法配置、训练选模、资源开销和评估结果沿用 `results/magic/`；进度与训练损失在 `logs/magic/`。独立测试复用统一窗口回放、评分流和 TP/FP/FN 导出。续算状态只保存窗口位置，不重复保存训练参照。MAGIC 与 FLASH 的 Agent 默认选择、工具及提示词接入方式本次保持现状。

边注意力已适配为 PyTorch 张量计算，未添加 DGL 依赖。保留官方实际未启用归一化层的行为，负边由已有 PyG 均匀采样；不宣称与 DGL 的随机序列逐位一致。针对短窗口，至少掩码一个节点，正边采样数量不超过图中实际边数。标准差与参照均距的数值下限沿用 PIDSMaker 的退化嵌入处理，细节记录于 THIRD_PARTY_NOTICES.md；这些属于模型数值运算，不添加逐记录审计或校验。

## 已确认主方案

1. VELOX 与 ORTHRUS 采用固定轮数末轮选模，核对上游对应参数和状态重置。
2. NODLINK 使用训练损失选模及稳定性加权 benign train Q80 阈值。训练与在线评分共用 NodlinkScorer，统一进程名称查找与稳定性权重，修正原码 JSON 键类型不匹配而跳过权重的问题。训练校准与在线评分均在存在稳定性权重时使用 `重构损失 / (log(稳定性权重) + 1)`，缺失权重时保留原始损失；Q80 使用 NumPy 默认线性分位数。该项属于明确记录的原码修正，不宣称未经修改。保存实际选中权重和轮次。
3. OCR-APT 采用预先固定轮数的末轮模型，采用固定训练终点选择准则。contamination 在测试前固定，当前原码值 0.001 写入方法配置，禁止根据测试攻击比例设置。
4. 统一规定评分单位、聚合和阈值比较关系，再固定阈值来源。单事件、节点、节点窗口和子图的分位数不可混用。
5. 训练态、验证态与测试初始态明确保存和重置。预热只使用任务起点前允许观察的事件；有权读取数据不代表可以更新冻结词表或权重。
6. 学习策略使用的 Agent-Train 数据分区与 detector 内部 benign train/validation/test 日期是两层划分。Agent RL 可在 Agent-Train 的攻击轨迹上获取奖励，Agent-Test 标签仅用于最终独立评估。

当前 ORTHRUS 冻结后端初始化会装载 train 状态并回放 validation。是否满足每个任务起点的时间边界，需要逐分区日历核对。NODLINK 验证回放与测试图状态、随机状态的隔离也须核对。

## 已确认的 15 分钟环境窗口

- 环境以数据事件时间的半开区间 [t, t + 900 秒) 发布窗口。边界事件归下一窗口，四个 detector 使用相同的窗口范围和可见时间。
- 攻击时段的四路推理均通过这一接口执行。四个 detector 持续处理公开回放窗口，Agent 查询只读取已发布结果。窗口目录不能透露攻击标签或攻击起止时间。
- 方法内部保留经核验的原生计算粒度。若方法使用更短的时间步，在同一个 15 分钟环境窗内按顺序执行这些时间步；窗口外层只负责发布结果。原生状态不能因为环境窗口切换而被任意清空。
- 外层汇集结果时保留对象身份、评分时间与原始分数。若需要节点最大值等聚合，必须明确聚合定义，并用同样的评分单位确定阈值；不得把单步阈值直接用于新聚合分数。
- 四路结果均完成后发布当前窗口。结果带处理状态和实际覆盖范围；失败或尚未就绪不能表现为空异常结果。下一窗预计算与当前窗的 Agent 可见状态分离。
- 推理只使用当前及过去可见事件，冻结权重、词表与归一化资源。跨窗继承方法规定的图、邻居与时序状态，恢复后从已提交边界继续。
- 空事件窗口和不连续公开日期遵守统一日历，明确状态如何推进。检查窗口边界、内部时间步边界及最后一个时间步，确保事件无重复或遗漏。
- 验证相同事件流按连续执行、15 分钟分段执行及中断恢复执行时，分数和状态符合各方法预期。检查四路结果覆盖、时间可见性及校准单位一致性。
- 15 分钟首先定义数据时间窗口。实时持续运行另测墙钟耗时、四路并行峰值资源及窗口积压；满足窗口接口不能代替满足实时吞吐。

## 验证与执行范围

当前实现的训练、窗口推理和恢复应分别验证；小型链路检查不能代表真实数据检测效果、显存峰值或持续吞吐。历史验证记录保留在本地归档，不作为当前提交已重新执行相同实验的证明。

独立共享阶段由 `scripts/data_process.sh` 准备正常窗口和图；`scripts/run_detectors.sh` 要求数据集、方法、GPU 和实验名，只做该方法特征化、训练与校准。多个方法可以在独立 tmux 中启动，共享输入不重复构建；Agent 四路推理并发另由 `configs/execution.yaml` 的 `detector_inference` 控制。

## 统一执行与测量口径
--datasets_name 选择具体数据集，不将研究划分作为检测器训练门禁。每个数据集训练仅开放 benign train/val；测试日期由环境日历独立读取。preprocessing/featurization.py 不导出测试特征，detectors/features/ 保留四方法的特征计算。训练与校准生成冻结资源后停止。

独立测试和 Agent 共用完整十五分钟回放及冻结窗口推理实现；独立测试每次通过 `--detector_name`、`--gpu` 指定一个方法，Agent 仍按配置并发四路。测试结束后加载标签，复用 metrics.py 报告固定节点总体上的混淆矩阵、Precision/Recall/F1/MCC、逐攻击节点覆盖和命中、首个攻击开始后的异常窗口发布延迟。未检出延迟为 null；没有边标签或完整攻击链标注时，不宣称能够计算边级攻击效果或完整链恢复指标。

`results/shared/resources.json` 记录共享准备入口首次调用开销；各方法 `resources.json` 将方法预处理与训练校准开销分开。已有产物复用开销不能冒充原始构建成本。CPU RSS 为 50 ms 采样峰值，训练 CUDA 为当前阶段 PyTorch 峰值；独立测试报告模型装载、完整窗口推理、总流程耗时、超出 900 秒的窗口数及进程资源峰值。窗口语义通过不代表双 A800 实时吞吐已经达标，真实硬件性能仍需实测。

公开日期核对：cadets_e3、fivedirections_e3、trace_e3、fivedirections_e5 的正常训练/验证日期并非全部早于首个测试日。当前严格遵守既定 benign 划分，属于离线训练后冻结回放；不据此声称严格时序上线泛化。若要验证该额外命题，需单独预先确认按时间重划训练/验证的实验协议，不在本实现中静默更改数据划分。

## OCR-APT 作为 detector 的能力边界

OCR-APT 在 Agent 环境中只执行冻结特征变换、分类型模型评分、阈值判断和异常子图提取，按 15 分钟窗口向工具发布异常线索与原始事件引用。原方法的 LLM 攻击重构、攻击叙事和调查报告生成均不进入该 detector 调用链。攻击调查、证据判断与告警由外层 Agent 完成。

当前代码链路为 detectors/native.py 的 OCRRuntime → inference.py 的 ocr_scores / ocr_score_rows → models/ocr_subgraphs.py 的 score_window_subgraphs。子图关联、扩展和去重属于图处理，可保留；它们与 LLM 攻击重构分别处理。该边界不应设计成可开启 LLM 的配置开关。

## 节点清单与时延输出

`results/<method>/true-positive-nodes.csv` 按用户约定只保存 TP（正确检出的攻击节点），不是全部预测阳性节点；`false-positive-nodes.csv` 保存 FP，`false-negative-nodes.csv` 保存 FN。三份清单均按 UUID 跨窗口去重，表头为 `node_uuid`，由现有预测集合与评估范围内标签集合直接求交差集，`metrics.json` 只保存路径引用。图外真实标签仍由 evaluation_scope 单独报告，不算作本次 FN。

攻击时延为 `(first_hit.window_end_ns - official_attack_start_ns) / 1e9`。first_hit 是首张包含该攻击任一标注节点、且发布时间不早于攻击起点的异常卡所在发布窗末。该口径按事件时间计算，不包含墙钟推理/排队耗时，也不要求卡内被评分事件本身晚于攻击开始；不能将它描述为严格的首个攻击事件告警时延。未命中为 null。

## ProvFusion 统一协议适配

2026-12-04。采用提供的 ProvFusion 发布源码，固定来源记录于 THIRD_PARTY_NOTICES.md。共享原始事件、三类节点、关系方向、train/validation/test 日期及独立评价完全沿用本项目；不引入作者 PostgreSQL 读取、索引标签、预先计算的测试分数或论文补充真值。

作者构图入口实际生成日图，十五分钟切图代码已注释。本实现改为当前完整十五分钟图，正常训练和验证同样使用该粒度；不以日图未来邻居补充早期窗口。因此属于统一协议适配，不宣称等价复现论文日图结果。静态图不跨窗继承邻居，恢复只保存窗口游标。空事件窗口不伪造图；短图至少掩码一个节点，属于明确的数值运算适配。

Word2Vec 和分词复用 ORTHRUS 的同源实现，只用 benign train 拟合：128 维 skip-gram、window=5、min_count=1、negative=5、50 轮、位置递减权重和归一化；进程使用路径及命令行，网络默认只用远端地址。词向量线程来自 execution.yaml，种子使用项目固定值42，未知词沿用零向量处理。作者直接查询全库节点的特征拟合方式不进入本流程。

图内有向同端点关系取并集、做 L1 归一化；不额外增加反向边。加入独立自环类型，供 GMAE 使用。属性图为类型独热加文本向量，结构图仅类型独热，两套 GMAE 独立训练；保留 GATv2 式边注意力、编码中间层 LayerNorm、共享 PReLU、单层 GAT 解码器、SCE、Adam 和余弦调度。因果 MLP 使用冻结属性图嵌入，按全部训练边打乱后分批训练；训练用类别加权 BCE，推理用未加权 BCE 在全部输出维度取均值，再向两端节点取最大值。真实自环不作为因果训练或评分对象。

为适应新日期划分，类别权重采用论文公式 sqrt((N-n_i)/n_i)，由当前 benign train 的合并非自环边一次性统计；某类无训练样本时权重为0。此规则替换作者发布代码中的人工固定／截断权重表，不能称为该固定表的未经修改复现。实际权重保存于 fit.json。所有阶段选固定末轮，不根据测试指标选参数。

结构 KNN 使用编码嵌入，属性 KNN 使用含类型独热的完整原始节点特征；保留全部正常训练节点窗口参照、k=10、平方欧氏距离均值和减训练均值的计算。分块查询与参照大小分别在方法配置维护，默认均2048；参照不足10个节点时截至实际数量。不复用 MAGIC 的标准化、距离比值或 k=200 特例。

三路原始分数按同一个节点窗口对齐，汇集全部正常 validation；修正原入口 KNN 只取第一张图、因果分布只留最后一张图的问题。先以右侧经验秩归一化，再从完整验证集拟合四路组合门槛。保留发布代码单视图门槛0.99999、因果分位为1时以原始损失/验证最大损失延拓、多视图先除以当前参与分数最大值加1e-8再按 α=5 做 softmax 加权、D1–D5使用≥而D6–D7使用>、最终票数≥4。延拓只作用于多视图组合，单视图仍使用未延拓分位。校准单位始终为节点窗口，不先对跨窗 UUID 分数取最大值。最终节点评价仍按既有规则跨窗去重。

`configs/detectors/provfusion.yaml` 保存预固定分区参数。已明确原始 hidden 的分区按作者 README 参数；THEIA E3 和 CLEARSCOPE E5 使用其中 hidden=64 的再生成配置，避免把缺失维数的历史产物猜成最佳参数。TRACE、FIVEDIRECTIONS 默认使用预固定 CADETS E3 配置，属于额外分区扩展，不称为作者在这些分区上的官方配置。修改这些业务参数应在测试前完成。

两套 GMAE、因果 MLP 统一保存在 model/weights.pt；完整训练参照及三路验证排序分布保存在 model/state/knn-reference.npz；七路门槛与部署票数门槛保存在 calibration.json。窗口评分的主分数为票数，原生 is_anomalous 决定判定；observation 给出结构／属性／因果的原始分数、分位及七路布尔结果。票数不是恶意概率。训练、独立评价通过既有入口的 --detector_name provfusion 选择；Agent 默认四个方法不自动改变。

环境采用现有 PyTorch/PyG/Gensim，不新增 DGL、Faiss 或二进制扩展；消息传递用张量算子表达作者公式，KNN 使用分块精确 top-k。2026-12-04 只读核对学校服务器项目环境为 Python3.11.18、Torch2.10.0+cu128、PyG2.8.1、NumPy2.2.6、Gensim4.4.0、glibc2.31，未装 DGL/Faiss。容器默认 nvcc 为12.1，这不代表项目专用12.8工具链不存在。检查过程中未安装依赖、未上传代码、未训练；不以包导入成功宣称 CUDA 实现、真实数据效果或900秒吞吐已验证。新增 DGL 依赖并未被禁止，但匹配当前版本的 DGL CUDA 安装与算子执行仍需独立验证。


## 共享测试评价总体

所有 detector 的独立评价和系统／Agent 评价统一读取共享准备目录的 `artifacts/shared/universe.json`，由完整测试范围有效事件的两端原始 UUID 去重得到。独立 detector 不再用本次回放的内存节点集合选择评价总体。该文件只服务独立评价，不进入特征拟合、训练、阈值选择或模型上下文。`data_process.sh --universe-only` 可为已有实验只补此文件，`eval_det_base.sh --evaluate-only` 可用现有评分重算评价，不需要重新训练、校准或测试推理。共享路径缺失时明确报错，不回退到方法专属文件。对齐记录见 [comparisons.md](comparisons.md)。

## 离线与在线节点评价

同一份最终产出支持两个评价实验，分别回答“结论对不对”和“来得及不及”。两者使用同一套 orthrus 标签文件与同一组官方攻击区间（`labels-manifest.json` 的 `attack_start_ns` / `attack_end_ns`），不引入新标签、新阈值或新超参数。

- **离线节点评价（已有）**：全测试期每节点一个样本，标签为 GT 成员；预测取最终活动告警的 `predicted_malicious_nodes` 并集；TP/FP/FN 与 Precision/Recall/F1 由 `node_metrics` 计算，FP 覆盖全测试期。无 TTD。
- **在线节点评价（本次新增）**：样本为（节点，900 秒回放窗口）对，主张是“在攻击仍在进行的窗口结束前认出该节点”。
  - 正样本窗口：GT ∩ universe 的节点在官方攻击区间内有**可见事件**（事件关系落在数据集白名单内），事件时间戳满足 `attack_start < t < attack_end`，且其所属 900 秒窗口在本段回放中实际存在；由 `build_positive_windows` 一次离线查询 Parquet 快照得到。
  - 认定状态：每个回放窗口结束时，取各告警谱系中 `updated_at` 不晚于窗口末端的最新版本；该版本 `status="active"` 时其 `predicted_malicious_nodes` 记为当时认定。窗口内新增、修订或撤回均按此规则生效。
  - TP：节点在至少一个自身正样本窗口结束时已被认定；FN：存在正样本窗口但全部未在窗口内认定；FP 沿用离线口径（最终活动告警并集中的非 GT 实体），因此 `precision = TP / (TP + FP)`，`recall = TP / (TP + FN)`，迟到只降低 precision/recall，不产生额外 FP。
  - 节点级 TTD：首次在正样本窗口内认定的窗口末端减该 campaign 官方开始时间，报分布与逐攻击首命中。
  - 诊断量（不进入主指标）：无正样本窗口的 GT 节点及原因（区间内无可见事件 / 事件窗口不在回放范围）、窗口外仍被持续认定的窗口数、迟到但最终正确的节点清单。

与 PIDSMaker `node_tw_evaluation` 的对齐与差异：窗口归属规则同源（官方攻击区间内事件、`start < t < end`、900 秒窗口、长寿命节点在非攻击窗口视为良性样本）；差异在于正样本限定为**可见关系与已回放窗口**，避免把系统不可见的事件计为漏检；FP 侧按上文保留实体级口径。本协议只实现 Agent 侧与 system 评价；detector 独立评价当前把逐窗口节点集累积为最终集（`summarize_ranked_scores`），其在线口径需要额外保留逐窗口阳性集合，单列后续工作。REAPr 版标签的敏感性分析不属于本节，另行冻结后实施。结果写入 `metrics.json` 的 `online_node`；缺少运行配置中的数据集身份时明确标记 `unavailable_missing_dataset_identity`，不回退、不推断。
