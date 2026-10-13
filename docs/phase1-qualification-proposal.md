# Phase 1 候选资格证据与待确认准入

> 本文为方案及历史讨论，不是启动授权。2026-10-11 起的执行约束以 [Phase1 当前工作约束](phase1-acceptance.md) 为准。

2026-09-26更新：用户要求不引入无来源超参数，接受完整“攻击覆盖—调查量”曲线及误报、耗时报告。原20张卡/窗口、1000张卡/分区、1000个UUID预算撤回；旧Jaccard/负担比例阈值与自动准入代码已移除。不是完整Phase 1验收声明。

## 已确认执行范围

只使用8个Agent-Train partitions，固定seeds=[12,42,3407,2026,2027]。core为Velox和ORTHRUS联合候选流；OCR-APT与NODLINK分别对照，不使用Agent-Test选择方法。Agent和所有baseline使用共同固定图全集，原GT不删，图外GT及完整campaign分母保留。

保留超过各自benign-calibrated阈值的完整异常候选流，不另加调查预算。按时间窗口推进，窗口内沿用校准percentile及固定template/内容hash排序；排序不读取GT。每个整卡前缀报告：已检查卡片数、去重UUID数、证据边数、检测campaign数和误报节点数。卡不可拆成按GT挑选的节点；未命中为null，不用任意预算+1填补。曲线是完整观察点，不增设采样网格或效果门槛。

所有seed分别展示，不取best seed，不把不同seed的预测合并。资格报告只输出私有证据，不生成公开admitted Registry。实时性按v3(3)原有四项门槛，由真实冷执行单独测量；离线报告生成耗时不是detector运行耗时。

## 准入语义及待确认事项

满足共同数据合同/实时性要求后，A（稳定补充攻击覆盖）或B（保持覆盖、降低调查负担）任一条可支持准入讨论，不要求两条都满足。最终判断须依据完整曲线及五个seed的原始结果，不再通过任意单点预算或无依据比例阈值自动决定。没有自动实施旧提案中的显著性门槛。

v3(3)还允许更细粒度或显著不同错误集合提供边际能力；报告应保留这类证据，不擅自从设计中删去路径。如何由真实证据作最终准入决定仍需确认，不能把“同意画曲线”理解为已批准候选。

## 来源

- [PIDSMaker / Sometimes Simpler is Better](https://www.usenix.org/conference/usenixsecurity25/presentation/bilot)：统一比较检测表现、调查负担与运行成本；不提供本项目候选Registry的通用阈值。
- [固定PIDSMaker node_evaluation.py](https://github.com/ubc-provenance/PIDSMaker/blob/32602734bc9f896be5fc0f03f0a185c967cd6624/pidsmaker/detection/evaluation_methods/node_evaluation.py)：节点与攻击级统一评估的工程来源。时间顺序卡片曲线是本项目基于已确认流式合同的报告，不冒称是上游原样方法。
- [KAIROS](https://arxiv.org/abs/2308.05034)：窗口执行时效性依据；本项目四项具体门槛直接来自v3(3)。


## 2026-09-27 原生分批与在线释放：用户已选择 A

用户已明确选择 A：保留 PIDSMaker 原生分批，并要求 Harness 对构图和检测执行提供明确返回。A 的方法选择已批准；实现与真实冷暖验证尚未完成。B 仅保留为未采用方案的说明，不是当前实现要求。

### 源码证据及限制

- 固定[PIDSMaker graph builder](https://github.com/ubc-provenance/PIDSMaker/blob/32602734bc9f896be5fc0f03f0a185c967cd6624/pidsmaker/preprocessing/build_graph_methods/build_default_graphs.py)先取严格日界内的白名单事件，按(timestamp,event_uuid)排序；每1024条才判断是否超过原生图的时间跨度，整日最后一批也强制结束图。最后一批即使恰好1024条，也可能依赖“它是最后一批”的整日知识。这是图构建批次，不应与神经网络输入mini-batch混为一谈。
- [KAIROS论文§4.3、§5.6](https://tfjmp.org/publications/2024-sp.pdf)给出按时间窗分析和对比处理耗时的依据；其[官方CADETS_E3/test.py](https://github.com/ubc-provenance/kairos/blob/main/DARPA/CADETS_E3/test.py)实际先处理seq_batches，再以批末时间检查窗口，预测后才更新memory。函数返回前没有无条件写出剩余edge_list的分支。不能拿该代码证明严格15分钟截断与原生方法等价。main检查日期为2026-09-27；它只作调研依据，尚未作为复用版本。
- [Apache Flink窗口文档](https://nightlies.apache.org/flink/flink-docs-stable/docs/dev/datastream/operators/windows/#default-triggers-of-windowassigners)明确区分计数触发与watermark越过窗口末尾的事件时间触发。可借鉴其“输入完整才关闭窗口”语义，不需要引入Flink依赖，也不能把这种通用工程规范说成PIDSMaker原算法。

### A：保留原生图与批次（已批准）

原生图的事件计数、融合范围、图内顺序和模型输入批次均保持固定上游语义；跨Agent窗口保留尚未完成的原生图。数据源按有序回放保证前缀完整，满1024条后按上游条件判断图是否结束，剩余图到已知日终才完成，不利用查询得到的未来行数提前判断末批。不论末批短于还是等于1024，都不能提前使用“当天再无事件”的未来信息。

Agent仍每15分钟获得一次当前已完成结果；有事件的窗口可能暂时没有新分数。score_event_time保留原事件时间，available_time另外记录输入完整及实际处理完成的时刻，查询同时满足两者的可见约束；等待原生图完成的延迟必须进入TTD/可用性报告，不能只报GPU运算时间。仍须通过设计已有实时性门槛，不因为允许延迟就自动准入。

这是本项目对原生离线算法的因果释放适配推论，不是上游已经提供的在线实现。验证需要覆盖跨Agent窗口同关系融合、最后短批、恰好整批、空窗口/日终、断点恢复；实际native冷执行与同协议暖缓存逐项比较。若真实延迟不理想，再向用户提交证据讨论B，不擅自切换。

### B：改为固定15分钟detector图（改变模型输入，需明确批准）

使用已确定的15分钟半开窗口，输入前缀完整后处理末尾不足1024条的批次；只在窗口内融合，模型状态仍依adapter约定持续或重置。该方案不新增时间超参数，但会改变图边数、融合范围、批次邻居及可能的模型分数，不能声称与固定PIDSMaker输出等价。必须统一修改训练、正常验证标定、混合流冷执行及暖缓存，重建相关artifact，并在论文明确为流式适配版本；Agent和基线仍使用相同U/标签范围。不能只修改cold后端而复用旧warm分数。

按已批准 A 先本地实现与真实 native 回归，再部署。最终候选准入与 Registry 冻结仍未批准。


### Harness 返回与可见性约定

本次调用处理成功不等于原生图已完成，也不等于检测判为正常。原生图尚未闭合时，应返回明确的等待输入状态；已闭合图完成推断和 ScoreStore 发布后，才返回可查询的完成状态。执行失败必须返回错误或回滚，不把失败伪装成空结果。可同时存在已完成结果与下一张尚未闭合的图，状态应分别表达。Agent 仍按原方案显式查询才看到异常卡片，不因后台完成主动注入全部结果。

工程参考：[SWE-agent 的 communicate](https://github.com/SWE-agent/SWE-agent/blob/main/sweagent/environment/swe_env.py)取得运行返回对象，读取输出并检查退出码；检查日期 2026-09-27。本项目借鉴结果与执行状态分离的接口思路，不复制其 shell 执行逻辑，也不借此增加队列、轮询超参数或改变本项目锁步推进。

2026-09-27 15:44 实施更新：原生A及Harness状态已本地实现，并通过服务器228项工程回归后部署。首轮CLEARSCOPE_E3/seed12真实准备已后台启动；未完成全量冷时限/效果验收，未批准任何候选或冻结Registry。
