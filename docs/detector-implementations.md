# 基础检测器实现来源

四种模型位于 `src/detectors/models.py`；公开数据处理位于 `src/preprocessing/`。不直接导入作者或 PIDSMaker checkout。

| 方法 | 固定参考 | 当前模型与特征 |
| --- | --- | --- |
| Velox | PIDSMaker `32602734bc9f896be5fc0f03f0a185c967cd6624` | 线性事件编码、边类型预测 |
| ORTHRUS-ano | 同一 PIDSMaker 提交 | 时间邻居采样（use_memory=false）、图注意力、边类型预测及节点聚合 |
| OCR-APT | CoDS-GCS/OCR-APT `d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3` | 关系入/出度特征、OCRGCN、冻结中心与半径 |
| NODLINK | 同一 PIDSMaker 提交 | 单 FastText、无向邻居求和编码、VAE 节点特征重构 |

## NODLINK 对齐

参考 `config/nodlink.yml`、`featurization_fasttext.py`、`feat_inference_fasttext.py`、`sum_aggregation.py`、`nodlink_decoder.py`、`reconstruct_node_feat.py`。

- subject 使用 cmd_line（数据库对应 cmd），file 使用 path，netflow 使用 remote_ip/remote_port（数据库对应 dst_addr/dst_port）。采用参考代码的 NLTK 路径/网络分词，冒号和点加空格；不解析或补写 IPv6，不调用 Sysdig sanitize_string。
- 仅正常训练节点的去重标签训练单个 256维 FastText；节点向量取 token 均值并 L2 归一化。保存 `model/text/fasttext.pkl` 及训练来源说明，推理不拟合词表。
- 原生1024行闭图、15分钟跨度、相邻同类边融合和补反向边规则与参考一致。图在 Agent 已读窗口内闭合才发布，日末尾图在日界释放；离线准备与在线后端共用这一构图器。
- SumAggregation 的两层线性/tanh 加 VAE，训练用均值 MSE，推理用逐节点误差和。这是 PIDSMaker 实现，**不再混入原 Sysdig 的双文本模型、语义IDF、稳定性折扣或 KL 训练项**。
- 按用户决定，阈值仍采用原方法的正常验证分数80%分位；不采用 PIDSMaker 的测试集选模。统一正常验证早停 patience=5，恢复最佳权重；NODLINK 使用所选 PIDSMaker 配置的12轮上限。此协议差异在对比论文指标时必须披露。

原 Sysdig 特征和权重不兼容，不能更改历史记录后冒充新产物。新源码/特征身份使旧缓存不可误复用，正式训练须生成新的实验目录。

## 实时执行

`detectors.service.load_backends` 加载 `reconstruction` 描述：校验权重、正常验证标定和文本资源；从公开可见事件生成特征，再执行模型前向。不会访问缓存评分，也不会更新模型、OCR中心/半径或词向量。窗口位置、NODLINK未闭合图及随机流进入快照，支持环境回滚。离线与在线共用特征、前向与评分行格式。

OCR仍使用配置的固定特征窗口、冻结关系列；它是检测模型接入，不是作者完整调查系统。公开UUID和项目时间可见性属于接入层。真实数据效果、GPU峰值和实时性必须由服务器实验报告，不由本地单元测试推断。

## CADETS seed2026 参数核对（2026-10-15）

OCR 的 `fit` 显式采用固定作者提交的 `src/train_gnn_models.py` 入口参数：
3层、32维、lr=0.005、100轮上限、dropout=0、beta=0.5、warmup=2、
全邻居/全图批次。正常验证集不使用攻击标签，contamination=0.001，
对应论文无标签时的最小值。gpu=0 是执行设备设置，不改变模型目标。
旧结果误用了模型类默认值（2层/64维/0.004/0.1/CPU），不能作为对齐结果。

本次采用作者代码支持的单模型、关系度数特征模式；不是论文完整的按节点类型多模型、
时间特征、子图筛选与LLM调查流程。后者尚未完成，不能将基础检测结果标成完整论文复现。
Velox/ORTHRUS 的选定 PIDSMaker profile 及 NODLINK 图级模型保持不变。
四者统一正常验证 loss、patience=5、恢复最佳权重是用户批准的协议差异；
NODLINK正常验证80%分位仍遵循已批准的原方法阈值，不借测试标签选择参数。
