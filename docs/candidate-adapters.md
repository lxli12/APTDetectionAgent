# 候选检测器适配与资格测试

代码入口已实现；真实 PostgreSQL 特征导出、OCRGCN/PyG 与 NODLINK/CUDA 拟合尚未在服务器运行。候选没有资格报告之前不会加入公开工具注册表。

## 来源及适配边界

- OCR-APT 固定 commit `d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3`：[官方源码](https://github.com/CoDS-GCS/OCR-APT/tree/d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3)。直接复用 `encode_to_PyG.feature_engineering`、`database_config.order_x_features`、OCRGCN 的 RGCN 和 hypersphere loss。保留每节点 incoming/outgoing relation degree 与原 L2 归一化；不启用时间特征的全图 MinMax 拟合。列按既定 source relation vocabulary 固定，避免各窗口删除全零列造成维度变化。
- OCR-APT 原 `fit` 包装器使用带标签 validation F1/AUC 调整 contamination、提前停止并重训。这与 v3 的隔离规则冲突，因此适配只保留原 NeighborLoader、forward/loss、Adam，运行预注册固定 epoch，取最后模型；阈值另用官方 benign-validation 分数按显式 calibration 配置标定；没有该配置时才采用原生 contamination 分位数。没有调用攻击故事、LLM、标签验证或路径重建。
- NODLINK 固定 commit `434dbe2d0be88bd034c4af0c819aed641d2b3758`：[官方源码](https://github.com/httpsperanza/NODLINK/tree/434dbe2d0be88bd034c4af0c819aed641d2b3758)。直接复用原 `sanitize_string`、`extract_process_feature`、`extract_process_vec` 和 256→128→64→32 VAE。原源码在构造器建立 CUDA distribution，因此无 CUDA 时明确失败。仅保留 anomaly-only，不引入 Steiner tree 或原始日志解析器。
- NODLINK 每个原始 process UUID 对应 command/path 加邻接非 process 实体文本，保留两个方向邻接及 source edge IDs。FastText、语义 IDF（cosine > .9）、DBSCAN stability 仅由 normal train 拟合；保留原 256 维、min_count=2、alpha=.01、window=3、negative=3。训练轮数、worker 数与 seed 由配置声明。原语义 IDF 的两两 cosine 改成分块计算，相同数学规则，减少临时内存。VAE 使用原 MSE+KL/Adam。上游原生阈值为 80th percentile；本项目统一入口若显式提供 calibration，则按该配置在 benign validation 上标定并覆盖原生阈值。当前公开 YAML 的共享示例是 max_val_loss，不能把实际配置结果描述成原生 80th percentile，也不会把 mixed test 用作标定。具体配置随 Stage A 冻结。

FeatureView 是原 PostgreSQL 图的派生文件，保留原 UUID、方向、关系和纳秒时间。采用预注册日历窗口；各候选只能在该窗口所有输入边已释放后公开分数。这是明确版本化的领域适配，需要通过资格测试，不能把它称为原论文端到端结果复现。

## 可执行流程

所有命令在服务器数据盘上的独立依赖环境执行。代码放系统盘；`output`、模型、文本、特征、缓存都指向已确认的数据盘。候选依赖使用各固定源码对应的 torch/PyG/gensim/sklearn/nostril 环境；不能混装到 PIDSMaker 的旧 torch 环境后假定兼容。

统一入口为 `python -m apt_agent.commands.detectorctl prepare --config configs/detectors/registry.yaml --split agent_train`。在 typed config 中启用候选、固定 adapter commit/profile/seed 与 partition parameters；dispatcher 加载 CandidateAdapter 执行特征→训练→标定→评分 DAG。公开源 manifest 不含 campaign 或攻击时间。准入由 evaluator UID 使用同一 CLI 的 `qualify` 子命令运行，输出私有报告和公开 registry；Stage B 冻结后正式 prepare 使用获准配置。以下字段说明对应插件内部配置，不再保留旧的独立脚本入口。

候选的 `DetectorSpec.parameters` 声明 `upstream_root` 与可选 `embedding_epochs` / `embedding_workers`，`fit` 保存原模型参数。每个 partition 在 `partition_parameters` 中选择一种输入：

```yaml
partition_parameters:
  CADETS_E3:
    source_export:
      public_source_manifest: /CONFIRMED_DATA_DISK/public/source.json
      public_source_manifest_hash: sha256:REPLACE_WITH_PUBLIC_MANIFEST_HASH
      database:
        dsn_env: APT_PREPARATION_DSN
        relations: [REPLACE_WITH_PINNED_SOURCE_RELATIONS]
      window_ns: 300000000000
```

也可使用 `source_index: /绝对路径/feature_views.json` 和必填 `source_index_hash: sha256:...` 复用既有不可变输入，不能与 `source_export` 同时提供。`snapshot_id`、`dump_hash`、`source_config_hash` 来自统一配置的 `partitions`；不在导出参数中重复声明。

`CandidateAdapter` 在统一 prepare 内先运行 `candidate_source.prepare_source`：验证公开 manifest，按原 train/validation/test 日期导出真实 PostgreSQL 窗口，记录空窗，校验原 UUID、关系、边和输入时间，保存相对路径索引并原子发布。各 seed 复用同一源节点；输入文件或实际源码变化生成新内容身份，旧 READY 不能跳过重建。复用索引也会逐个核对 FeatureView 哈希。Agent-Test 导出与后续准备都必须先通过完整 Stage-J freeze。

接下来执行正常文本参考→各 split 特征→最后轮权重→benign 标定→混合流分数→cards-index。每层经 checksum、READY 和依赖校验；中断可重试，未变化的节点可复用。最终由 detectorctl 返回 deployment manifest 路径，工具账户只加载已验证部署。原始输入边按窗口去重存储。

`template_id` 选择 `ocrapt_local_subgraph` 或 `nodlink_process_reconstruction`。OCR 的 `fit` 使用原 OCRGCN 参数名（`epoch`、`hid_dim`、`num_layers`、`batch_size`、`num_neigh`、`contamination`、`lr`、`gpu` 等）；NODLINK 使用 `epochs`。参数与 seed 先在 Stage A 预注册，不能根据资格/测试结果挑选最优 seed。模板中的 supported_partitions 只声明待验证的兼容目标，不代表已经通过真实全平台资格测试。

统一配置的 `qualification` 字典包含：

- `upstream`、`expected_manifest`：evaluator 私有固定 PIDSMaker 元数据路径和有效 GT manifest。
- `protocol`：仅 `seeds: [12, 42, 3407, 2026, 2027]`，不接受额外准入阈值。
- `partitions`：恰好八个 Agent-Train partition；每项保存固定全集 `universe: {path, hash}` 与按 seed、template 索引的实际分数资源 `{path, hash}`。

`qualify` 只写 evaluator 私有报告，不发布 Registry。报告保留所有超过各自 benign-calibrated 阈值的候选，按时间窗口、窗口内 percentile 和固定内容排序，输出每个整卡前缀的攻击覆盖、去重 UUID、证据边与误报数。没有额外 top-K/累计卡片预算；卡内节点不按标签排序，重复节点只计一次。未命中位置为 null，不引入预算+1惩罚。原始GT与图外GT单列，节点指标固定使用共同全集。真实冷执行耗时由 measure 入口报告，不能用读取缓存或排序耗时代替推断耗时。

候选真实分数缺失标为 incomplete，不能用统计模块分数替代。最终候选准入及公开能力清单冻结由完整证据和确认的研究判定完成，曲线代码没有自动阈值。资格报告、GT、假阳性UUID均只在私有目录中。

本地回归验证完整候选保留、整卡/去重节点负担、窗口先后、未命中与图外GT，以及旧预算拒绝。真实多seed与冷执行效果仍须服务器验证；工程测试不代表模型准入。

## 新版 Phase 1 修正（2026-09-23）

OCR 默认 contamination 读取实际 OCRGCN 对象，避免 fit 未重复声明上游默认值时发生 KeyError。NODLINK 示例显式声明 epochs=50，来源为固定提交 src/Sysdig/train.py 的 --epoch 默认值；不将它描述为已调优结果。配置覆盖阈值时，产物同时记录 calibration_config 和 nearest_rank 分位数约定。候选异常视角使用 §7.2 枚举 topology/reconstruction；NODLINK 的 process 表示节点类型，粒度为 node。

本轮仍未完成四类 detector 的真实多 seed 资格实验或冷时限验收，未冻结正式 admitted registry。不能用 CPU 小图测试替代真实多seed和冷执行实验。
