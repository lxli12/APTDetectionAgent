# 辅助统计与正常参考分布

> 状态：当前统计评分公式、窗口与合成方法尚未获确认，公开Registry保持禁用。本页描述现有待审实现，不代表已满足最新版设计或可用于正式实验。

**状态：设计符合性审查未通过，暂停实验与正式使用。** v3 明确要求辅助统计视角及 entity-window 粒度，但未规定现有合成公式或 300 秒窗口。以下内容描述历史实现，不能作为其设计依据或已批准协议。

```sh
python -m apt_agent.commands.detectorctl prepare --config configs/detectors/registry.yaml --split agent_train
```

统一配置中的 statistical_profile 使用 StatisticalAdapter；配置中的 snapshot、dump hash 和数据盘路径必须替换为真实冻结资源。数据库连接从 `dsn_env` 指定的环境变量读取，不写入产物。管线使用本项目只读 PostgreSQL adapter、官方公开日期和关系白名单；Agent-Test partition 在读数据库前检查完整 Stage-J 冻结。

管线的四个内容寻址阶段为 source → normal profile → benign calibration → mixed score stream。正常训练日期用于统计拟合，正常验证日期用于经验校准，混合日期只用于评分。缓存身份包括源快照、dump、公开元数据、源码、固定窗口、seed 和上游阶段哈希。所有评分只在完整输入窗口可见时释放，窗口依赖边使用共享文件存储；跨窗口和跨日期维护 first-seen 状态。

输出目录包含：

- `normal_profiles.json`：版本、partition、train/validation 用途、窗口、seed、source、正常计数、逐特征分布及 sample_size、profile_hash。
- `calibration.json`：正常验证分数、样本数、阈值和引用的 profile_hash。
- `statistical_score_stream.json`：指向不可变分片和上游依赖的公开评分索引，可供 `scan_statistical_anomalies(profile_id="statistical_profile", ...)` 查询。

在环境配置中添加：

```yaml
normal_profiles: /CONFIRMED_DATA_DISK/apt/outputs/statistics/cadets_e3/normal_profiles.json
detector_artifacts:
  statistical_profile: /CONFIRMED_DATA_DISK/apt/outputs/statistics/cadets_e3/statistical_score_stream.json
```

保留原配置中的核心检测器。公开 detector registry 需要包括已冻结的 `statistical_profile` 元数据。任务 `resource_hashes.normal_profiles` 固定 `normal_profiles.json` 内的 `profile_hash`。生产环境拒绝未版本化、被改动、不同 partition、fixture 来源、不同快照或与评分器不一致的参考产物。

`compare_baseline` 保持原参数接口：`node_uuid`、`feature_set`、`reference_scope`。它查询目标实体最近一个 profile interval 内**已释放的 outgoing 原始事件**，使用完整窗口的严格 exclusive 时间边界，最多返回 task.tool_limits.compare_baseline.limit 条。当前指标包括 `event_count`（兼容别名 `burst`）、不同目的节点数 `fanout`、正常关系频率下的平均 `rarity`、目的节点不在正常训练集中的比例 `destination_novelty`。这些是行为描述，不能单独支持恶意判定。

正常参考按同一宽度的固定窗口采样 active source entities；当前观测是 trailing interval 的可见部分。结果明确列出两种窗口抽样方式、时间范围、方向、覆盖和真实原始边引用，参考返回样本数、P50/P90/P99 和经验分位。未出现 outgoing 事件的 source/window 不在正常样本中。查询跨度不足参考宽度或结果超过该冻结 limit 时，不给出完整比较的经验分位；缺参考或不支持的特征标记 `insufficient_reference`。所有返回原始边、节点和字节照常计入检索预算，超额结果不会暴露。

当前未经设计确认的历史评分规则为：关系稀有程度、事件量经验分位、fanout 经验分位、目的节点新颖度取最大值；first-seen 作为描述保留。正常验证最大值可以等于 1，工具按排名展示并同时返回阈值，不为了产生告警而改阈值。

完整正常拟合按原生窗口聚合，窗口内实体集合及时释放，中间计数写入数据盘临时文件；全训练集关系频率确定后再计算稀有度，不使用近似抽样，也不利用验证/混合数据拟合。`progress.json` 报告拟合窗口/边数、校准与评分阶段。分片写入只保留当前依赖边列表，避免长流累积全部历史输入占满内存。

## 冷执行计时与一致性

`python -m apt_agent.detectors.measure --hardware` 输出可冻结的硬件与运行库配置；`--config <计时配置.yaml>` 在全量官方 mixed 日期上测量全部已准入检测器，不接受人为缩短的窗口清单。配置包含 `partition`、`data_root`、`output`、`detector_registry`、`detector_registry_hash`、`deployments`（detector ID → READY manifest 路径）、`database`、`hardware_profile`、`concurrency_profile`，可选 `measurement: {atol, rtol, page_size}`。数据库字段为 `dsn_env`、`relations`、`snapshot_id`、`dump_hash`，连接仍通过受保护环境提供。Agent-Test 另须冻结收据。

报告覆盖空窗口、共享源读取、特征/推理/状态更新/物化、峰值内存与整组总耗时；逐窗口对照缓存分数，score/percentile 使用冻结数值容差，其余 lineage 和时间字段严格一致。只有真实数据、完整覆盖、冷暖一致、单模型及整组 P90 < 900 秒且 RTF < 1 才准入。`timing-evidence.json` 保存实际测量，`result.json` 明确是否通过；失败不得绕过生产 factory。重新测量使用新输出目录，不覆盖历史失败证据。
