# 冻结 ATT&CK 知识

原始来源为 [MITRE ATT&CK STIX Data](https://github.com/mitre-attack/attack-stix-data/tree/6cda5ad8462c79e14fbb872f4e09059b18e0cfc4)，固定 v19.2、commit `6cda5ad8462c79e14fbb872f4e09059b18e0cfc4`。Enterprise 与 Mobile 两份 STIX 2.1 原文位于 `resources/attack/v19.2/`，许可证和 SHA-256 清单一并保存；官方 [版本说明](https://attack.mitre.org/resources/versions/) 用于核对发布版本。

`configs/knowledge/attack.yaml` 声明源文件与哈希、observable mapping、索引目录、embedding/reranker 精确模型 revision 和检索限额。服务器将原始 JSON、模型缓存和索引放数据盘；源码同步与资产同步分开。知识源不属于 wheel 内容，源码仓库保留它们，部署路径由配置指定。

处理链：校验原始 hash/collection/STIX identity → 去除 revoked/deprecated → allow-list 对象及六种关系 → 验证 observable mapping → BM25/embedding 索引 → 原子发布 COMPLETE manifest/READY。任何源文件、映射、检索配置或知识实现变化都会生成新 identity。在线服务检查实际文件、索引结构和 manifest hash。

允许 tactic、technique、sub-technique、platform、data source/component、detection strategy、mitigation。v19.2 的 DataSource 已弃用，因此当前有效对象集合中没有 DataSource；不重新启用旧对象伪造覆盖。Analytic 只作为 strategy→data-component 的结构连接读取，不暴露其对象或正文；Group/Campaign/Software/uses procedure 关系不进入索引。描述中指向这些 CTI 对象的段落也排除，原始文件保持原样。

`provenance_observable_map.yaml` 是项目编写的检索规则，映射至上游真实 relation vocabulary。使用时再按当前 partition 支持的 relation 校验。它不是 MITRE 官方事实、攻击标签或 detector。FreeBSD 无原生 ATT&CK platform，查询不会隐式替换为 Linux；可使用无平台过滤的通用知识，并保留该适用性限制。

```sh
python -m apt_agent.commands.build_knowledge normalize --config configs/knowledge/attack.yaml
python -m apt_agent.commands.build_knowledge index --config SERVER_ATTACK_CONFIG --output-root /CONFIRMED_DATA_DISK/knowledge --model-cache /CONFIRMED_DATA_DISK/model-cache --download-models
python -m apt_agent.commands.build_knowledge verify --config SERVER_ATTACK_CONFIG --output-root /CONFIRMED_DATA_DISK/knowledge
```

`normalize` 不下载模型，也不将状态标记 COMPLETE。`index` 才执行固定 encoder 的真实向量化并保存固定 reranker。省略 `--download-models` 时只允许已有本地模型缓存；运行时不联网、不训练、不降级成伪 embedding。模型索引必须在正式 preflight 前完成。

在线搜索先按平台、对象类型、observable/data-component 与 tactic 过滤，再执行 ID/BM25、过滤集内 embedding、候选融合与 rerank，最后提供有界一跳关系。`get_attack_object` 与 `expand_attack_relations` 只接受允许的冻结 ID；所有结果有 KnowledgeCard 身份、版本、source object、query hash 和最初 producer call。重复展示不会改变最初产出归属。

搜索必须关联已观察 EvidenceCard 或显式 knowledge gap。KnowledgeCard 只能解释通用知识、提示下一项取证；不得创建原始 edge、支持事实 claim、推进 ready_to_alert 或单独告警。主动知识调用计 ToolCall/analytical/knowledge 成本；自动 context 组装仅记基础设施开销。
