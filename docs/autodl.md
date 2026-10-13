# AutoDL 部署与实验边界

本地开发、服务器实验。开始实验前完成代码验收，并确认 SSH、实际数据盘挂载点、磁盘容量与 GPU 驱动。路径中的 `CONFIRMED_DATA_DISK` 需替换为预检取得的真实挂载，不凭名称认定磁盘。

系统盘只放小体积源码。数据盘保存 PostgreSQL、原始数据、私有标签、ATT&CK 源 JSON、环境与下载缓存、特征、模型、索引、checkpoint、轨迹、日志和结果。官方 ATT&CK 源文件在本地仓库分发，但服务器通过独立资产同步放数据盘，不混入源码 release。

`ops/autodl/` 提供布局、预检、环境、源码同步、资产同步计划、冻结与角色启动工具。具体参数见 [运维入口](../ops/autodl/README.md)。配置只引用凭据的环境变量或受控文件，不把密码写进 YAML/JSON、trace 或 Git。

## 进程和权限

生产使用五个不同、非 root UID：agent、teacher、tool、trainer、evaluator。root coordinator 启动前验证受控路径和配置；各角色仅有必要的只读资源。GT、完整攻击描述/时间窗、私有评价清单只授予 evaluator。trainer 只通过独立 reward 服务接收完成轨迹的 scalar/potential，不能直接读 GT。

ToolWorker 和 evaluator RPC 双向验证 Linux `SO_PEERCRED`。服务固定 task 白名单与 run 路径，拒绝未知 UID、测试流训练请求、未完成或被修改的轨迹。socket 目录权限必须防止非服务 UID 替换 socket；已完成轨迹在可信交接后只读发布，不能用内容 hash 代替权限。

`launch.py` 要求 Linux root coordinator、isolated Python、管理员拥有且不可组/全局写的真实路径；依次执行 no-new-privileges、groups/GID/UID 降权、capability 检查、关闭继承 FD、清空环境、检查隐藏根不可读，再无 shell 地 `execve`。本地 mock 只检查控制流，真实 UID/ACL/FD/数据库权限须服务器否定测试。

Agent-Test 的完整 Stage-J inventory 仅由 coordinator 校验；运行账户读取其签发的 UID 绑定公开 receipt，不读取含隐藏资源的完整 inventory。trainer 普通 subprocess 不会提升成 evaluator；teacher API 密钥需单独授予 teacher，不能继承 coordinator 环境。

## 准备和执行顺序

| 阶段 | 必须完成的内容 |
|---|---|
| A–C | 固定官方数据/图划分/UUID、adapter/FeatureView/seed、Train-only qualification、detector registry 与完整离线缓存 |
| D | ATT&CK normalize/index/verify；knowledge manifest；真实数据库、GT UUID 覆盖、无 LLM preflight 与 oracle/empty/random evaluator |
| E–G | Train-only pilot-500；冻结工具/决策/记忆/知识/质量/配额规则；重验并扩展完整语料 |
| H–I | 固定两轮 SFT 和 DEC-GRPO，使用各自最后 checkpoint |
| J | 冻结 policy、prompt、所有 schema/registry/config、knowledge、数据快照、evaluator 与阶段 hash 链 |
| K | 密封准备 Agent-Test partition-local detector 与 scores；不回传中间排名/样例/指标 |
| L | 四个测试 partition × 预注册 seeds，从空 memory 运行并统一评分 |

主流程不设 Agent validation，不调测试集参数，不选 best seed。正式入口见 [experiments](../experiments/README.md)。计划、配置冻结与实际执行分开；不得根据后续结果倒改冻结内容。

完整应用门控由 `apt_agent.experiment.StageLedger` 与 `require_test_frozen` 实现。`ops/autodl/verify_freeze.py` 只是文件完整性辅助检查，不能替代科学阶段合同。模型冻结登记真实 checkpoint 目录，不能登记可变 `final` 符号链接。

## 数据与依赖

必要 PIDSMaker 源码已经内置。evaluator 的私有官方 config/GT 使用 `python -m apt_agent.datasets.prepare_source_metadata --output-private-root <全新私有数据盘目录>` 下载并校验；config 仅以 AST 读取字面量，不执行外部模块。官方 PostgreSQL dump 是权威数据，不另写日志解析器。

core 的 PyTorch/PyG/torch-scatter/gensim、NLTK tokenizer、候选模型各自的环境必须按服务器实测锁定。知识索引使用固定 encoder/reranker revision，具体入口与缓存位置见 [knowledge.md](knowledge.md)。本地数学/合成检查不证明 CUDA ABI、真实大图吞吐或模型效果。

所有 run 和 training outputs 按 manifest 与 READY 原子发布，内容与依赖 hash 校验通过才能恢复。更改 policy 后不得把旧 rollout 当作新的 on-policy 数据。最终按 partition 和 seed 保存原始混淆计数、攻击/告警/TTD/成本与资源记录。
