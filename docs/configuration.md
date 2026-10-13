# 实验配置接口

策略/训练示例位于 `configs/examples/`，detector 批处理位于 `configs/detectors/registry.yaml`，只说明字段，不是已经具备数据/权限的正式配置。所有 `CONFIRMED_DATA_DISK`、snapshot、dump hash、UID 和模型/API snapshot 必须从实际准备/预检取得。固定公式、划分、轮数等 v3 协议变更需要独立实验版本，不能在同一冻结清单里偷偷改变。

配置统一放在根 `configs/`：`training/frozen_experiment_config.yaml` 保存固定训练协议，`experiments/formal.yaml` 与 `experiments/pipeline.yaml` 保存实验计划。Python 包内只保留算法自带的上游 profile 和必要资源。

## 核心检测器

`configs/detectors/registry.yaml` 是研究者使用的离线准备配置，包含 detector 方法、正常数据拟合/标定、分区连接与快照、缓存和输出位置；它不是 Agent 看到的公开能力 registry。候选默认禁用，真实 snapshot/hash 等仍需准备后填写。

文件使用 YAML 原生复用：`&name` 定义共享值，`*name` 引用，`<<: *name` 合并当前映射；同级显式字段覆盖共享字段。通用 detector 参数、核心数据库连接、候选源视图、DARPA/OpTC 关系表和官方 source config hash 只声明一次。每个分区的实际 DSN、snapshot_id 和 dump_hash 保留独立。需要单独修改某候选时，在该候选处用合并加显式覆盖；YAML 合并只处理当前层级，嵌套映射也要在对应层写 `<<`。现有加载器即可读取，无额外模板引擎。

```sh
python -m apt_agent.commands.detectorctl prepare --config configs/detectors/registry.yaml --split agent_train
```

统一批处理入口使用 `configs/detectors/registry.yaml` 的 typed spec，显式声明 adapter、template、FeatureView、seed、fit/calibration/scoring 和 per-partition parameters。插件内部 `adapter` 接受 `template_id`、`partition`、`work_root`、`db`，以及显式 `seed`、`use_cpu`；核心 ID 为 `velox_edge_semantic` / `orthrus_ano_temporal_node`。`db` 只声明 host/port/user 等非秘密字段；密码通过受保护的 libpq 配置或 `PGPASSWORD` 提供。typed 配置会拒绝 password/token 等秘密字段。数据库名称从已固定公开 dataset 声明取值。没有外部 `upstream_root`。

`source_manifest` 必须绑定 partition、官方 commit/config hash、不可变 snapshot 和 dump hash；`artifact_store` 放数据盘。模型结构与原论文超参数在打包的 `components/profiles/*.yml` 中明确保存，源文件及 profile hash 都纳入 DAG。输出 `work_root/deployed_score_stream.json` 供工具账户加载。Agent-Test 额外提供 `frozen_inventory_path` 与 `frozen_config_hash`，先通过 Stage J。

候选特征、profile 参数、资格协议另见 [candidate-adapters.md](candidate-adapters.md)，不能使用候选报告挑测试 seed。辅助统计和 normal_profiles 的完整准备/查询流程见 [statistical-profiles.md](statistical-profiles.md)。

## 工具与策略环境

工具账户配置包含完整 `task`、`database`、`detector_artifacts`，可选 `normal_profiles`，必需冻结 `detector_registry` 与 `execution`。`database` 使用 `dsn_env`、`date_intervals_ns`、`relations`、`snapshot_id`、`dump_hash`；`detector_artifacts` 是 template ID → 已准备 score manifest 路径。公开 registry 与工具 registry 的实际 hash 必须写入 task，不能随意填字符串。

Agent/teacher/trainer 的 `environment` 只需 `worker_socket` 与真实 `worker_uid`，不含 DSN 或完整 score cache。正式任务须经 coordinator 预登记，环境版本为 `apt-stream-env-v1`，start/end 必须 UTC 对齐 900 秒；interval_ns 固定为 900e9，所有查询为半开范围，`visible_until_exclusive` 是严格上界。完整字段以 `EpisodeTask.model_json_schema()` 为准；schema 中有 run/partition/split、日历边界、seed、预算、资源 hash，以及续接状态/冻结字段。预算默认来自 v3，可在独立预注册实验中声明。

`apt-agent` 顶层为 `task`、`environment`、`policy`、可选 `context_budget` / `source_checkpoint`；policy 的 API/local 配置见根 README。`--resume` 恢复同一 run，不等于新 task 的 checkpoint continuation。

## 双教师

`apt-trajectories generate` 配置为 `task`、`task_family_id`、`environment`、`teacher`、`provider`、可选 `context_budget`、`source_checkpoint`、`evaluator_socket`、`evaluator_uid`。`teacher` 只能为 `qwen35` 或 `deepseek4pro`，provider.model 分别必须为 `Qwen3.5-397B-A17B` / `DeepSeek-V4-Pro`。实际请求/返回标识通过 `wire_model` / `reported_model` 明确声明。`version_kind=provider_snapshot` 需真实固定 snapshot；用户已同意本轮 `version_kind=rolling_api`、`snapshot=null`，记录日期/响应身份和复现限制。`request_timeout_seconds` 可配置（默认 180 秒）；非 stop 结束的响应不能作为完整决策。

筛选始终连接独立 evaluator 重新验证完成的真实 run，不接受教师自报 reward 或单纯伪造的 receipt。`select --stage` 的三种值为 pilot-500、scale-1000、full-1500；发布输出路径和文件名以命令产物为准。

## SFT 与 DEC-GRPO

```sh
python -m training.sft.train --config configs/examples/sft.yaml
python -m training.dec_grpo.train --config configs/examples/rl.yaml
```

两份示例列出入口实际读取的字段；`knowledge_manifest_hash` 必须与语料、episode 和 SFT checkpoint 的冻结知识版本一致。SFT 的 dataset 和 corpus_manifest 内容哈希必须匹配；`lora_rank`、`lora_alpha`、`target_modules`、warmup 和 checkpoint 间隔为显式配置。学习率固定 5e-6；bf16、完整 prefix、不 packing、两轮、global batch 16 和最后 checkpoint 由协议实现约束。最大长度来自实际 tokenizer p99 并 cap 32768，超长样本明确排除和计数。

RL episode manifest 是数组：每项包含 `task`、`environment`，续接项另含 `source_checkpoint`。`planned_worker_tasks(config, episodes)` 给 coordinator 生成两轮 × 四组的完整 task 白名单；组内 environment seed/资源/预算相同，policy sampling seed 不同。trainer 的 evaluator_command 只能调用验证 UID 的 RPC client，不能用 sudo 或在 trainer 进程读 GT。

`resume_from` 指向 `recovery.json` 或最新完整代；改变数据、模型、episode/source checkpoint 或固定配置都会拒绝恢复。输出的 training_manifest/report、policy_versions、reward-credit、checkpoint hash 是验收证据，示例本身不是证据。

Stage H/I/J 登记训练权重时，使用 `training_report.json` 的 `checkpoint_path`（最后完整代的真实目录），不登记可变的 `final` 符号链接；冻结器会拒绝 symlink。HF 权重也必须是受控目录内实际文件。`final` 仍可用于推理或 RL 配置，加载时会解析并校验实际内容。

## 冻结知识、动作与正式实验

工具进程配置必须包含 `knowledge_artifact_dir`，task.resource_hashes 的 `knowledge_manifest_hash` 绑定 COMPLETE 知识清单。具体准备见 [knowledge.md](knowledge.md)。`tool_limits` 是完整序列化的各工具上限，schema 和运行时共同校验；知识服务额外受知识manifest限额限制。

每个 next_action 明确声明 workflow_phase、target_level、temporal_scope、knowledge_level；basis_refs 指向当前 context。用户态可选知识检索不会自动写入事实支持关系。统一使用 query_detector(detector_id, ...)；catalog 自动注入，describe_detector 可选。`short_horizon_ns` 由任务冻结（默认一小时）；current_window、short_horizon、case_lifetime 分别校验窗口起点、最大回溯跨度、案件最早关联证据时间。

正式实验集中在 `experiments/`，通过统一命令的预注册 ablation 选择完整模型或禁用knowledge/memory/detector的独立配置；冻结后不得临时增加变体。实际路径、UID、split、模型哈希与source/knowledge/tool/detector资源必须填入真实值，模板不是可立即运行的实验。

`EpisodeTask.platform` 必须等于固定官方数据集 OS（CADETS FreeBSD；THEIA/TRACE Linux；CLEARSCOPE Android；FiveDirections/OpTC Windows），生产 reset 会校验，而非由主机名推断。
