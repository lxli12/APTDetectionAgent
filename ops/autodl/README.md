# AutoDL 运维接口

安装项目名为 `apt-detection-agent`，Python 命名空间为 `apt_agent`，命令入口为 `apt-agent`。

## 安装与源码边界

数据盘环境中仅从仓库根安装一个项目：`pip install -e .`，按需选择 extra。正式环境先安装审阅过的 hash lock，再用 `--no-deps --no-build-isolation` 安装本地包。部署使用管理员控制的已安装包，launcher 的 Python `-I -m ...` 从各角色工作目录启动，不依赖项目根 cwd 或 PYTHONPATH。

detector 使用项目内置的官方必要 core 源码，不应安装或 import 外部 PIDSMaker 包，也不应为了 import 而 `chdir` 到上游 checkout。源码同步清单覆盖整个 `src/apt_agent` 子树，以及公开 configs/manifests/scripts 和根 pyproject。实际 scorer 的 PostgreSQL/GPU 验证仍须执行，不能将同步测试当成其功能证据。LICENSE/NOTICE/THIRD_PARTY 与 README 来源文件也随源码同步。

Agent 与 detector 依赖仍通过 pip/conda 安装并记录实际 installation manifest。detector 独立环境须 Python >=3.10；torch/PyG/CUDA wheel/驱动组合必须实测固定，官方旧 Python3.9 环境仅供参考。`common.py` 的 `upstream_env` 保留为兼容配置键，默认路径改为数据盘 `envs/detectors`，它不表示安装外部 PIDSMaker 包。

系统盘只放小型代码；venv/conda、torch/PyG 大依赖、数据、数据库/WAL、模型、缓存、轨迹、checkpoint、日志结果全部放确认的数据盘。使用 `layout.py`、`environment.py` 和 hash lock，防止默认缓存写回系统盘。

## 官方数据与隐藏资源

官方固定版本 PostgreSQL dump/schema、UUID、split 与 GT 仍是数据权威。在已确认的服务器上，以 evaluator/准备身份执行 `python -I -m apt_agent.datasets.prepare_source_metadata --output-private-root <新建的evaluator-only数据目录>`，下载并校验官方固定 config 的 inert 文本和恰好有效的 GT 文件。无需完整 PIDSMaker checkout、git repository 或安装外部包；配置文本不作为 Python 代码执行。私有 root 是 evaluator 的数据来源，不是 runtime 的 Python 源码依赖。`reward-service.example.json` 的 `upstream` 字段目前沿用 evaluator API，指向该私有资源 root；不要把它加到 PYTHONPATH 或作为模型/工具的 cwd。

`private_roots.upstream` 同样保留为权限检查键，代表官方数据/标签来源私有目录。Agent/tool/teacher/trainer 不得读取 GT、完整上游 checkout/历史或 evaluator 私有资源；evaluator 独立 UID 可读。下载不在本地 Mac 进行，不因源码内置而把 GT 一并同步给公开 runtime。

## 入口和权限

- 工具：`python -I -m env.tool_server`。
- Agent：`python -I -m main agent`。
- reward 服务/客户端：`python -I -m evaluation.system_metrics serve|client`；client 必填 `--evaluator-uid`，双向 SO_PEERCRED。
- SFT/RL：`python -I -m learning.sft` / `learning.rl`。

Agent/teacher 的公开配置必须同时包含 `environment.worker_socket` 和真实的数字 `environment.worker_uid`（工具进程 UID）。生产 RemoteEnvironment 通过 Linux SO_PEERCRED 校验服务端，拒绝 UID 不匹配、root 或与客户端相同的 UID；生产 ToolWorker 同样要求 Linux，并校验不同的非 root allowed_uid。不要把本地 fixture 允许同 UID 的测试模式用于生产。launcher 的 `--allowed-uid` 只配置服务端对客户端的授权，不能替代客户端配置 `worker_uid`；公开配置中不放 DSN、GT 或完整 score cache 路径。

具体 argv 在 `launch.example.json` / `launch.train.example.json`，占位项必须换成真实参数。launcher Test 模式调用 `apt_agent.experiment.require_test_frozen`，完整 A–J 验证后发 UID 绑定 receipt；Train 模式仅权限门控，不依赖未来 J，也不替代训练阶段合同。所有 root coordinator 操作只允许在确认的 Linux 服务器执行，本地测试 mock 了身份变更。

## 本地验证与服务器待办

本地开发检查位于 Git 忽略的 `tests/ops/`；正式源码包不包含这些 fixture。`sync.py --stage-only <新临时目录>` 无网络，只暂存小型源码；SSH 模式默认 dry-run，`--apply` 才发布新 release。

当前会话已获得 AutoDL 连接及实验授权，实际进度见 docs/development-experiment-status.md。新的部署仍需明确服务器、数据盘及授权范围；凭据应保存在受限配置中，不写入源码或日志。

### 离线 detector 与知识资产

统一入口 `python -m main detector {qualify,prepare,verify,status} --config /数据盘/配置.yaml`。仅离线prepare执行feature→fit→calibrate→score→cards-index；在线只加载COMPLETE部署，不能拟合或物化。Agent-Test 准备读取输入清单并校验资源内容；检测器配置和知识索引必须指向真实产物。

源码sync排除development及resources/attack下大型JSON bundle；LICENSE、USAGE与SOURCE_MANIFEST仍随代码。官方源文件在本地项目/GitHub保留。`python ops/autodl/asset_plan.py --config /本地/部署配置.json`仅校验本地源哈希并输出数据盘传输命令，不连接服务器。目标为`data_root/assets/attack/v19.2`；knowledge配置sources使用输出的绝对路径。先完成服务器data_mount预检和父目录准备，验收后再执行输出命令；新版本目录拒绝覆盖，文件设为只读。嵌入模型、reranker、索引仍在data_root下另行准备，不能混入源码release。

开发测试在已授权的 AutoDL 数据盘环境执行 `python -m pytest tests/ops`，本地只维护代码。正式实验统一`python -m scripts.run_agent --config configs/agent.yaml`；默认仅计划，验收后显式执行。测试/检查不会自动SSH、下载模型或训练。

### 凭据与角色准备

`prepare_roles.py --data-root <数据盘项目目录> --code-root /root/APTDetectionAgent` 创建五个独立系统账户、私有工作目录和 evaluator-only 元数据访问。它仅准备身份，不代替 IPC/数据库/完整隔离验收。运行前必须已安装 runtime venv。

教师 role 可配置 `credentials_file`，指向 root 所有且权限 0600 的 JSON，仅允许 `DASHSCOPE_API_KEY`、`DEEPSEEK_API_KEY`。coordinator 读取后只注入教师环境，其他角色禁止使用该字段。不继承调用者的环境变量。凭据不放在公开 provider YAML 中。

`python-isolated` 是 runtime venv 内的真实解释器文件，配合 `-I` 使用。不要将 venv Python 的 symlink 解析到旧 conda 前缀作为 argv，否则会绕过新 venv 依赖。同步代码使用现有 sync.py 的 `rsync -rlt`；直接 `rsync -a` 从 Mac 以 root 接收会保留本地 UID，导致 trusted_path 拒绝运行。服务器源码必须由 root 所有，且 group/other 不可写。

### 专用源快照

统一使用 `python ops/autodl/import_training_dump.py --partition <官方partition> --dump <数据盘dump> --data-root /root/autodl-tmp`。该入口校验归档身份/hash/schema，原子恢复原生表并发布只读快照；可用 `--target-database theia_e5` 指定统一库名。Agent-Test 的原生恢复须显式 `--allow-held-out-import`，不会触发模型评估。旧的重复恢复脚本已移除，已完成快照及原回执保持不变。现有数据库导出仍由 `prepare_training_databases.py` 负责；共享PostgreSQL调用在 `postgres.py`。

### 官方 dump 续传

`python ops/autodl/download_dumps.py --output /root/autodl-tmp/data/raw_datasets --token-file /root/autodl-tmp/apt/private/drive-token --datasets trace_e3 cadets_e5 fivedirections_e5`

此入口按 PIDSMaker 官方固定脚本的文件 ID 请求 Google Drive API。token 文件须为私有权限，令牌不出现在进程参数中；同一目录只允许一个下载进程。每个 32 MiB 分段确认完整后才追加并落盘，重跑从现有 `.dump.part` 长度继续；不接受忽略 Range 的响应。记录远端 ID/大小/MD5/修改时间，并在完整 MD5 校验后发布 `.dump` 与 verified 收据。下载不等于数据库恢复或实验完成。网络失败最多 12 次退避重试；401/403/404 停止并保留进度。更新 token 文件后可重跑同一命令。服务器须能够访问 Google API；不通过关闭 TLS 校验绕过连接问题。

### 已恢复训练快照的统计准备（待研究协议确认，当前禁用）

先在本地从公开 registry 生成本轮子集配置，保持官方日期/归属和参数。服务器运行 `python ops/autodl/prepare_statistics.py --config <已审阅配置.yaml> --snapshot <RESTORED_VERIFIED.json> --credentials <0600凭据.json> --output <数据盘新作业.json> --estimated-minutes <下界> <上界>`。只有单个统计 adapter 和官方 Agent-Train 快照能进入此入口；凭据仅注入子进程环境。需由 tmux 等后台执行，输出 `.run.json`、日志、有效配置及部署清单；时间估计不替代实际验收。

开发诊断不属于正式实验入口；仅显式同步私有检查代码后使用 `python -m development.checks.analyze_scores --manifest <部署manifest.json> --output <诊断.json>` 完整校验部署并汇总分数/阈值/分位数分布，不读取标签，不能据此声明检测效果或冷执行计时合格。

## Agent 完成后关机

`python ops/autodl/shutdown_after_agent.py --job <任务目录> --output <结果目录>` 只检查。加 `--execute` 后，只有 Agent 完整流结束 (`stream_exhausted`)、调查与评价退出码均为0且结果已写入，才同步磁盘并调用 AutoDL 官方 `/usr/bin/shutdown`。预算停止、连续无效动作或执行失败均不关机。应在工具子进程结束后调用，不会释放实例或删除实验数据。参见 https://www.autodl.com/docs/save_money/ 。
