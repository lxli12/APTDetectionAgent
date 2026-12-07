# 开发与实验流程

本地 1206 当前采用 window_tool_history_v2：告警和笔记增量更新、按记录状态减重、事务预演复用及批量证据复核。七阶段使用用户确认的 Initial Compromise 至 Complete Mission 定义。详见[当前实施记录](context-memory-plan.md)和[工具协议](tools.md)。本轮未上传服务器，旧实验不直接以新协议恢复。

当前 26120302 分支执行第 1 窗对照实验，请使用[常驻模型、上传和运行命令](win1.md)，其中包含每轮预检及显存释放步骤。以下早期操作记录按当时版本保留。

历史更新日期：2026-12-02。当前 GPU 入口必须分别指定本地模型 `--llm-gpu`、检测器 `--detector-gpu`、训练 `--train-gpus` 或 rollout `--rollout-gpus`；独立检测器仍使用 `--gpu`。本页较早的模型预检和命令记录保留当时写法，当前启动与续跑以 README 和 docs/sft-rl.md 的角色参数为准；无设备声明的库导入默认隐藏全部 GPU。历史日志保留在本地 `archive/`，不作为当前实验结论。

## mini-agent新增配置与验证

参数、GPU约束及实际消费要求见[tool_route方案](tool-route-plan.md#121-名称模型与命令行入口)。prepare支持--mini-agent-model、--mini-agent-context-window-tokens，check-model/run支持--mini-agent-gpu；未指定mini-agent模型则关闭新路由。mini-agent模型、GPU与context须独立可控，输出比例独立配置，绝对额度按各自模型派生。模型检查必须覆盖两者；启动器只允许明确指定的设备，不自动扩展CUDA白名单。本地回归已覆盖API/本地装配、真实环境工具入口、原文分页与恢复、服务复用、RL独立服务的进程参数和设备范围，以及原生训练模板与loss mask；模型输出使用模拟响应，不代表服务器真实GPU、完整RL训练或筛选质量验证。不能用导入或schema存在替代实际调用验证。

## 准备输入与共享产物

在发布源码目录 `src/` 执行。先在外层激活现有环境，再进入源码目录；脚本也会自行定位 `src/`。配置实际数据路径和来源，使用现有 `dataset_public.json`、`labels-manifest.json` 与标签 CSV；不重新生成元数据。正常训练和验证日期由公开元数据提供。

```bash
bash scripts/data_process.sh --datasets_name theia_e3 --exp_name 26112802
```

此阶段只使用 CPU，发布正常训练／验证窗口 `artifacts/shared/events/`、共享图 `artifacts/shared/graphs/graph.sqlite` 和完整测试评价节点 `artifacts/shared/universe.json`。测试总体按原始事件读取口径批量提取，不加载标签，不进入训练或模型调查。重复执行复用已发布产物。`results/shared/resources.json` 保存该入口首次调用的实际用量；若调用时产物已存在，记录的是复用开销，后续调用不覆盖它。

### 已有实验只补评价总体

在本目录 `src_26120302_1206_3/` 执行下列本地补生成入口；不执行正常窗口导出、构图、特征化或训练。已有纯 UUID 列表直接复用，不重新扫描事件，不覆盖已有权重、校准和评价结果。

```bash
bash scripts/data_process.sh --datasets_name cadets_e3 --exp_name 26112802 --universe-only
```

唯一生产入口为共享准备。旧 `export-universe` 和 `control preflight --universe-output` 已移除；新代码只读取纯 UUID 数组，不读取旧引用格式。精确历史实验仍使用归档源码，不改写历史产物。共享总体缺失时独立评价提示补生成，不自动扫描测试数据。

### 只重算 detector 效果指标

```bash
bash scripts/eval_det_base.sh --datasets_name cadets_e3 --exp_name 26112802 --detector_name magic --evaluate-only
```

读取现有最终评分索引、窗口和资源记录及共享总体，重写效果指标与节点分类 CSV；不需要 `--gpu`，不装载部署模型，不训练、不推理、不清理评分目录，不改写权重、评分、窗口或原资源记录。完整结果和共享总体一致时无需重算。普通测试推理仍显式传 `--gpu`。

### 系统 baseline 与独立 detector

本目录合入服务器 `/data1/lexinLi/APTDetectionAgent/src_27b_26120504` 的 ProvSeek、ProvAgent、OCR-APT 系统链路及 ProvFusion detector。来源与固定版本见 [第三方说明](../THIRD_PARTY_NOTICES.md)，协议与验证范围见 [comparisons.md](comparisons.md)。服务器源码只读归档于指定 development 目录，本轮不修改服务器代码或环境。

ProvSeek／ProvAgent 的训练入口只接收 `--prepare_path` 定位共享准备目录，不再接收独立训练 `--exp_name`。权重、校准、正常参照和训练记录分别写入该目录的对应方法分类。调查 `--exp_name` 仍是独立调查名，输出保存在 `outputs/<dataset>/baselines/<exp_name>/`。OCR-APT 系统直接复用同一准备目录的 detector 或完整评分，不另训一份 detector。

Agent、detector、系统 baseline 及通用正式评价入口共用 `evaluation/labels.py::load_evaluation_universe` 和唯一共享路径。baseline 不再生成方法专属总体。Agent 配置不再重复保存总体路径；总体由数据集与 `prepare_path` 派生。区间调查仍在完整测试总体上评价，不把已看见节点当作新的评价分母。

## 按方法训练

```bash
bash scripts/run_detectors.sh \
  --datasets_name theia_e3 --detector_name velox --gpu 6 --exp_name 26112802
```

数据集、方法、GPU 和实验名必填；方法为 `velox`、`orthrus`、`nodlink`、`ocr_apt`、`flash`、`magic` 或 `provfusion`。同一次调用内部顺序处理指定数据集，不创建训练进程池。`--gpu 6` 指定服务器物理卡 6；进程只暴露该卡，内部使用逻辑 cuda:0。CPU 和词向量线程分别由 `configs/execution.yaml` 配置。

先完成共享准备，再在不同 tmux 中选择不同方法和可用 GPU。方法产物、日志和锁分开，共享输入复用。缺少共享输入时，训练提示先运行数据准备脚本。已完成方法直接复用；中断的方法可以重新指定后运行，但不提供训练 epoch 级恢复，不能把重启未完成方法说成续接其优化器。

```bash
tmux new -s apt-velox
bash scripts/run_detectors.sh --datasets_name theia_e3 --detector_name velox --gpu 6 --exp_name 26112802
# 按 Ctrl+b，松开后按 d；返回用 tmux attach -t apt-velox。
```

查看状态无需 GPU 参数：

```bash
bash scripts/run_detectors.sh status --datasets_name theia_e3 --detector_name velox --exp_name 26112802
```

训练方法及阈值来源见 [Detector 协议](detector-experiment-protocol.md)。训练不执行测试推理，也不计算标签指标。

## 独立检测测试与 Agent

```bash
bash scripts/eval_det_base.sh --datasets_name theia_e3 --exp_name 26112802 --detector_name velox --gpu 6
bash scripts/run_agent.sh prepare --datasets_name theia_e3 --prepare_path 26112802 --exp_name 26112802 --model glm-5.3
bash scripts/run_agent.sh run --datasets_name theia_e3 --prepare_path 26112802 --exp_name 26112802 --detector-gpu 6
bash scripts/eval_agent.sh --datasets_name theia_e3 --prepare_path 26112802 --exp_name 26112802
```

共享图和 detector 继续保存在 `outputs/<datasets_name>/<prepare_path>/`；调查结果独立写入 `outputs/<datasets_name>/agent/<exp_name>/`。`prepare_path` 是必填准备目录名，不是绝对路径。

运行和续跑必须按角色显式指定物理卡号：本地模型使用 --llm-gpu，原生检测器使用 --detector-gpu；API 模型不接受 --llm-gpu。启动脚本保留已有可见设备限制，轻量入口在导入 CUDA 依赖前设置进程范围。每个检测器子进程只看见自己指定的卡，父进程不会因快照或清缓存访问检测器卡。prepare 中的设备只作为冻结来源身份，run 参数只覆盖本次执行设备，不改任务、模型、产物身份和检查点恢复校验。GLM 分词器仍从已上传的 @model_root/llm-models/glm-5.3-tokenizer 读取，API 密钥仍通过 ZHIPU_API_KEY 提供。

先完成本次配置启用的 detector。`prepare` 只准备 Agent 任务，`run` 才启动调查；模型凭据由对应环境变量提供。Agent 的 detector 并发仍读取 detector_inference.workers，实际运行设备由本次 --detector-gpu 指定，不从 LLM 或训练角色回退。

## 历史实验恢复

旧 JSON 协议实验使用独立归档的精确历史源码恢复，不能直接用当前原生工具调用源码续跑。历史实验启动、设备选择和续跑命令见文末“2026-12-02 五个独立 tmux”。历史模型路径 Qwen3.8-27B 不代表本次 Qwen3.5-27B。

## 指定窗口建立空记忆调查

在 prepare 时指定 `--start-window N --window-count K`。N 从 1 开始，调查范围为原编号 N 至 N+K−1。省略 N 从第 1 窗开始，省略 K 调查到数据末窗。新实验使用独立实验名，后续 run 读取已冻结的范围。

例如 `--start-window 8 --window-count 4` 从空案件、空历史开始，依次调查第 8、9、10、11 窗。第一步可查询第 8 窗已经释放的数据，后续窗口可回查到第 8 窗起点。`--reuse-detectors-from` 只复用检测器结果，源缓存需覆盖请求范围。主调查及 mini-agent 均从头开始；本页历史实验记录里的检查点恢复命令仅适用于相应的归档版本。

## 产物与发布

配置正文只在 `results/<method>/config.yaml` 保存；部署清单引用该文件。四种方法的 `fit.json` 保存训练划分、选模规则和选定轮次，`resources.json` 保存实际统计。检测器任务记录开始时间，不使用 SHA 任务编号，也不保存 Git commit、源码清单或特征摘要审计。

交互终端原位刷新进度，后台按配置间隔记录。共享导出区分数据集、划分和日期；训练区分方法、类型和 epoch。启动或小样本链路验证不等于真实全流效果已验证。

本地代码、说明和脚本统一提交 `main`；当前 `docs/` 随代码发布，历史 `docs/archive/` 忽略。服务器业务源码应在启动前同步，不对正在运行的任务热改。

训练原位显示当前 epoch 的 batch 进度和最近 batch loss，不逐轮保留结束摘要。正常校准单独显示进度，完成后报告实际阈值、来源和规则。没有已知总数的迭代器只报已处理数量与耗时，不显示 `0%`、`?` 或虚假的剩余时间。

独立测试可在四个 tmux 中分别执行同一脚本，将 `--detector_name` 依次设为 `velox`、`orthrus`、`nodlink`、`ocr_apt`；每条命令均显式提供 `--gpu 6`。无需四份配置文件。每个进程只装载指定方法，测试协调开销写入该方法的 `resources.json`，不覆盖其他方法；Agent 的四路并发配置不变。

## 模型配置、重试与统一消息

`configs/agent.yaml` 只管理模型无关的调查配置，`configs/models.yaml` 管理模型接入和容量元数据。prepare 可用 `--models-config` 选择模型注册表；轨迹 generate、batch 使用同一注册表。新实验预算统一为Agent配置中的262144总容量，先预留1024，再按调查20%／摘要5%分配输出，输入为对应剩余部分，不被模型宣称容量放大。

API 每次请求等待 60 秒，首次失败后最多额外重试 10 次，退避从 5 秒按倍率 2 增长、最多 30 秒；参数只在 `defaults.api` 维护。重试属于同一次模型调用，不执行工具、不增加调查 step；成功响应保留原始结果和解析对象，失败尝试记录在响应元数据中。认证、权限、参数和额度耗尽不重试。终端打印错误正文、业务码、请求标识及重试进度；详情仍保存到轨迹。

调查消息固定为 system 协议加 user 上下文，字段按 role、content 排列。`models/` 统一官方聊天模板调用、API 请求参数、响应解析及训练 assistant 消息转换：Context 复用 chat_messages，API 与本地策略复用请求转换、模板调用及解析，SFT 导出与 ms-swift rollout 共用 training_messages。供应商的 reasoning_content 保持原名，训练转换保留思考和正式回答边界。每次实际输入完整保存；原始卡片和展示视图保持现有内存复用方式，不为文件去重引入热路径重读。没有记忆操作时不调用或记录空事务，工具限额从冻结运行配置读取。模块重命名后，所有调用方和文档使用同一个文件名，不保留旧名转发文件。

## 服务器代码替换与运行资源保留

本地和学校服务器共用同一份源码、配置和默认值，`configs/` 与其他发布文件一同覆盖，不再保留服务器独立修改的配置副本。可发布内容统一在 `src/`；Git 元数据、根忽略规则和本地协作要求留在仓库根目录。环境、缓存、数据集及实验产物留在外层，不放进可替换源码树。

```text
APTDetectionAgent/
├── src/                     完整发布单元：源码、配置、脚本、文档、许可证、公开元数据
├── .venv/                   检测器/Agent 已配置环境
├── .env                     凭据，继续由现有激活配置加载
├── .cache/                  下载和工具缓存
├── data/                    数据集、SFT 语料和 RL 片段
├── outputs/                 准备资源和实验产物
└── punkt_tab.zip 等         服务器已有资源，保持原位
```

`src/configs/paths.yaml` 的 `root: ..` 指向外层运行根目录；metadata 的位置由同一文件的 `data.metadata` 指定，解释器、数据集和 outputs 也按该 root 解析。model_root 仍按运行根目录解析，保留原模型目录关系。只在这里维护路径，本地与服务器均按相对布局工作，无需各自保存一份默认配置。脚本的默认环境是 `src/` 上一级的 `.venv`，`PYTHON` 仍可显式指定解释器。

日常更新使用下文[“每次从本地上传完整 src”](#1-每次从本地上传完整-src)的唯一上传命令：打包当前已保存的工作区内容，包含已暂存、未暂存及未忽略的新增文件，无需先提交。当前 `.gitignore` 生效；已删除或已改名的旧文件不再进入归档，并在服务器 src 内同步删除。临时索引不会改变真实 Git 暂存区、HEAD 或分支。

`-I` 强制传输全部发布文件，避免大小和修改时间相同时跳过实际内容不同的文件。不要把目标改为整个 APTDetectionAgent，也不要向归档里加入 `.venv`、`.env` 或产物。源码更新前结束相关任务；旧实验原始产物和精确历史源码继续保留，不用新版代码原地恢复旧协议实验。原先外层遗留的旧源码和配置不会被此同步删除；从 `src/` 启动，检测器工作进程也从当前源码目录导入，不再使用旧入口。外层旧文件若仍被历史产物引用，不在此次迁移中清理。

容器内继续使用原挂载对应的项目路径。若外层仍是 `/workspace/APTDetectionAgent`：

```bash
cd /workspace/APTDetectionAgent
source .venv/bin/activate
cd src
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm-5-3_test_26113002 --model glm-5.3
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm-5-3_test_26113002
```

这只是部署和启动说明，不会自动修改服务器或更新其 Python 环境。

## 统一环境迁移与双实验

以下流程统一使用 `.venv`。学校服务器可访问国内网络，但不能依赖 GitHub 等境外站点：普通依赖走已实测的国内镜像，境外专用包才在本地准备并上传；模型 API 单独做端点连通性测试。2026-11-30 只读核对的服务器信息及兼容边界见 [sft-rl.md](sft-rl.md#统一配置与命名)。本节是待执行命令，不表示服务器已经迁移或通过 GPU/模型测试。依赖采用已固定的组合，不执行不受约束的 latest 升级；Torch 2.10.0 来自当前 vLLM 0.19.1 的依赖要求。现有 550 驱动满足 CUDA 12.x 小版本兼容最低要求，但实际 PTX/JIT 路径必须通过下述测试；若失败，停止并让管理员处理驱动，不修改共享驱动或全局 CUDA。

### 1. 每次从本地上传完整 src

在 Mac 的本地终端完整粘贴执行，从 `bash <<'UPLOAD'` 到最后的 `UPLOAD`。显式使用 Bash，不依赖 zsh 交互注释设置。编辑器先保存文件；命令会把**当前工作区 src**中未被当前 Git 忽略规则排除的内容上传，包含已暂存、未暂存修改和新增文件，**无需 git commit 或 git push**。`git archive HEAD:src` 只包含最后一次提交，不能用于这类日常同步。更新前结束自己正在使用此源码或 `.venv` 的实验。

```bash
bash <<'UPLOAD'
set -euo pipefail
cd /Users/llliiix/APTDetectionAgent
ARCHIVE=$(mktemp /tmp/APTDetectionAgent-src.XXXXXX)
UPLOAD_INDEX=$(mktemp /tmp/APTDetectionAgent-index.XXXXXX)
trap 'rm -f -- "$ARCHIVE" "$UPLOAD_INDEX" "$UPLOAD_INDEX.lock"' EXIT
rm -- "$UPLOAD_INDEX"

GIT_INDEX_FILE="$UPLOAD_INDEX" git add -A -- src
SNAPSHOT=$(GIT_INDEX_FILE="$UPLOAD_INDEX" git write-tree)
git archive --format=tar "$SNAPSHOT:src" > "$ARCHIVE"

scp "$ARCHIVE" yuxin-lexin@182.44.36.83:/data1/lexinLi/APTDetectionAgent/APTDetectionAgent-src.tar
ssh yuxin-lexin@182.44.36.83 'bash -se' <<'REMOTE'
DEPLOY_ROOT=/data1/lexinLi/APTDetectionAgent
STAGED_CODE=$(mktemp -d)
trap 'rm -rf -- "$STAGED_CODE"' EXIT
tar -xf "$DEPLOY_ROOT/APTDetectionAgent-src.tar" -C "$STAGED_CODE"
mkdir -p "$DEPLOY_ROOT/src"
rsync -aiI --delete "$STAGED_CODE/" "$DEPLOY_ROOT/src/"
rm -f -- "$DEPLOY_ROOT/APTDetectionAgent-src.tar"
REMOTE
UPLOAD
```

容器内当前配置位于 `/workspace/APTDetectionAgent/src/configs/paths.yaml`；外层遗留的 `configs/paths.yaml` 不是当前源码入口。已经 prepare 的实验在 outputs 中保存了独立配置快照，上传不改写它；要采用新路径，用新实验名重新 prepare，再 run。

只在 `src/` 删除旧文件和替换配置。外层 `.venv`、`.env`、`.cache`、数据和 outputs 都不被同步删除；本地临时归档、索引和服务器上传归档会清理。命令不提交或推送 Git；使用临时索引写入可复用的 Git 对象与树，原暂存内容保留。若宿主机返回 src 权限不足，先处理本项目目录的写权限，不扩大删除范围或更改别人的目录。

### 2. 进入指定容器并备份环境（迁移仅执行一次）

在服务器终端执行：

```bash
ssh yuxin-lexin@182.44.36.83
sudo /usr/bin/docker exec -it --user 0 --workdir /workspace lexin_docker /bin/bash
```

以下都在容器内执行。先停止自己旧版本的 Agent/训练作业；不要停止其他人的任务。备份保留原环境和激活时自动读取 `.env` 的配置。

```bash
cd /workspace/APTDetectionAgent
ENV_BACKUP="$PWD/.venv.backup-$(date +%Y%m%d-%H%M%S)"
cp -a .venv "$ENV_BACKUP"
printf '环境备份：%s\n' "$ENV_BACKUP"
source .venv/bin/activate
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
```

不要把备份当作另一个可直接运行的虚拟环境；其入口仍绑定原路径。恢复时先结束自己的项目进程，再把失败的 `.venv` 移到新的备份名，将上述完整备份放回 `.venv`，使用新终端重新激活。

### 3. 从 Mac 上传三个境外依赖包

学校服务器可以访问国内网络，但不能依赖 GitHub 等境外站点。2026-11-30 已在指定容器实测：清华、阿里、中科大 PyPI 镜像均返回 200；清华镜像中 ms-swift 4.6.1、FlashAttention 2.8.3.post2、causal-conv1d 1.7.0 的对应文件地址也返回 200。

因此正常流程使用国内镜像，不构建本地 Docker 镜像、不制作全量离线包。保留已安装的项目 CUDA 12.8、Torch 2.10.0+cu128 及 pt210cu128 PyG。此前安装失败是 nostril 的 GitHub 克隆失败；原环境里的 nostril 虽仍为 1.2.0，仍需从 requirements 中消除克隆地址，避免再次触发 Git。

本地 `.cache/server-install/` 已准备好以下三个包，共约 15 MB：固定提交构建的 `nostril-1.2.0-py3-none-any.whl`、Linux/Python 3.11 的 torchaudio 2.10.0+cu128、torchvision 0.25.0+cu128。后两项的 `+cu128` 专用版本不依赖国内镜像提供。nostril 的 wheel 是纯 Python 通用包，其余两个明确使用 Linux x86_64 wheel，不能替换为 Mac wheel。

**当前这次恢复，只在 Mac 本地执行下面的上传块即可。** 不需要再安装或启动 Docker，不用重做环境备份与 CUDA 安装。

```bash
(
set -euo pipefail
cd /Users/llliiix/APTDetectionAgent
tar -C .cache/server-install -cf .cache/APTDetectionAgent-install-fix.tar .
scp .cache/APTDetectionAgent-install-fix.tar \
  yuxin-lexin@182.44.36.83:/data1/lexinLi/APTDetectionAgent/APTDetectionAgent-install-fix.tar
)
```

<details>
<summary>只有本地这三个包不存在时，才执行以下准备命令</summary>

以下下载和 nostril 纯 Python 构建均在可访问境外网站的 Mac 执行。临时准备环境留在 `.cache`，不会更改服务器 `.venv`；CUDA 扩展不在 Mac 编译。

```bash
(
set -euo pipefail
cd /Users/llliiix/APTDetectionAgent
mkdir -p .cache/server-install .cache/nostril-source
python3 -m venv .cache/package-preparer
PREP="$PWD/.cache/package-preparer/bin/python"
"$PREP" -m pip install wheel 'setuptools>=77.0.3,<81'
"$PREP" - <<'PY'
from pathlib import Path
import subprocess
import sys

requirements = Path('src/requirements.txt').read_text().splitlines()
line = next(line for line in requirements if line.startswith('nostril @ git+'))
commit = line.rsplit('@', 1)[1]
archive = Path('.cache/nostril-source') / f'nostril-{commit}.zip'
if not archive.exists():
    subprocess.run(['curl', '-fL', '--retry', '3', '--connect-timeout', '30', '-o', str(archive), f'https://codeload.github.com/casics/nostril/zip/{commit}'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-index', '--no-deps', '--no-build-isolation', '--wheel-dir', '.cache/server-install', str(archive)], check=True)
rows = [line for line in Path('src/requirements-learning.txt').read_text().splitlines() if line.startswith(('torchaudio==', 'torchvision=='))]
subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary=:all:', '--python-version', '3.11', '--implementation', 'cp', '--abi', 'cp311', '--platform', 'manylinux_2_28_x86_64', '--index-url', 'https://download.pytorch.org/whl/cu128', '--dest', '.cache/server-install', *rows], check=True)
PY
)
```

准备成功后执行上面的上传块。

</details>

### 4. 服务器使用国内镜像恢复安装

在指定学校容器内一次粘贴执行。命令只改本项目 `.venv` 和 `.cache`；保留原备份，不重复卸载已正确安装的 Torch/PyG。已有激活配置会加载项目 CUDA 12.8。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
mkdir -p .cache/server-install
tar -xf APTDetectionAgent-install-fix.tar -C .cache/server-install

# 展开三层依赖文件，替换 Git 依赖，并去掉境外索引和 find-links。
python - <<'PY'
from pathlib import Path

packages = Path('.cache/server-install').absolute()
nostril = packages / 'nostril-1.2.0-py3-none-any.whl'
if not nostril.is_file():
    raise FileNotFoundError(nostril)
pending = [Path('src/requirements-learning.txt')]
seen, rows = set(), []
while pending:
    path = pending.pop()
    if path in seen:
        continue
    seen.add(path)
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('-r '):
            pending.append(path.parent / line[3:].strip())
        elif line.startswith(('--index-url', '--extra-index-url', '--find-links')):
            continue
        elif line.startswith('nostril @ git+'):
            rows.append(str(nostril))
        else:
            rows.append(line)
Path('.cache/requirements-school.txt').write_text('\n'.join(rows) + '\n')
PY

INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
PACKAGES="$PWD/.cache/server-install"
python -m pip install -i "$INDEX" wheel packaging ninja 'setuptools>=77.0.3,<81' 'cmake>=3.26.1'
python -m pip install --no-index --no-deps --force-reinstall "$PACKAGES/nostril-1.2.0-py3-none-any.whl"

# 源码编译使用服务器已有项目 CUDA，跳过扩展构建器对 GitHub wheel 的探测。
export TORCH_CUDA_ARCH_LIST=8.0
export FLASH_ATTN_CUDA_ARCHS=80
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export CAUSAL_CONV1D_FORCE_BUILD=TRUE
export MAX_JOBS=8
export NVCC_THREADS=2
python -m pip install -i "$INDEX" --find-links="$PACKAGES" --prefer-binary --no-build-isolation \
  -r .cache/requirements-school.txt
python -m pip check
python -c 'import nostril; print("nostril 导入通过")'
)
```

`requirements-school.txt` 是临时安装输入，不是第二份版本配置；包版本仍从原 requirements 派生。国内镜像提供普通包和扩展源码，本地目录提供 nostril 和两个专用 CUDA wheel；服务器不会再执行 nostril 的 GitHub 克隆。FlashAttention、causal-conv1d 在服务器本地编译，可能耗时，命令未退出前等待，不因暂时没有新日志重复启动。

若清华镜像临时异常，可将同一命令块中的 INDEX 换成已实测可访问的 `https://mirrors.aliyun.com/pypi/simple/`。不改版本，不全局修改 pip 配置，不建议在服务器重试 GitHub。其他境外专用包缺失时，只为该包本地准备并上传，不把整个环境改成全离线构建。

安装和 pip check 成功后继续第 5 节。若报 CUDA 构建错误，保留具体错误再定位；国内网络可用不等于 CUDA 编译或完整训练已验证。

依据：[FlashAttention 关闭 GitHub wheel 探测的构建开关](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/setup.py)、[causal-conv1d 对应构建开关](https://github.com/Dao-AILab/causal-conv1d/blob/v1.7.0/setup.py)。

#### 4.1 pip check 只剩 decord 平台标签错误

若唯一剩余输出为 `decord 0.6.0 is not supported on this platform`，对应官方 Linux wheel 的文件名为 `py3-none-manylinux2010_x86_64`，但内部 WHEEL 标成 `cp36-cp36m-manylinux2010_x86_64`。2026-11-30 已核对国内镜像文件与 PyPI 官方 SHA256 一致，服务器 Python 3.11 的 `import decord` 正常；modelscope、qwen-vl-utils 依赖它，不应直接删除。以下对同一版本重打包修正元数据，代码与 libdecord.so 保持不变；wheel pack 重新生成 RECORD 哈希，不直接修改已安装包的标签来掩盖错误。

在服务器容器已激活的项目环境执行一次：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
mkdir -p .cache/decord-tag-fix/{original,unpacked,fixed}
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple wheel
python -m pip download -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --no-deps --only-binary=:all: -d .cache/decord-tag-fix/original decord==0.6.0
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile

root = Path('.cache/decord-tag-fix')
work = root / 'unpacked/decord-0.6.0'
with ZipFile(root / 'original/decord-0.6.0-py3-none-manylinux2010_x86_64.whl') as archive:
    archive.extractall(work)
metadata = work / 'decord-0.6.0.dist-info/WHEEL'
metadata.write_text(metadata.read_text().replace('Tag: cp36-cp36m-', 'Tag: py3-none-'))
PY
python -m wheel pack --build-number 1 -d .cache/decord-tag-fix/fixed \
  .cache/decord-tag-fix/unpacked/decord-0.6.0
python -m pip install --no-index --no-deps --force-reinstall \
  .cache/decord-tag-fix/fixed/decord-0.6.0-1-py3-none-manylinux2010_x86_64.whl
python -m pip check
)
```

修复成功应输出 `No broken requirements found.`，然后继续第 5 节。此修复只针对上述已核对的同一 wheel，不适用于任意二进制 ABI 不兼容，也不替代 CUDA 或模型测试。依据：[decord 的 ctypes 加载方式](https://github.com/dmlc/decord/blob/v0.6.0/python/decord/_ffi/base.py)、[wheel pack 会重建 RECORD](https://wheel.readthedocs.io/en/stable/reference/wheel_pack.html)。

#### 4.2 PyG 提示 GLIBC_2.32 not found

容器 glibc 为 2.31，而实际下载的 pt210cu128 预编译扩展需要 GLIBC_2.32；其 `linux_x86_64` 文件名并不承诺兼容 glibc 2.31。仅匹配 Torch/CUDA 版本不足以保证此 wheel 可用。保留系统 glibc 和已安装 Torch，在同一服务器用项目 CUDA 12.8 编译两个扩展。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_HOME="$PWD/.cuda-12.8"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.0
export FORCE_CUDA=1
export MAX_JOBS=8
nvcc --version

# 必须使用源码，不复用已知不兼容的预编译包或 wheel 缓存；不更换 Torch 和其他依赖。
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --no-cache-dir --no-binary=torch-scatter --no-build-isolation --no-deps --force-reinstall \
  torch-scatter==2.1.2
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --no-cache-dir --no-binary=torch-sparse --no-build-isolation --no-deps --force-reinstall \
  torch-sparse==0.6.18
python -m pip check
)
```

编译可能耗时；两项安装完成后执行第 5 节实际 CUDA 运算。不升级系统 glibc，不复制其他系统的 libc.so.6，也不再覆盖安装原来的 pt210 预编译 wheel。源码编译版不一定带 `+pt210cu128` 版本后缀，实际 CUDA 计算通过才是验证依据。`FORCE_CUDA=1` 来自 [scatter](https://github.com/rusty1s/pytorch_scatter/blob/2.1.2/setup.py) 与 [sparse](https://github.com/rusty1s/pytorch_sparse/blob/0.6.18/setup.py) 官方构建入口。

### 5. CUDA、PyG 和训练扩展预检

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd src
python - <<'PY'
from importlib.metadata import version
import torch
from torch_scatter import scatter
from torch_sparse import SparseTensor
import gensim
import swift
import flash_attn
import fla
import causal_conv1d
import trl
from flash_attn import flash_attn_func
from causal_conv1d import causal_conv1d_fn

for name in ('torch', 'torch-geometric', 'torch-scatter', 'torch-sparse', 'numpy', 'gensim', 'transformers', 'ms-swift', 'vllm'):
    print(name, version(name))
for gpu in (4, 5, 6):
    torch.cuda.set_device(gpu)
    device = f'cuda:{gpu}'
    x = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    assert torch.isfinite(x @ x).all()
    index = torch.tensor([0, 1, 0], device=device)
    result = scatter(torch.ones(3, device=device), index, dim=0)
    assert result.tolist() == [2.0, 1.0]
    matrix = SparseTensor(row=index, col=torch.tensor([0, 1, 1], device=device), value=torch.ones(3, device=device), sparse_sizes=(2, 2))
    assert matrix.matmul(torch.ones(2, 1, device=device)).flatten().tolist() == [2.0, 1.0]
    torch.cuda.synchronize(gpu)
    print('CUDA/PyG 实际计算通过：', gpu, torch.cuda.get_device_name(gpu))
torch.cuda.set_device(4)
q = torch.randn(1, 32, 2, 64, device='cuda:4', dtype=torch.bfloat16)
assert torch.isfinite(flash_attn_func(q, q, q, causal=True)).all()
x = torch.randn(1, 16, 32, device='cuda:4', dtype=torch.bfloat16)
w = torch.randn(16, 4, device='cuda:4', dtype=torch.bfloat16)
assert torch.isfinite(causal_conv1d_fn(x, w)).all()
torch.cuda.synchronize(4)
print('FlashAttention 与 causal-conv1d 实际计算通过：GPU 4')
print('包导入和基础 CUDA 扩展检查通过；尚不代表完整训练已验证。')
PY
)
```

### 6. RL 后端短生成检查

下方`max_model_len=32768`仅为短生成预检限定服务容量，不能证明完整context可运行。当前Agent新实验默认总容量为256K，预算以`configs/agent.yaml`为准；旧预检参数不作为Agent默认值。

只在此测试进程及其子进程中把物理 GPU 4 映射为可见设备 0。vLLM 使用 spawn 时必须从可重新导入的真实文件启动，并将模型初始化放在 main 入口保护内；不能用 `python - <<'PY'` 直接运行，否则子进程会尝试读取不存在的 `<stdin>`。下面只在外层 `.cache` 生成临时预检文件，不增加公开源码。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
mkdir -p .cache
cat > .cache/check_vllm_qwen.py <<'PY'
"""通过真实文件入口验证本地 Qwen 的 vLLM 短生成。"""

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from apt_detection_agent.models.templates import render_chat, template_options


def main():
    """加载本地权重并执行一次短生成；子进程导入时不再次创建引擎。"""
    model = '/workspace/llm-models/Qwen3.5-9B'
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    messages = [{'role': 'user', 'content': '请直接回答：连接正常。'}]
    prompt = render_chat(tokenizer, messages, template_options({}, False), tokenize=False)
    llm = LLM(model=model, dtype='bfloat16', max_model_len=32768, gpu_memory_utilization=0.5,
              max_num_seqs=1, limit_mm_per_prompt={'image': 0, 'video': 0})
    result = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=64))
    text = result[0].outputs[0].text.strip()
    assert text, 'vLLM 返回空结果'
    print('vLLM 实际生成通过：', text)


if __name__ == '__main__':
    main()
PY
cd src
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 \
python ../.cache/check_vllm_qwen.py
)
```

出现“vLLM 实际生成通过”才算完成本项预检；短生成不等于 SFT/RL 优化步骤或完整实验已通过。`spawn` 文件入口要求见 [Python 官方说明](https://docs.python.org/3.11/library/multiprocessing.html#the-spawn-and-forkserver-start-methods)。若随后出现 PTX、驱动或其他 CUDA 内核错误，保留新的根因继续定位，不把它们归因于已修复的 stdin 问题，也不自行替换系统驱动、libcuda 或 glibc。

### 7. 当前模型预检与调查启动

旧的正文 JSON 模型预检已被原生工具调用替换。当前五组实验请使用文末“2026-12-02 五个独立 tmux”，不再执行旧的双 tmux 命令。环境迁移只做一次，不重复安装已配置依赖。

### 9. 新环境安装期间临时使用旧备份跑 GLM

2026-11-30 在指定容器只读确认备份 `.venv.backup-20261130-095848` 存在；其 Python 前缀与 torch 路径均属于备份目录，Torch 2.8.0+cu126、NumPy 1.26.4、Gensim 4.3.3 的导入和 GPU 5 的 scatter/sparse 实际运算已通过，当前命令入口和四个 detector deployment 路径可用。完整 Agent 实验未代为运行。备份没有 ms-swift/vLLM，本节只用于 GLM API 调查。

打开另一个连接到同一容器的终端，创建独立会话；不停止正在进行的安装：

```bash
tmux new-session -s apt_glm_oldenv
```

备份由 cp -a 创建，activate 中仍保存原 `.venv` 路径，不能通过 source 备份 activate 选择旧包。下面显式指定旧 Python 和四个检测器的旧解释器，使用 GPU 5 与独立实验名；当前 `.venv` 可继续安装。Python 和动态库目录来自备份，数据与源码仍使用当前项目，实验期间不要再覆盖正在使用的源码或删除备份。

```bash
bash <<'OLD_RUN'
set -euo pipefail
cd /workspace/APTDetectionAgent
OLD_ENV="$PWD/.venv.backup-20261130-095848"
export VIRTUAL_ENV="$OLD_ENV"
export PATH="$OLD_ENV/bin:$PATH"
export PYTHON="$OLD_ENV/bin/python"
set -a
source .env
set +a
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd src
EXP_NAME="glm-5-3_oldenv_$(TZ=Asia/Shanghai date +%y%m%d_%H%M%S)"
printf '旧环境实验名：%s\n' "$EXP_NAME"

"$PYTHON" - <<'PY'
from apt_detection_agent.agent.experiments import model_settings
from apt_detection_agent.agent.factory import get_model
from apt_detection_agent.models.messages import chat_messages
from apt_detection_agent.utils.configuration import load_yaml

config = model_settings(load_yaml('configs/agent.yaml'), 'glm-5.3')
policy, builder = get_model(config)
response = policy.act({'messages': chat_messages('只返回一个 JSON 对象。', {'request': '请返回 {"ok": true}'}), 'max_output_tokens': 1024})
assert response.decision == {'ok': True}, response.decision
print('旧环境 GLM API 与 tokenizer 预检通过')
PY

bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name "$EXP_NAME" --model glm-5.3 \
  --detector-gpu 5 --detector-python "$OLD_ENV/bin/python"
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name "$EXP_NAME"
OLD_RUN
```

按 Ctrl-b、d 脱离后任务继续运行。此实验使用旧依赖组合，以独立名称保存；与新环境实验比较时须保留该环境差异。安装与调查仍共享 CPU、内存和磁盘，可能互相减速。GLM 网络预检失败会停止，不创建后续调查。

第 5 节的多 GPU 计算测试需要先设置当前设备，再创建或使用该设备上的扩展张量；实际 DetectorWorker 在启动时也设置当前设备。仅传入 cuda:N 而不切换当前 CUDA 设备，旧扩展可能给出错误的 CSR 结果，不能据此判定备份损坏。

### 调查日志与模型请求失败

思考开关统一使用 `agent.yaml` 的 `defaults.context.tokenizer.chat_template_kwargs.enable_thinking`（默认 true）；调查、历史摘要、本地模板、SFT 和 RL 复用该设置，摘要不再单独关闭思考。模型专用参数转换集中在 `models/`。GLM-5.3 不接受关闭思考。

API 请求沿用统一等待和重试额度；包括历史摘要在内的模型请求最终失败后，以 `policy_error` 停止实验并保存失败响应，不继续调查。摘要内容格式不合格仍使用独立的摘要格式重试配置。每个调查决策在结束时输出一行工具、状态、耗时和实际输入/输出 token 数；凭据仍脱敏。告警操作只输出案件和操作，完整告警继续保存于轨迹和预测产物。

### 恶意节点口径与模型输出适配

`manage_alert.nodes` 只提交有证据支持恶意行为的节点；每个 reason 解释该节点的具体恶意行为及引用依据，与合理的良性解释区分。证据图中的全部实体、受害对象和普通工具不能仅因发生交互就加入 `predicted_malicious_nodes`；完整关系仍保存在原始证据和调查记忆中。system prompt、告警工具合同和历史压缩提示词使用同一口径。现有来源检查只核对证据归属，不宣称自动验证语义上的恶意性。

此处记录的是原 JSON 决策协议：接受完整 JSON 对象或单个完整 JSON 代码块。2026-12-02 起，当前调查使用原生工具调用，该决策解析入口已删除；代码块兼容只保留在原历史摘要 JSON 流程。

## 当前工具合同与组合消融

普通实验和消融统一直接提交结论与证据引用；结案／任务完成不再依赖笔记ID。新实验可在prepare或首次run重复传入--ablation，例如：

```bash
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm_no_notes_tasks --model glm-5.3 \
  --ablation no_note_memory --ablation no_task_memory
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm_no_notes_tasks --detector-gpu 5
```

同一命令中的关闭项按AND组合，不是多个实验；实验网格用--variant选择预注册组合，其YAML每个variant包含ablations列表。resume不改变冻结组件与思考设置。普通Agent、轨迹generate/batch和RL rollout消费同一套组件语义。

本次结论参数与消融配置是新合同，不能把新源码直接覆盖旧实验历史源码后承诺原地恢复。旧实验按独立归档的精确历史源码读取／恢复；不新增旧commit白名单或兼容转发。服务器目前未部署这些改动，运行中的实验不受本地修改影响。

## 2026-12-02 原生工具调用

调查继续按当前状态视图运行，工具声明通过独立 tools 参数传入；每步只接收一个原生工具调用，不再接收正文 JSON 决策包或独立行动摘要。工具合同、参数业务校验、执行反馈和预算扣减规则保持不变。历史压缩继续返回原摘要 JSON。

API、本地 vLLM、tokenizer 计数、SFT 导出和 Swift RL 复用 models 中的工具与消息适配。轨迹记录当步工具声明，SFT 使用实际模型消息；RL 将当步工具声明传到训练编码，并保留实际生成 token 和 loss mask。新协议标识参与策略身份和语料检查，旧协议产物仍按精确历史源码使用。

## 2026-12-02 五个独立 tmux

本节用于工具输出合同修复后的全新重跑，实验名统一改为 26120202，tmux 名增加 _v2；保留旧 26120201 的失败轨迹、检查点和日志，不迁移旧哈希，不对旧实验执行 prepare 或无 --resume 的 run。先执行本页“每次从本地上传完整 src”，只同步 src，保持外层环境、凭据、数据、detector 准备产物和历史实验不变；上传前停止自己仍使用当前 src 的旧作业，历史实验继续使用归档源码。

服务器项目内只读核对确认：theia_e3 和 clearscope_e3 的 outputs/<数据集>/26112802/artifacts 均含现有 detector 产物。本次不重做 detector 训练或共享数据准备，Agent prepare 只是为新实验引用这些部署。用户确认新增 27B 宿主路径为 /data1/lexinLi/llm-models/Qwen3.5-27B，与旧 Qwen3.8-27B 不同；现有容器模型目录为 /workspace/llm-models。paths.yaml 的 model_root 相对于运行根目录解析，在容器中为 /workspace；9B 使用 models.student，27B 使用 models.qwen35_27b，GLM tokenizer 沿用该根目录的已上传资源。

| tmux | 数据集 | 模型 | LLM GPU | detector GPU |
| --- | --- | --- | --- | --- |
| apt_theia_glm53_v2 | theia_e3 | GLM-5.3 API | 无 | 6 |
| apt_theia_qwen9_v2 | theia_e3 | Qwen3.5-9B | 6 | 6 |
| apt_theia_qwen27_v2 | theia_e3 | Qwen3.5-27B | 5 | 5 |
| apt_clear_glm53_v2 | clearscope_e3 | GLM-5.3 API | 无 | 4 |
| apt_clear_qwen9_v2 | clearscope_e3 | Qwen3.5-9B | 4 | 4 |

五个会话分开监控。GLM 本身不使用 GPU；同卡 GLM 和 Qwen 调查各自的 detector 仍分别占用该卡。这里不承诺未实测的并发峰值显存或吞吐。

上传后从服务器进入现有容器，不安装或重建环境：

```bash
ssh yuxin-lexin@182.44.36.83
sudo /usr/bin/docker exec -it --user 0 --workdir /workspace lexin_docker /bin/bash
```

依次创建下面的会话并粘贴会话内命令。启动后用 Ctrl+b，再按 d 脱离，然后创建下一个；不要在旧 tmux 内嵌套创建。会话内用子 shell 的 set -e 保证 prepare 或模型预检失败就停止，检查失败不会启动 Agent。

check-model 从本实验保存的配置加载真实 tokenizer、模型、预算和全部工具声明，要求一次包含数组参数的原生 read_audit_events 调用，并验证原 summary JSON。它不执行工具、不启动 detector、不写入调查历史；本地服务在 finally 中关闭。预检阶段结果保存于 results/agent/model-check.json，vLLM 日志位于 runtime/agent/model-check/logs/vllm.log；正式 run 初始化会重置这部分 Agent 临时产物，因此失败时在启动 run 前查看，成功以控制台 model_check_passed 为准。正式服务日志为实验根目录的 logs/vllm.log。短生成成功只证明该预检链路，不等于完整调查或训练成功。

各会话先设置仅包含指定物理卡的外层白名单，CLI 再按角色缩小范围；Agent 协调进程无可见 CUDA 卡，vLLM 与每个 detector 子进程只见该角色的一张卡，内部编号为 cuda:0。prepare 的 nvidia-smi 硬件记录是一次只读查询，不创建 GPU 计算上下文；它列出卡信息不等于占用全部卡。

### apt_theia_glm53_v2

```bash
tmux new-session -s apt_theia_glm53_v2
```

在新会话内执行：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 APT_CUDA_ALLOWED_DEVICES=6
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
if [[ -z "${ZHIPU_API_KEY:-}" ]]; then
  read -rsp "ZHIPU_API_KEY: " ZHIPU_API_KEY
  echo
fi
export ZHIPU_API_KEY
if [[ ! -f ../outputs/theia_e3/agent/glm53_tc_26120202/results/agent/config.yaml ]]; then
  bash scripts/run_agent.sh prepare \
    --datasets_name theia_e3 --prepare_path 26112802 \
    --exp_name glm53_tc_26120202 --model glm-5.3 \
    --detector-gpu 6 --detector-python /workspace/APTDetectionAgent/.venv/bin/python
fi
bash scripts/run_agent.sh check-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm53_tc_26120202
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm53_tc_26120202 --detector-gpu 6
)
```

### apt_theia_qwen9_v2

```bash
tmux new-session -s apt_theia_qwen9_v2
```

在新会话内执行：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 APT_CUDA_ALLOWED_DEVICES=6
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
if [[ ! -f ../outputs/theia_e3/agent/qwen35_9b_tc_26120202/results/agent/config.yaml ]]; then
  bash scripts/run_agent.sh prepare \
    --datasets_name theia_e3 --prepare_path 26112802 \
    --exp_name qwen35_9b_tc_26120202 --model local \
    --detector-gpu 6 --detector-python /workspace/APTDetectionAgent/.venv/bin/python
fi
bash scripts/run_agent.sh check-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_9b_tc_26120202 --llm-gpu 6
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_9b_tc_26120202 --llm-gpu 6 --detector-gpu 6
)
```

### apt_theia_qwen27_v2

```bash
tmux new-session -s apt_theia_qwen27_v2
```

先执行初始化与短生成预检；此块不启动 Agent 或 detector：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5 APT_CUDA_ALLOWED_DEVICES=5
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
if [[ ! -f ../outputs/theia_e3/agent/qwen35_27b_tc_26120202/results/agent/config.yaml ]]; then
  bash scripts/run_agent.sh prepare \
    --datasets_name theia_e3 --prepare_path 26112802 \
    --exp_name qwen35_27b_tc_26120202 --model local \
    --detector-gpu 5 --detector-python /workspace/APTDetectionAgent/.venv/bin/python \
    --set 'policy.base_model_path="@models.qwen35_27b"'
fi
bash scripts/run_agent.sh check-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_tc_26120202 --llm-gpu 5
)
```

预检通过后，27B 的正式调查命令单独执行。短生成不能证明满长输入或与 detector 同卡的显存峰值；若仍在逐步验证阶段，先保留上一步结果。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5 APT_CUDA_ALLOWED_DEVICES=5
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_tc_26120202 --llm-gpu 5 --detector-gpu 5
)
```

### apt_clear_glm53_v2

```bash
tmux new-session -s apt_clear_glm53_v2
```

在新会话内执行：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 APT_CUDA_ALLOWED_DEVICES=4
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
if [[ -z "${ZHIPU_API_KEY:-}" ]]; then
  read -rsp "ZHIPU_API_KEY: " ZHIPU_API_KEY
  echo
fi
export ZHIPU_API_KEY
if [[ ! -f ../outputs/clearscope_e3/agent/glm53_tc_26120202/results/agent/config.yaml ]]; then
  bash scripts/run_agent.sh prepare \
    --datasets_name clearscope_e3 --prepare_path 26112802 \
    --exp_name glm53_tc_26120202 --model glm-5.3 \
    --detector-gpu 4 --detector-python /workspace/APTDetectionAgent/.venv/bin/python
fi
bash scripts/run_agent.sh check-model \
  --datasets_name clearscope_e3 --prepare_path 26112802 \
  --exp_name glm53_tc_26120202
bash scripts/run_agent.sh run \
  --datasets_name clearscope_e3 --prepare_path 26112802 \
  --exp_name glm53_tc_26120202 --detector-gpu 4
)
```

### apt_clear_qwen9_v2

```bash
tmux new-session -s apt_clear_qwen9_v2
```

在新会话内执行：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 APT_CUDA_ALLOWED_DEVICES=4
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
if [[ ! -f ../outputs/clearscope_e3/agent/qwen35_9b_tc_26120202/results/agent/config.yaml ]]; then
  bash scripts/run_agent.sh prepare \
    --datasets_name clearscope_e3 --prepare_path 26112802 \
    --exp_name qwen35_9b_tc_26120202 --model local \
    --detector-gpu 4 --detector-python /workspace/APTDetectionAgent/.venv/bin/python
fi
bash scripts/run_agent.sh check-model \
  --datasets_name clearscope_e3 --prepare_path 26112802 \
  --exp_name qwen35_9b_tc_26120202 --llm-gpu 4
bash scripts/run_agent.sh run \
  --datasets_name clearscope_e3 --prepare_path 26112802 \
  --exp_name qwen35_9b_tc_26120202 --llm-gpu 4 --detector-gpu 4
)
```

查看与回到某个实验：

```bash
tmux ls
tmux attach-session -t apt_theia_qwen27_v2
```

正式调查日志在 outputs/<数据集>/agent/<实验名>/logs/agent/debug.log，原生本地服务日志在同一实验根目录的 logs/vllm.log；原始调用保存在 traces/agent/calls/。中断后复用相同实验名及本次 run 的 GPU 参数，末尾增加 --resume；不重新 prepare，不把旧 JSON 实验当作本次实验续跑。预检失败时先检查 model-check.json 或预检 vLLM.log，修复后重跑 check-model，再执行 run。

GLM-5.3 本轮单次逻辑请求最多尝试 30 次，models.yaml 的 retry_limit=29 表示首次请求加最多 29 次重试。调查和摘要共用该策略；其他 API 保留默认 10 次重试，本地 vLLM 不增加重试。鉴权、参数等不可重试错误仍立即停止；失败尝试保留实际错误与 request_attempts，不伪装成多个调查决策。

此次离线检查从现有实验的 147 条工具调用提取 18 种成功返回／分页变体，并执行工具分支回归，覆盖正常画像有／无参考、空结果、定向 detector 分数、实体搜索、成员分页、案件结案／重开和记忆续页。修复仅补齐 read_memory 已实际返回的 conclusion 与 conclusion_sources，不放宽其他字段，也不向运行热路径新增校验。该检查不等于真实全天调查效果验证。

## 2026-12-02主/mini-agent默认容量与恢复边界

新实验主Agent默认256K、mini-agent独立默认128K；统一比例仍在configs/agent.yaml维护，容量可独立覆盖。历史命令中显式指定的128K属于对应实验冻结值，不随默认值变化。

检查点合同6.0使用完整主调用边界：实际工具结果、记忆事务、查询历史和decision_end全部完成后写入主检查点，同时保存mini-agent同次状态。advance_time先提交pending_advance，再开放新窗并另存win检查点；恢复不重做已提交的同窗工具或筛选。显式resume可继续已保存的policy_error/tool_error，保留原调用次数和成本；其他终止原因不被自动抹掉。旧检查点使用对应历史源码，不能混入新合同。

本地实际调用及中断恢复回归已通过；模型响应和外部检测器数据源为本地替身，未修改服务器或运行真实GPU/完整RL实验。

## 三卡双实验与共享mini-agent

2026-12-02。以下为新实验操作说明；保留26112802的冻结检测器，不重跑数据准备或训练。模型分片数、显存比例、并发容量及共享端点在prepare时冻结；物理GPU由check-model/run/serve-model的命令行明确指定。这里只接入现有vLLM，不新增Agent循环或训练框架。

| 设备 | 模型与职责 | 服务设置 |
|---|---|---|
| GPU 4 | 27B主Agent，256K | TP=1，显存比例0.95，最多1条序列 |
| GPU 5、6 | 35B-A3B主Agent，256K | TP=2，每卡显存比例0.60，最多1条序列 |
| GPU 5 | 共享4B mini-agent，128K | TP=1，显存比例0.30，最多2条序列 |
| GPU 6 | 两个实验各自的四路detector | 复用26112802的权重，各自维护运行状态 |

### 配置合同与边界

- `policy.vllm.tensor_parallel_size`通过现有`--set`配置，真正传给vLLM；`--llm-gpu 5 6`指定有序物理卡。自管mini-agent同理使用`--mini-agent-gpu`。卡数必须等于TP，且不能超出外层白名单。
- 模型名为`qwen3.5-27b`、`qwen3.5-35b-a3b`和`qwen3.5-4b`，复用`local`公共默认值。路径只在`configs/paths.yaml`维护。
- `mini_agent.policy.vllm.service_url=http://127.0.0.1:8043/v1`表示连接独立服务；客户端不传`--mini-agent-gpu`，不加载第二份4B权重，也不关闭服务。两个客户端独立计数、恢复和保存轨迹。
- `serve-model`读取某个已prepare实验的冻结角色配置，独立持有服务。其日志位于`runtime/services/mini-agent/logs/vllm.log`，不在普通run重置的`runtime/mini-agent`内。
- 端点当前限定本机HTTP服务；启动连接时一次核对服务模型名与容量，不增加逐事件或逐窗口检查。模型权重与服务运行配置由服务启动命令保证，`/models`不是权重内容证明。
- 共享服务允许两个实验并发，不保证每时每刻都有两条请求；每个主Agent仍顺序执行自己的工具链。共享调度和TP可能改变浮点计算与采样结果，不承诺跨并发顺序逐token复现。
- 本地验证不加载Torch/vLLM内核。先前手工服务的显存截图和并发指标只证明那个阶段；没有把它当作修改后完整THEIA调查或detector峰值已通过。

本轮本地执行了10项针对性回归（配置副本、TP命令、设备数量/顺序、外层白名单、共享客户端独立计数、关闭边界、服务身份/容量、独立服务所有权、普通入口与服务入口的CUDA隔离）；另外执行真实prepare预算/覆盖、客户端请求与SSE解析及恢复、CLI参数消费检查，传输与进程使用受控响应。全仓库86个Python文件语法、YAML配置及本节12个Bash代码块语法通过。这些不代表真实vLLM引擎、完整CUDA调查或训练验证。

### 1. 上传当前工作区

先结束自己正在使用这套源码的实验及之前的三个手工测试服务；在对应终端按Ctrl+C，不使用全局pkill。执行本文[每次从本地上传完整src](#1-每次从本地上传完整-src)中的完整上传块，源为当前Mac工作区，目标为宿主机`/data1/lexinLi/APTDetectionAgent/src/`。只同步src，不删除外层环境、模型、缓存、数据或outputs；无需在学校服务器访问GitHub。

### 2. 容器环境与数据盘缓存

在宿主机执行：

```bash
sudo /usr/bin/docker exec -it --user 0 --workdir /workspace lexin_docker /bin/bash
```

进入容器后执行。后面每个新终端及新tmux会话也执行此环境块，不依赖既有tmux服务器继承环境。

```bash
source /workspace/APTDetectionAgent/.venv/bin/activate
cd /workspace/APTDetectionAgent/src
export CUDA_VISIBLE_DEVICES=4,5,6
export XDG_CACHE_HOME=/workspace/APTDetectionAgent/.cache
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$XDG_CACHE_HOME/tmp"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" \
  "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
```

保留现有`.venv`，本次不安装或升级依赖。容器`/workspace`已通过宿主标记确认对应`/data1/lexinLi`，所以缓存与产物均写入宿主数据盘。

### 3. 准备两个全新实验

以下块在Bash中整体执行。两个模型的主预算均为256K，mini-agent均为128K。只引用26112802的detector产物，从第1窗重新调查全部THEIA公开回放窗口，不恢复旧Agent历史。

```bash
(
set -e
COMMON=(
  --datasets_name theia_e3 --prepare_path 26112802
  --mini-agent-model qwen3.5-4b
  --mini-agent-context-window-tokens 131072
  --set context.context_window_tokens=262144
  --set mini_agent.policy.vllm.service_url=http://127.0.0.1:8043/v1
  --set mini_agent.policy.vllm.served_model_name=mini4
  --set mini_agent.policy.vllm.tensor_parallel_size=1
  --set mini_agent.policy.vllm.max_num_seqs=2
  --set mini_agent.policy.vllm.gpu_memory_utilization=0.30
)
bash scripts/run_agent.sh prepare "${COMMON[@]}" \
  --exp_name qwen35_27b_mini4_256k_26120203 --model qwen3.5-27b \
  --set policy.vllm.tensor_parallel_size=1 \
  --set policy.vllm.gpu_memory_utilization=0.95
bash scripts/run_agent.sh prepare "${COMMON[@]}" \
  --exp_name qwen35_35b_mini4_256k_26120203 --model qwen3.5-35b-a3b \
  --set policy.vllm.tensor_parallel_size=2 \
  --set policy.vllm.gpu_memory_utilization=0.60
)
```

准备失败就停在报错处。不要用相同名字覆盖已有不同配置；如果这些新名字已经使用过，两个名字同时换成新的后缀，后续命令同步替换。

### 4. 独立启动共享4B服务

先新建服务会话：

```bash
tmux new -s mini4_shared
```

在该会话执行：

```bash
cd /workspace/APTDetectionAgent/src
bash scripts/run_agent.sh serve-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_mini4_256k_26120203 \
  --role mini-agent --mini-agent-gpu 5
```

`serve-model`、`check-model` 和 `run` 启动的 vLLM 子进程会把标准输出与错误实时打印到启动它的终端，同时追加到对应的 `logs/vllm.log`。共享 4B 的引擎输出显示在其服务会话。

等到`service_ready`后，按Ctrl+b再按d脱离，保持该会话运行。独立日志可在另一个容器终端查看：

```bash
tail -f ../outputs/theia_e3/agent/qwen35_27b_mini4_256k_26120203/runtime/services/mini-agent/logs/vllm.log
```

Ctrl+C只退出tail。共享服务的两个客户端都连接8043端口。

### 5. 启动35B实验

在脱离后的容器终端新建会话，不在旧tmux里嵌套：

```bash
tmux new -s theia35_mini4
```

会话中执行。check-model检查实际工具调用、摘要与mini-agent选择；失败则不启动正式调查。预检会临时加载35B，完成后释放，再由run重新加载；共享4B始终保留。

```bash
(
set -e
cd /workspace/APTDetectionAgent/src
bash scripts/run_agent.sh check-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_35b_mini4_256k_26120203 --llm-gpu 5 6
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_35b_mini4_256k_26120203 \
  --llm-gpu 5 6 --detector-gpu 6
)
```

看到正式run服务就绪、检测器初始化完成后，Ctrl+b再按d脱离。

### 6. 启动27B实验

```bash
tmux new -s theia27_mini4
```

会话中执行：

```bash
(
set -e
cd /workspace/APTDetectionAgent/src
bash scripts/run_agent.sh check-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_mini4_256k_26120203 --llm-gpu 4
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_mini4_256k_26120203 \
  --llm-gpu 4 --detector-gpu 6
)
```

### 7. 监控、恢复和评价

在另一个容器终端执行：

```bash
nvidia-smi -i 4,5,6 --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
curl -fsS http://127.0.0.1:8043/metrics \
  | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total)'
```

detector的运行显存仍需通过这次真实数据实验观察，不能只凭启动预分配确认无OOM。两个Agent的筛选请求可能错峰，mini-agent不一直运行两条请求是正常的。

中断恢复先确保共享服务在线；若服务已停止，重新执行第4步。仅在本次新实验的run命令末尾添加`--resume`，不要重新prepare或修改冻结模型、TP、服务设置和预算。选卡可显式重新指定，但卡数仍须匹配已冻结TP。

两个实验分别结束后执行：

```bash
bash scripts/eval_agent.sh --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_mini4_256k_26120203
bash scripts/eval_agent.sh --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_35b_mini4_256k_26120203
```

仅在两个实验都不再使用4B时，进入`mini4_shared`会话按Ctrl+C关闭共享服务。


### 独立组件消融

prepare 和 run 支持重复传入 `--ablation`。关闭 mini 筛选使用 `--ablation no_mini_agent`，关闭历史压缩及跨窗摘要使用 `--ablation no_history_compaction`，关闭模型告警复核使用 `--ablation no_alert_review`。新实验应在 prepare 阶段选择并冻结开关。

mini 消融保留原始查询和分页，直接返回工具结果，不初始化筛选模型。压缩消融保留追加消息历史直到容量上限，正式笔记、任务和告警复核继续工作。复核消融跳过模型复核，严格参数、来源与原子事务继续执行。可组合三个开关；修改消融配置须建立新实验。关闭 mini 时省略 `--mini-agent-gpu`。

## 2026-12-07 本地验证范围

已验证真实 DuckDB 查询与实际 `DatasetAdapter.iter_scan` 的 UUID 集合一致，覆盖源日开边界、日期空档、关系白名单、缺失另一端映射、自环及重复活动；验证共享准备的缺失生成、已有文件复用、`--universe-only` 跳过正常导出／构图。真实 detector 仅评价模块读取保存评分并生成指标，原评分分片、输入引用、窗口、资源与已有权重按字节保留；模型装载、推理及清理入口设为禁止调用。三条系统评价链使用同一公共读取接口。

合成数据上完成 ProvFusion 特征化、双 GMAE 与因果训练、完整正常验证校准、冻结推理、快照恢复、空窗及注册闭环；路径／地址夹具无句子边界，测试以 `preserve_line=True` 跳过本机缺失的 Punkt 句子模型，未更改业务分词代码。另对分块 KNN 与全距离结果、七路投票形状及反向传播做了独立检查。

ProvAgent 的真实小图训练、OCR-APT 的保存评分读取及其各自 streaming/offline 调查和独立评价通过；ProvSeek 使用真实 smolagents 1.6.0，完成 CTI 开／关与 streaming/offline 四组受控调用闭环。LLM、嵌入 API 和测试数据适配器使用夹具，不代表外部模型质量、CTI 服务连通或真实数据检测效果。baseline 训练 CLI 验证权重发布到共享准备目录，并拒绝旧独立训练 `--exp_name`。各修改入口帮助、Shell 语法与 Python 语法检查通过。

验证使用本机既有临时依赖及 Python 3.10／Torch 2.3 CPU 环境，另用 Python 3.13／Torch 2.11／DuckDB 2.0.1 验证批量查询与模型运算；不是服务器固定环境的等价运行。未修改外层 `.venv`、服务器环境或服务器代码，未在真实数据上重做训练或推理。新增回归夹具留在临时目录，没有加入发布源码。

本轮调查回归同时覆盖重复消息交付、原始生成参数与解析后参数、复核建议的工具合同、当前线索与历史假设的延续。官方依据采用 vLLM v0.19.1 的 qwen3xml_tool_parser.extract_tool_calls_streaming 与 ChatCompletionRequest.return_token_ids；返回的生成 token 保存到轨迹供回放，完整调用恢复的后续变更见下文“保留 thinking 的完整调用恢复”。Qwen-Agent FnCallAgent._run 沿用原生工具循环、完整工具声明与结果追加。Anthropic Writing effective tools for agents 强调职责说明、有效返回和可执行错误；本项目复用已有注册表描述与 schema 约束复核 next_action，保留原调查循环。
官方来源 https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/tool_parsers/qwen3xml_tool_parser.py 、https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/entrypoints/openai/chat_completion/protocol.py 、https://github.com/QwenLM/Qwen-Agent/blob/main/qwen_agent/agents/fncall_agent.py 、https://www.anthropic.com/research/writing-tools-for-agents 。

此前本地 vLLM 调查使用 v0.19.1 required 路径。该路径在 XML 模板之外添加 JSON 工具语法约束，新实现统一为原生 XML + auto，详见下文；mini/reviewer 继续使用独立 JSON schema 响应路径。历史产物的 required 行为保留在冻结源码，不以当前适配重写历史实验。

复核交付目录按原查询共享范围和回读参数，保留全部记录身份；不为压缩目录删原始证据。复核输出投影在副本上收紧记录身份，原注册表不被修改。独立回放中，required 对已进入最终输出区的参数有效；模型在思考区结束且未提交调用时仍可能返回 no_tool_call，继续作为未执行反馈处理，不能宣称格式错误已经归零。单次正反例放行结果不能替代整轮检测评价。

### 调查采样与复现

新实验思考模式使用 temperature=0.6，非思考模式使用 temperature=0；两者均使用 top_p=0.95；Qwen 系列使用 top_k=20，其他模型不配置 top_k。思考开关独立控制。所有本地 vLLM 请求使用 experiment.yaml 的固定 seed=42，请求序号仅用于追踪，不参与种子计算。支持 seed 的 API 复用同一固定值，不支持的供应商按接口能力省略。历史实验继续使用冻结配置。固定 seed 不能消除在线组批与浮点计算差异。

### 保留 thinking 的原生调用与完整恢复

2026-12-08。本地 Qwen 主调查统一采用 XML 模板与 `tool_choice=auto`，不再添加 required 的 JSON 数组生成约束，保留 thinking、采样及统一预算。`models.messages` 维护固定消息、工具视图及统一调用对象；`models.templates` 维护 Qwen 历史转换和 tokenizer 编码；`models.providers` 维护供应商请求与 SSE；`models.qwen` 维护官方解析器适配。API 与本地计数复用相同工具投影；Qwen HTTP 消息先作与计数完全相同的历史转换，云 API 的思考格式仍由供应商及其模板处理。

新服务命令通过 `--tool-parser-plugin` 和 `--reasoning-parser-plugin` 加载 `models/vllm_plugin.py`，分别选用 `apt_qwen3_coder` 与 `apt_qwen3`。插件继承 [vLLM v0.19.1 Qwen3CoderToolParser](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/tool_parsers/qwen3coder_tool_parser.py)，回移 [v0.20.1 Qwen3ReasoningParser](https://github.com/vllm-project/vllm/blob/v0.20.1/vllm/reasoning/qwen3_reasoning_parser.py) 的 `<tool_call>` 隐式思考边界。官方 [api_server.setup_server/run_server_worker](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/entrypoints/openai/api_server.py) 在参数校验及服务初始化前导入插件。原解析器名称不被覆盖。

参数类型视图复用 `tool_parameter_schema`，按 schema 对象身份缓存。字符串保留原文；结构、数字、布尔等类型仅作 JSON 解码，失败保留原值交既有 Validator。未知字段、错误包装、坏 JSON、缺字段和空值不自动修补。多个 schema 分支具有同一 operation 时，错误反馈只在匹配 operation 的分支中复用现有校验错误选取参数形式，避免误提示其他 operation；不新增校验或改变放行规则。

客户端在正常结束且没有原生调用时，还能从正文或思考区恢复唯一、完整且位于末尾的 XML 调用，不重新生成。长度耗尽、损坏结构、重复参数、多调用与纯思考保留错误。恢复后的提议继续进入原 Validator、环境拒绝、记忆查询记录及下一轮 tool 回执，ID 与调用匹配；有结构不等于引用、证据或执行通过。`raw_response` 和采样 token 不重写，规范化结果保存在 `native_message`。system 不加入重复 XML 协议示例，已删除要求思考中不写完整协议的句子。

用量沿用供应商 prompt/completion/cache 数量。本地有真实生成 ID 时按显式 `</think>` 或隐式 `<tool_call>` 分段：显式闭合标记归思考，工具起始标记及后续 EOS 归回答；无 ID 且供应商未报告阶段数量时留空。资源汇总累计 thinking/final token 与分段耗时，遇到未知值继续保留未知。流式 TTFT 从 HTTP 发出前计时，空 role 与 usage 尾包不算生成；阶段时间以客户端到达时刻计量，不是 GPU 内核耗时。主循环的 policy、decision、context、tool 计时边界不变。

本轮从归档的 268 份 r09 响应中选 14 份经典样本，结果为原生调用保留 2、恢复后 schema 候选 5、INVALID_ARGUMENT 5、UNAVAILABLE 1、FORMAT_ERROR 1。14 份实际消息经 vLLM 文本消息消费函数与官方 tokenizer 渲染，与本地 ContextBuilder 计数逐 token 一致；原采样 ID 数量与供应商 completion 用量一致。11 份 XML 样本的官方完整提取与七 token 合成分片状态机参数一致；另测显式/隐式边界、缓存与未知用量、角色空包、纯思考、断流和服务错误。历史未保存原始 SSE，合成流用于解析及计时逻辑回归，不能还原历史网络耗时。

随后以服务器实际环境为准复核：Python 3.11.18、vLLM 0.19.1、Transformers 5.20.2、tokenizers 0.23.3、Torch 2.10.0+cu128、Pydantic 2.14.3、jsonschema 4.26.0、XGrammar 0.2.9；实际驱动 550.90.12，设备为 A800-SXM4-80GB。经明确授权，仅在独立进程内存加载本地代码，使用服务器现有 `.venv`、真实官方协议类/解析器及原始 trace；14 份决定、原始响应与 token 用量检查通过，11 份 XML 的真实官方流式解析通过，7 份拒绝反馈及 6 项确定时钟检查通过。4 份选中请求（含长历史）经现有服务 `/tokenize` 返回的 token ID 与本地模板完全一致。

服务器复核发现并修复了本地替身检查未覆盖的 HTTP 输入类型边界：`function.arguments` 在线路上必须是 JSON 字符串，Transformers 模板需要对象。`tool_argument_messages` 统一维护两个表示；Qwen HTTP 与计数共用思考转换，HTTP 选择字符串参数，计数选择对象参数，云 HTTP 也只作参数字符串转换而不注入 Qwen 思考标签。修正前两份带调用历史的 `/tokenize` 请求返回 400，修正后上述 4 份均通过，不能将之前的局部模板比对当作完整服务输入验证。

没有启动 GPU 服务或执行新的真实模型推理，也没有修改服务器。外部已运行服务不会因本地配置更新而加载插件，`/v1/models` 就绪检查只证明模型名和容量；现有 backend_version 来自协调进程安装包，不是外部服务版本证明。后续获准部署时仍需核对服务版本、插件启动参数和实际生成。ms-swift、SFT/RL 本轮暂缓，不宣称训练链路已对齐或通过验证。

### 第八窗需求约束与来源续页

2026-12-08。本地生成适配对业务 `pattern=\S` 字符串移除生成端 pattern/minLength；接收端继续使用原合同校验非空白。依据为 [XGrammar v0.2.9 的 GenerateString](https://github.com/mlc-ai/xgrammar/blob/v0.2.9/cpp/json_schema_converter.cc) 与 [vLLM v0.19.1 required 工具 schema 转换](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/tool_parsers/utils.py)。不改服务版本、采样、预算或业务阈值。长句、中文、引号、反斜杠和换行使用真实 XGrammar v0.2.9 CPU 编译器验证；空白仍由业务合同拒绝。

已完成的同参同页筛选返回 `RESULT_REUSED`，不交付重复正文、不调用 mini、不替 Agent 翻页。顶层反馈、工具说明与系统提示区分来源续页和原文回读；摘要提示要求保留完整工具名及参数对象。重复活动统计复用现有 process_overview、process_activity、flow_distribution 与成员读取，不新增事件聚合、逐记录检查或阈值。响应设计参考 [Anthropic Writing effective tools for agents](https://www.anthropic.com/research/writing-tools-for-agents) 中关于有效返回、token 效率和可执行反馈的说明，保留现有 Agent 循环。

本地用 r09 第八窗冻结产物和真实 Theia Parquet 验证动作解析、环境 step、源页游标、原文回读、空选择及中断续处理。已产出第一页 1–340 后，从 Q000083:340 连续取得 341–620、621–900、901–1170、1171–1310；事件 ID 与完整查询逐项一致，整体无重复、无遗漏，末页无续页。同页重复仅返回原定位及原覆盖，不调用筛选模型。已有目录在完整原表上统计 LOCAL 通信为 1124 次。

以上分页用例的 mini 选择和 token 计数使用明确标记的测试替身，因此这些页大小不代表真实 mini 模板容量或筛选质量。夹具先保留原始首次可见性，再批量冻结目标实体该窗全部原始行以加速重复读取；目录历史查询恢复完整原表。验证运行于本机已有临时 Python 3.13／DuckDB 2.0.1 依赖，没有修改项目 .venv。真实 35B 调用与离线执行分开记录：独立游标对照能生成正确 page_token-only 动作；带原完整历史及旧摘要的回放仍未正确续页。使用原第 17 调用的完整压缩输入、冻结生成参数和新增的续页保留规则实际生成新摘要，替换第 18 调用的历史摘要后再回放，仍重发初始 timeline 和单字符 D，没有提交来源续页。不能据离线分页或独立对照宣称第八窗循环已修复，也不能把整个问题归因于摘要丢失。服务器源码、配置和原实验均未变更。

### 调查处置回归

2026-12-08 r10第9–10窗漏报后的本地修正：切窗处置候选保留所有本轮发生变化的开放案件，不再因已有active告警或ready/waiting任务而豁免。沿用一次批量复核、原有共享预算及重试配置；因此原先跳过的切窗会增加处置模型调用，无变化案件不重复调用。复核可提出实际合同支持的query_detector来源续页，仍只执行指定有界动作，不强制遍历全部候选。

账本以reviewed_delivery_counts记录每案上次通过处置时的查询交付前缀（同一调用的新片段追加交付，复核按查询去重展开）；后续复核展开新增交付，并保留案件、笔记、任务、义务与已审告警引用的历史原文。拒绝不移动前缀，前缀随现有Memory快照恢复。摘要scope中的coverage_window和query_coverage由账本投影，单独保留当前窗至摘要批次末端的动作、页及筛选进度，经save_summary和history_view进入后续模型请求；不把返回或选中候选当作逐实体调查，也不把当前窗元数据当作全历史覆盖。没有新增节点、事件扫描或全量候选检查。

主调查、处置复核和交接要求将样本结论限定于实际实体与查询范围，针对有实质影响的落地执行线索利用已有写入者、执行者和后续活动查询。跨detector比较需先说明分数定义、方向、尺度及校准的可比依据；允许有依据的比较，不以不具可比性的数值大小判为更良性。提示词是模型判断约束，不保证真实模型不再误判。

本次验证：96项离线检查通过（原有57项加39项针对本次变更的检查），报告`/tmp/apt_r10_focused_regression_report.json`。r10已归档的9–10窗实际交付经正式Memory.record_display、处置上下文、动作解析与环境合同验证，覆盖已有告警和等待任务的空推进、profile执行原文、有界补查阻断、原来源续页、同调用后续片段、已审前缀恢复、历史引用及结构化交接进入实际消息和训练适配。独立裁决使用明确的测试替身；不代表真实35B生成结果或检测率改善。118个Python文件的语法检查及git diff --check通过。使用已有`.venv-core`，未修改依赖、服务器或运行中的实验；工作区同时存在的摘要触发改动保留。

实现基础继续沿用[OpenAI Agents SDK 965a50b0工具执行链](https://github.com/openai/openai-agents-python/blob/965a50b0a0889c6e8907001a5dff6b0bb68aa167/src/agents/run_internal/tool_execution.py)的执行前拦截、拒绝反馈与后续执行顺序；对照[LangGraph 0.6.7 chat_agent_executor.py](https://github.com/langchain-ai/langgraph/blob/0.6.7/libs/prebuilt/langgraph/prebuilt/chat_agent_executor.py)的should_continue/post_model_hook_router结束路由，以及[Anthropic 2025-09-29上下文工程报告](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)的Compaction/Structured note-taking章节。APT覆盖账本与有界义务是本项目领域适配；本轮未迁移框架、改变调查工具协议或采样预算，SFT/RL继续消费实际模型请求及既有独立处置span，不新增主调查监督目标。

处置复核复用主模型输入/输出预算、alert_review.enabled/retry_limit，不新增阻断次数、阈值或比例。no_alert_review 关闭该审查；mini、历史压缩及任务/笔记消融不因该模块被强制打开。独立 case_disposition span保存完整复核输入、输出及全部生成尝试，资源统计单列其请求次数、用量和耗时；decision_end 的 case_disposition_seconds 与 alert_review_seconds 分开。

回归覆盖空切窗、嵌套更新后的审查、拒绝回滚、无task义务、重复裁决缓存、指定页/mini完成、未决延期/重开、JSON快照、增量remove、结构化模型适配及真实历史trace的路由/交付重放。离线回归不证明在线模型会改善检测率，必须另做新实验评估；本轮没有操作服务器。

2026-12-08 本地验证记录：57项离线状态/合同/存储/适配检查通过，报告 `/tmp/apt_disposition_regression_report.json`；r08窗口9/10实际动作的路由核对位于 `/tmp/apt_disposition_trace_routing.json`，不代表新模型输出或检测率提升。执行环境为已有 `.venv-core`（Python 3.13）；默认 `.venv`（Python 3.9.6）在原有 `environment/tools/interface.py` 的 TypedDict 联合类型注解处即导入失败，`.venv-dev`（Python 3.12）缺少 duckdb，均未修改。完整源码编译和 git diff --check 通过，未启动服务器或真实模型实验。

### 2026-12-08 上下文压缩回归

本地修正普通正文保留5次、窗内摘要后保护1次（用户确认），旧成功工具正文改为可回读目录，完全一致的EV/ANOM正文只保留一份，不删除原生调用或原始交付。软触发只使用最终实际输入，无新历史不重压旧摘要，同一步硬压缩后不再追加软压缩；首次装页在真实计数后满足既有input_fill_ratio。事务预演复制queries容器不再使不可变历史缓存反复失效。

验证：32项上下文工程检查、96项现有调查回归通过；使用下载到指定development目录的35B tokenizer与官方模板，对35B 177次、9B 101次冻结请求全部精确复现原始token数。只改变历史投影，最新消息及原生调用配对不变：35B最大单请求减少57,450 token，9B最大减少76,659 token。35B快照共有30次摘要，其中18次跨窗交接、12次窗内压力触发，7组只隔一次决策。真实大页隔离分页回归保留原候选和续页定位。

产物位于 `/Users/llliiix/Library/Mobile Documents/com~apple~CloudDocs/科研/APT-Agent/development/context-compaction-20261208/`，包括 replay-summary.json、replay-35b.json、replay-9b.json、real-page-fit.json 和 context-regression.json。固定请求回放不能证明新实验的压缩次数或检测率，需另行在线运行验证。本轮只读服务器并在本地修改源码，未上传、重启实验或修改环境。

### 2026-12-08 提示词精简与三模型新调查

本轮仅精简提示词、工具及字段说明，不新增执行校验、判断阈值、工具字段或编排机制。沿用当前消息、事务、告警复核和 disposition 合同。system 明确观察、解释、提交状态的区别；检测器原始分数按各自定义和校准解释，不跨量纲排列恶意程度；未知保持未决，良性与恶意解释均需适合已观测序列。问题描述具体到对象、时间、未决区别和可取得的观察，note 随同一发现的证据变化修订。

告警与 disposition reviewer 审查提交理由及覆盖是否充分，不替调查者形成最终节点预测或案件标签；保留原 allow/needs_evidence、assessment、issues、corrections、followups 和 obligations 输出消费语义。摘要保留来源范围、反证、修订原因、真实执行/提交状态、完整续页动作和未决问题；不把候选交付改写为逐实体调查。参考 DeepSeek 历史第9窗记录的通用结构：明确覆盖和时序、区分参与作用、列明未观察环节，并随新证据更新；不复制其实验实体、指标、结论或标签进入提示词。

官方依据：[Anthropic Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) 的 The anatomy of effective context／Compaction，要求简明职责、恰当抽象层次和高信息密度上下文，避免不断堆积特例；[Writing effective tools for agents](https://www.anthropic.com/research/writing-tools-for-agents) 的工具描述与有效返回机制；[OpenAI A practical guide to building agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/) 的 Configuring instructions，强调明确动作、依据已有流程及处理缺失信息。本项目复用其指导结构，不引入框架或复制示例业务。

以本轮开始时的工作区为基线，system 英文词数1966→883、alert_review 1526→674、history_compaction 901→543、case_disposition 759→477；词数不是实际模板token。现有工作区包含已进行的覆盖账本与 disposition 改动，全部保留并随本轮提交；本轮不将历史冻结版本的行为直接当作最新源码效果。
