# 开发与实验流程

更新日期：2026-11-29。以下命令对应当前实现；历史日志保留在本地 `archive/`，不作为当前操作流程或实验结论。

## 准备输入与共享产物

在发布源码目录 `src/` 执行。先在外层激活现有环境，再进入源码目录；脚本也会自行定位 `src/`。配置实际数据路径和来源，使用现有 `dataset_public.json`、`labels-manifest.json` 与标签 CSV；不重新生成元数据。正常训练和验证日期由公开元数据提供。

```bash
bash scripts/data_process.sh --datasets_name theia_e3 --exp_name 26112802
```

此阶段只使用 CPU，发布 `artifacts/shared/events/` 和 `artifacts/shared/graphs/graph.sqlite`。重复执行复用已发布产物。`results/shared/resources.json` 保存该入口首次调用的实际用量；若调用时产物已存在，记录的是复用开销，后续调用不覆盖它。

## 按方法训练

```bash
bash scripts/run_detectors.sh \
  --datasets_name theia_e3 --detector_name velox --gpu 6 --exp_name 26112802
```

数据集、方法、GPU 和实验名必填；方法为 `velox`、`orthrus`、`nodlink` 或 `ocr_apt`。同一次调用内部顺序处理指定数据集，不创建训练进程池。`--gpu 6` 使用服务器编号 6；脚本不把它映射为 0。CPU 和词向量线程分别由 `configs/execution.yaml` 配置。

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
bash scripts/run_agent.sh run --datasets_name theia_e3 --prepare_path 26112802 --exp_name 26112802
bash scripts/eval_agent.sh --datasets_name theia_e3 --prepare_path 26112802 --exp_name 26112802
```

共享图和 detector 继续保存在 `outputs/<datasets_name>/<prepare_path>/`；调查结果独立写入 `outputs/<datasets_name>/agent/<exp_name>/`。`prepare_path` 是必填准备目录名，不是绝对路径。

学校服务器默认：`run_agent.sh` 清除 GPU 可见性映射，`configs/execution.yaml` 的 `detector_inference.devices` 使用原始编号 GPU 6。prepare 从该配置读取本次推理资源，不沿用旧部署中的设备设置。GLM 分词器默认从 `@model_root/llm-models/glm-5.3-tokenizer` 加载，需事先上传，API 密钥仍通过 `ZHIPU_API_KEY` 提供。这些默认值用于新 prepare；已保存调查配置不会随源码更新自动改写。新建实时推理实验可通过 `prepare --detector-gpu 5 --detector-python /workspace/APTDetectionAgent/.venv/bin/python` 覆盖本次全部原生检测器的设备和解释器，参数进入保存的后端描述及 execution_profile 哈希，不修改共享配置；四路并发数量仍由 execution.yaml 的 workers 控制。复用已缓存线索的分支不启动检测器，因此拒绝这两个参数。

先完成本次配置启用的 detector。`prepare` 只准备 Agent 任务，`run` 才启动调查；模型凭据由对应环境变量提供。Agent 的 detector 推理并发和设备独立读取 `detector_inference`，不会随某个训练命令的 GPU 参数改变。

## 分支调查与同一运行恢复

```bash
# 第 10 窗开始前的检查点，连续跑 1 窗，即只调查第 10 窗。
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name branch_win10 --model glm-5.3 \
  --source-run ../outputs/theia_e3/agent/source_run --from-window 10 --window-count 1
bash scripts/run_agent.sh run --datasets_name theia_e3 --prepare_path 26112802 --exp_name branch_win10
# 同一分支中断后恢复：
bash scripts/run_agent.sh run --datasets_name theia_e3 --prepare_path 26112802 --exp_name branch_win10 --resume
```

新分支必须使用独立实验名，并保留引用的源检查点和 detector 缓存。只复用线索、从空调查开始时，使用 `--reuse-detectors-from` 替代 `--source-run`。轨迹、检查点和 SFT 关系见 [学习流程](sft-rl.md)。

## 产物与发布

配置正文只在 `results/<method>/config.yaml` 保存；部署清单引用该文件。四种方法的 `fit.json` 保存训练划分、选模规则和选定轮次，`resources.json` 保存实际统计。检测器任务记录开始时间，不使用 SHA 任务编号，也不保存 Git commit、源码清单或特征摘要审计。

交互终端原位刷新进度，后台按配置间隔记录。共享导出区分数据集、划分和日期；训练区分方法、类型和 epoch。启动或小样本链路验证不等于真实全流效果已验证。

本地代码、说明和脚本统一提交 `main`；当前 `docs/` 随代码发布，历史 `docs/archive/` 忽略。服务器业务源码应在启动前同步，不对正在运行的任务热改。

训练原位显示当前 epoch 的 batch 进度和最近 batch loss，不逐轮保留结束摘要。正常校准单独显示进度，完成后报告实际阈值、来源和规则。没有已知总数的迭代器只报已处理数量与耗时，不显示 `0%`、`?` 或虚假的剩余时间。

独立测试可在四个 tmux 中分别执行同一脚本，将 `--detector_name` 依次设为 `velox`、`orthrus`、`nodlink`、`ocr_apt`；每条命令均显式提供 `--gpu 6`。无需四份配置文件。每个进程只装载指定方法，测试协调开销写入该方法的 `resources.json`，不覆盖其他方法；Agent 的四路并发配置不变。

## 模型配置、重试与统一消息

`configs/agent.yaml` 只管理模型无关的调查配置，`configs/models.yaml` 管理模型接入和容量元数据。prepare 可用 `--models-config` 选择模型注册表；轨迹 generate、batch 使用同一注册表。运行统一预算仍是 Agent 配置中的 32768 总容量、23552 输入、8192 输出和 1024 余量，不被模型宣称容量放大。

API 每次请求等待 60 秒，首次失败后最多额外重试 10 次，退避从 5 秒按倍率 2 增长、最多 30 秒；参数只在 `defaults.api` 维护。重试属于同一次模型调用，不执行工具、不增加调查 step；成功响应保留原始结果和解析对象，失败尝试记录在响应元数据中。认证、权限、参数和额度耗尽不重试。终端打印错误正文、业务码、请求标识及重试进度；详情仍保存到轨迹。

调查消息固定为 system 协议加 user 上下文，字段按 role、content 排列。`agent/model_adapter.py` 统一官方聊天模板调用、API 请求参数、响应解析及训练 assistant 消息转换：Context 复用 chat_messages，API 与本地策略复用请求转换、模板调用及解析，SFT 导出与 ms-swift rollout 共用 training_messages。供应商的 reasoning_content 保持原名，训练转换保留思考和正式回答边界。每次实际输入完整保存；原始卡片和展示视图保持现有内存复用方式，不为文件去重引入热路径重读。没有记忆操作时不调用或记录空事务，工具限额从冻结运行配置读取。模块重命名后，所有调用方和文档使用同一个文件名，不保留旧名转发文件。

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

`src/configs/paths.yaml` 的 `root: ..` 指向外层运行根目录，`data.metadata: src/data/metadata` 指向随源码发布的元数据；解释器、数据集和 outputs 按同一 root 解析。model_root 仍按运行根目录解析，保留原模型目录关系。只在这里维护路径，本地与服务器均按相对布局工作，无需各自保存一份默认配置。脚本的默认环境是 `src/` 上一级的 `.venv`，`PYTHON` 仍可显式指定解释器。

在本地仓库根目录完成提交后，只打包发布目录：

```bash
git archive --format=tar HEAD:src > /tmp/APTDetectionAgent-src.tar
scp /tmp/APTDetectionAgent-src.tar \
  yuxin-lexin@182.44.36.83:/data1/lexinLi/APTDetectionAgent/APTDetectionAgent-src.tar
```

归档只包含已提交内容；提交前的修改不会自动进入归档。上传不会执行安装、改动环境或删除实验。随后在服务器宿主机执行；暂存目录只用来解包本次源码，正式删除范围明确限定为 `src/`：

```bash
DEPLOY_ROOT=/data1/lexinLi/APTDetectionAgent
STAGED_CODE=$(mktemp -d)
tar -xf "$DEPLOY_ROOT/APTDetectionAgent-src.tar" -C "$STAGED_CODE"
mkdir -p "$DEPLOY_ROOT/src"

# 预览新增、修改和删除，确认目标仅为 src。
rsync -aniI --delete "$STAGED_CODE/" "$DEPLOY_ROOT/src/"

# 确认预览后同步完整源码及配置，清除其中的旧文件名。
rsync -aiI --delete "$STAGED_CODE/" "$DEPLOY_ROOT/src/"
```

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

以下流程统一使用 `.venv`。2026-11-30 只读核对的服务器信息及兼容边界见 [sft-rl.md](sft-rl.md#统一配置与命名)。本节是待执行命令，不表示服务器已经迁移或通过 GPU/模型测试。依赖采用已固定的组合，不执行不受约束的 latest 升级；Torch 2.10.0 来自当前 vLLM 0.19.1 的依赖要求。现有 550 驱动满足 CUDA 12.x 小版本兼容最低要求，但实际 PTX/JIT 路径必须通过下述测试；若失败，停止并让管理员处理驱动，不修改共享驱动或全局 CUDA。

### 1. 每次从本地上传完整 src

在 Mac 的本地终端执行。先提交希望发布的修改；归档使用当前本地已提交的 HEAD，不会自动包含未提交内容，也不依赖服务器有 Git 仓库。更新前结束自己正在使用此源码或 `.venv` 的实验。

```bash
(
set -euo pipefail
cd /Users/llliiix/APTDetectionAgent
ARCHIVE=$(mktemp /tmp/APTDetectionAgent-src.XXXXXX)
git archive --format=tar HEAD:src > "$ARCHIVE"
scp "$ARCHIVE" yuxin-lexin@182.44.36.83:/data1/lexinLi/APTDetectionAgent/APTDetectionAgent-src.tar
ssh yuxin-lexin@182.44.36.83 'bash -se' <<'REMOTE'
DEPLOY_ROOT=/data1/lexinLi/APTDetectionAgent
STAGED_CODE=$(mktemp -d)
tar -xf "$DEPLOY_ROOT/APTDetectionAgent-src.tar" -C "$STAGED_CODE"
mkdir -p "$DEPLOY_ROOT/src"
rsync -aiI --delete "$STAGED_CODE/" "$DEPLOY_ROOT/src/"
rm -r -- "$STAGED_CODE"
REMOTE
rm -- "$ARCHIVE"
)
```

只在 `src/` 删除旧文件和替换配置。外层 `.venv`、`.env`、`.cache`、数据和 outputs 都不被同步删除。若宿主机返回 src 权限不足，先处理本项目目录的写权限，不扩大删除范围或更改别人的目录。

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

### 3. 在项目中解包 CUDA 12.8 编译组件

系统 nvcc 12.1 保持原位。以下从 NVIDIA 官方固定版本清单下载构建扩展所需的编译器、头文件及数学库组件，只解包到项目 `.cuda-12.8`，不安装驱动、不调用 apt、不改 `/usr/local/cuda`。这不是第二个 Python 环境。

```bash
cd /workspace/APTDetectionAgent
.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

root = Path.cwd()
base = 'https://developer.download.nvidia.com/compute/cuda/redist/'
with urllib.request.urlopen(base + 'redistrib_12.8.1.json', timeout=60) as response:
    manifest = json.load(response)
cache = root / '.cache/cuda-12.8-downloads'
toolkit = root / '.cuda-12.8'
cache.mkdir(parents=True, exist_ok=True)
toolkit.mkdir(exist_ok=True)
for name in ('cuda_nvcc', 'cuda_cudart', 'cuda_cccl', 'cuda_nvrtc', 'cuda_cuobjdump', 'cuda_cupti', 'cuda_profiler_api', 'libcublas', 'libcusparse', 'libcusolver', 'libcurand', 'libcufft', 'libnvjitlink'):
    item = manifest[name]['linux-x86_64']
    archive = cache / Path(item['relative_path']).name
    subprocess.run(['curl', '-fL', '--retry', '10', '--connect-timeout', '30', '-o', str(archive), base + item['relative_path']], check=True)
    assert hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest() == item['sha256'], archive
    subprocess.run(['tar', '-xJf', str(archive), '--strip-components=1', '-C', str(toolkit)], check=True)
    print('已解包', name, manifest[name]['version'])
PY

# 只更新本项目 .env 的工具链配置，保留原 Key 和其他内容；不会打印文件内容。
.venv/bin/python - <<'PY'
from pathlib import Path

path = Path('.env')
text = path.read_text() if path.exists() else ''
begin = '# BEGIN APT PROJECT CUDA\n'
end = '# END APT PROJECT CUDA\n'
if begin in text:
    head, remainder = text.split(begin, 1)
    _, tail = remainder.split(end, 1)
    text = head + tail
block = '''# BEGIN APT PROJECT CUDA
CUDA_HOME="$VIRTUAL_ENV/../.cuda-12.8"
PATH="$CUDA_HOME/bin:$PATH"
TORCH_CUDA_ARCH_LIST="8.0"
XDG_CACHE_HOME="$VIRTUAL_ENV/../.cache"
PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
HF_HOME="$XDG_CACHE_HOME/huggingface"
TORCH_HOME="$XDG_CACHE_HOME/torch"
TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
# END APT PROJECT CUDA
'''
path.write_text(text.rstrip('\n') + '\n' + block)
path.chmod(0o600)
PY
mkdir -p .cache/{pip,huggingface,torch,triton,torchinductor,cuda}
source .venv/bin/activate
nvcc --version
```

这里的 SHA256 是安装时按官方清单核对下载包，不进入 Agent、训练或检测器热路径。`TORCH_CUDA_ARCH_LIST=8.0` 对应本机 A800，只影响本项目扩展构建，不缩减可见 GPU。现有 activate 已确认会读取项目 `.env`，因此后续每次激活都会设置工具链；下载、编译及 CUDA 缓存也限定在本项目 `.cache`。

### 4. 安装统一依赖

先安装 Torch 和构建工具，再安装需编译的扩展；直接将旧 pt28 扩展留下会导致 ABI 不匹配。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
cd src
python -m pip install --upgrade pip wheel packaging ninja 'setuptools>=77.0.3,<81' 'cmake>=3.26.1'
TORCH_REQUIREMENT=$(python -c 'from pathlib import Path; print(next(line for line in Path("requirements.txt").read_text().splitlines() if line.startswith("torch==")))')
python -m pip install "$TORCH_REQUIREMENT" --index-url https://download.pytorch.org/whl/cu128
python -m pip uninstall -y torch-scatter torch-sparse
python -m pip install --no-cache-dir --only-binary=:all: --no-deps \
  torch-scatter==2.1.2 torch-sparse==0.6.18 \
  --no-index --find-links 'https://data.pyg.org/whl/torch-2.10.0+cu128.html'
export MAX_JOBS=8
python -m pip install --no-build-isolation -r requirements-learning.txt
python -m pip check
)
```

若缺少 C++ 编译器、Python 开发头文件、构建失败或依赖冲突，本步骤将退出；不要继续启动实验，也不要用 `--no-deps` 强行安装整套依赖。若只有 nostril GitHub 下载失败，可按 README 中固定源码归档的方式处理；不要更改依赖版本来绕过问题。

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

for name in ('torch', 'torch-geometric', 'torch-scatter', 'torch-sparse', 'numpy', 'gensim', 'transformers', 'ms-swift', 'vllm'):
    print(name, version(name))
for gpu in (4, 5, 6):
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
print('包导入和基础 CUDA 扩展检查通过；尚不代表完整训练已验证。')
PY
)
```

### 6. RL 后端短生成检查

只在这一个进程中把物理 GPU 4 映射为可见设备 0；进程退出释放显存。它检查 vLLM 的真实模型加载、编译/生成路径，不运行 SFT/RL 优化步骤，不替代完整训练验证。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
cd src
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 python - <<'PY'
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from apt_detection_agent.agent.model_adapter import render_chat, template_options

model = '/workspace/llm-models/Qwen3.5-9B'
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
prompt = render_chat(tokenizer, [{'role': 'user', 'content': '请直接回答：连接正常。'}], template_options({}, False), tokenize=False)
llm = LLM(model=model, dtype='bfloat16', max_model_len=32768, gpu_memory_utilization=0.5, max_num_seqs=1, limit_mm_per_prompt={'image': 0, 'video': 0})
result = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=64))
assert result[0].outputs[0].text.strip(), 'vLLM 返回空结果'
print('vLLM 实际生成通过：', result[0].outputs[0].text)
PY
)
```

若出现 `unsupported PTX`、`CUDA driver`、`no kernel image` 等错误，到此停止；将实际错误交给管理员核对驱动升级，不能用系统检查、pip check 或 torch.cuda.is_available() 为真替代此测试。不要在升级驱动前自行替换系统 libcuda 或 glibc。

### 7. tmux 一：GLM-5.3 + 四检测器 GPU 5

以上迁移和 GPU 检查均通过后，在容器中创建会话：

```bash
tmux new-session -s apt_glm53
```

在该 tmux 内粘贴下述完整块。预检使用真实项目 API 客户端及 GLM tokenizer；单次等待 60 秒、最多重试 10 次沿用统一配置。失败后不会执行 prepare/run。不打印 Key。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd src
python - <<'PY'
from apt_detection_agent.agent.experiments import model_settings
from apt_detection_agent.agent.factory import get_model
from apt_detection_agent.agent.model_adapter import chat_messages
from apt_detection_agent.utils.configuration import load_yaml

config = model_settings(load_yaml('configs/agent.yaml'), 'glm-5.3')
policy, builder = get_model(config)
response = policy.act({'messages': chat_messages('只返回一个 JSON 对象。', {'request': '请返回 {"ok": true}'}), 'max_output_tokens': 1024})
assert response.decision == {'ok': True}, response.decision
print('GLM API 与 tokenizer 预检通过；实际模型：', response.raw_response.get('model'))
PY
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm-5-3_test_26113002 --model glm-5.3 \
  --detector-gpu 5 \
  --detector-python /workspace/APTDetectionAgent/.venv/bin/python
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm-5-3_test_26113002
)
```

按 Ctrl-b，再按 d 脱离会话，任务继续运行。

### 8. tmux 二：Qwen3.5-9B GPU 4 + 四检测器 GPU 6

回到容器原终端，创建第二个会话：

```bash
tmux new-session -s apt_qwen35
```

Qwen 路径是容器可见路径；只在该实验的最终配置中覆盖，不改共享 models.yaml。LLM 显式绑定原始编号 `cuda:4`，检测器四个进程显式绑定 `cuda:6`，不设置整个 Agent 的 CUDA_VISIBLE_DEVICES=4。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd src
python - <<'PY'
from apt_detection_agent.agent.experiments import model_settings
from apt_detection_agent.agent.factory import get_model
from apt_detection_agent.agent.model_adapter import chat_messages
from apt_detection_agent.utils.configuration import load_yaml

config = model_settings(load_yaml('configs/agent.yaml'), 'local')
config['policy'].update(base_model_path='/workspace/llm-models/Qwen3.5-9B', device='cuda:4')
policy, builder = get_model(config)
response = policy.act({'messages': chat_messages('只返回一个 JSON 对象。', {'request': '请返回 {"ok": true}'}), 'max_output_tokens': 1024})
assert response.decision == {'ok': True}, response.decision
print('Qwen 真实权重、官方模板与项目 LocalPolicy 生成通过：', policy.model.device)
print('统一上下文预算：', builder.model_context['context_window'])
PY
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen3-5-9b_test_26113002 --model local \
  --detector-gpu 6 \
  --detector-python /workspace/APTDetectionAgent/.venv/bin/python \
  --set policy.base_model_path=/workspace/llm-models/Qwen3.5-9B \
  --set policy.device=cuda:4
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen3-5-9b_test_26113002
)
```

两次实验均采用配置中的四个检测器及 workers=4。准备资源继续读取外层 `outputs/theia_e3/26112802`，新实验分别写入 `outputs/theia_e3/agent/<exp_name>`，不会覆盖旧实验。实验名已存在时使用新的名字，不在旧配置上强行重新 prepare。短生成只能验证短输入路径，完整 32K 调查和 SFT/RL 的显存与训练结果仍须由真实运行确认。

```bash
tmux ls
tmux attach-session -t apt_glm53
# 从会话脱离后再进入另一个。
tmux attach-session -t apt_qwen35
```
