#!/usr/bin/env bash
# 在指定数据盘准备服务器运行环境并检查 CUDA 散射运算。
# Run in tmux on the authorized AutoDL host. All large writes use the data disk.
set -euo pipefail
# 确定源码与数据盘位置，并将大型缓存和临时文件放到数据盘。
DATA_ROOT=${APT_DATA_ROOT:-/root/autodl-tmp}
CODE_ROOT=${APT_CODE_ROOT:-/root/APTDetectionAgent}
mkdir -p "$DATA_ROOT"/{envs,cache/pip,tmp,envs/metadata}
export TMPDIR="$DATA_ROOT/tmp" PIP_CACHE_DIR="$DATA_ROOT/cache/pip" HF_HOME="$DATA_ROOT/cache/huggingface"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
# 复用已有虚拟环境，缺失时创建独立运行环境。
PY="$DATA_ROOT/envs/runtime/bin/python"
if [[ ! -x "$PY" ]]; then
  "${APT_BOOTSTRAP_PYTHON:-/root/miniconda3/bin/python}" -m venv "$DATA_ROOT/envs/runtime"
fi
# 安装运行依赖，记录实际版本并检查依赖一致性。
"$PY" -m pip install --upgrade pip setuptools wheel
"$PY" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install torch-scatter torch-sparse --only-binary=:all: --no-deps -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
"$PY" -m pip install -e "$CODE_ROOT[core,test]" psycopg2-binary psutil pandas scikit-learn
# 分词数据属于运行依赖，必须在模型检查及训练前准备完毕。
export NLTK_DATA="${NLTK_DATA:-/root/nltk_data}"
"$PY" - <<'PY_NLTK'
import os
import nltk
for resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, download_dir=os.environ["NLTK_DATA"], raise_on_error=True)
nltk.word_tokenize("runtime readiness check")
PY_NLTK
"$PY" -m pip freeze > "$DATA_ROOT/envs/metadata/runtime-requirements.txt"
"$PY" -m pip check
# 通过小型 CUDA 前向和反向运算验证已安装组件。
"$PY" - <<'PY'
import torch, torch_scatter, torch_geometric
# 无 GPU 时记录延后验证状态并正常退出。
if not torch.cuda.is_available():
    print({'torch': torch.__version__, 'cuda': torch.version.cuda,
           'pyg': torch_geometric.__version__, 'gpu_validation': 'DEFERRED_NO_GPU'})
    raise SystemExit(0)
# 在 GPU 上执行散射聚合并校验梯度。
x = torch.arange(8, device='cuda', dtype=torch.float32, requires_grad=True)
y = torch_scatter.scatter(x, torch.tensor([0,0,1,1,2,2,3,3], device='cuda'))
y.sum().backward()
assert x.grad.tolist() == [1.] * 8
print({'torch': torch.__version__, 'cuda': torch.version.cuda,
       'device': torch.cuda.get_device_name(), 'capability': torch.cuda.get_device_capability(),
       'pyg': torch_geometric.__version__, 'scatter_forward_backward': 'passed'})
PY
