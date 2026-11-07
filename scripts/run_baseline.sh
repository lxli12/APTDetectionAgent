#!/usr/bin/env bash
# baseline 附加依赖放在独立目录，优先使用现有模型环境，避免覆盖 NumPy/PyTorch。
set -euo pipefail
# Set before Python/CUDA initialization for deterministic cuBLAS matrix products.
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export BASELINE_EXTRA="${BASELINE_EXTRA:-/root/autodl-tmp/envs/baseline-extra}"
BASELINE_ARGS=("$@")
for ((i=0; i<${#BASELINE_ARGS[@]}; i++)); do
  if [[ "${BASELINE_ARGS[$i]}" == "--seed" ]]; then
    export PYTHONHASHSEED="${BASELINE_ARGS[$((i+1))]:?--seed requires a value}"
  elif [[ "${BASELINE_ARGS[$i]}" == --seed=* ]]; then
    export PYTHONHASHSEED="${BASELINE_ARGS[$i]#--seed=}"
  fi
done
exec "${PYTHON:-python3}" -c 'import os, runpy, site; site.addsitedir(os.environ.get("BASELINE_EXTRA", "/root/autodl-tmp/envs/baseline-extra")); runpy.run_module("baseline", run_name="__main__")' "$@"
