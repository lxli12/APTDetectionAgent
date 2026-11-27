#!/usr/bin/env bash
# 使用统一项目环境；参数原样传递，不安装额外依赖。
set -euo pipefail
# Set before Python/CUDA initialization for deterministic cuBLAS matrix products.
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
if [[ "${HOME:-/}" == / ]]; then export HOME="$PROJECT_ROOT/.runtime/home"; fi
export NLTK_DATA="${NLTK_DATA:-$PROJECT_ROOT/.runtime/nltk_data}"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m baseline "$@"
