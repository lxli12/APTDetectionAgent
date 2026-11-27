#!/usr/bin/env bash
# 用途：使用默认训练配置启动；输入为可选 CLI 参数，输出由 YAML 的 output 指定。
# 配置一次后可直接 bash scripts/train_sft.sh；末尾显式 --config 覆盖默认配置。
# 超参数只维护在 YAML，不在脚本中复制；PYTHON 可指定所需环境的解释器。
set -euo pipefail
DEFAULT_ARGS=(--config "configs/learning/sft.yaml")
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
if [[ "${HOME:-/}" == / ]]; then export HOME="$PROJECT_ROOT/.runtime/home"; fi
export NLTK_DATA="${NLTK_DATA:-$PROJECT_ROOT/.runtime/nltk_data}"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"
cd "$PROJECT_ROOT"
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m learning.sft "${DEFAULT_ARGS[@]}" "$@"
