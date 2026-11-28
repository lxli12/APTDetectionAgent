#!/usr/bin/env bash
# 使用已有冻结产物进行完整十五分钟窗口推理和独立标签评估。
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
cd "$PROJECT_ROOT"
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m apt_detection_agent.evaluation.eval_det_base "$@"
