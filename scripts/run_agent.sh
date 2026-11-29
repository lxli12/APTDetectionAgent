#!/usr/bin/env bash
# 按必填数据集、准备目录名与调查实验名准备、执行或评价 Agent；参数来自统一配置。
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
cd "$PROJECT_ROOT"
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- prepare "$@"
fi
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m apt_detection_agent agent-jobs "$@"
