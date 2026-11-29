#!/usr/bin/env bash
# 按必填数据集、准备目录名与调查实验名准备、执行或评价 Agent；参数来自统一配置。
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 沿用训练入口的原始 GPU 编号，保持旧模型全部设备随机状态可恢复。
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$PROJECT_ROOT"
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- prepare "$@"
fi
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m apt_detection_agent agent-jobs "$@"
