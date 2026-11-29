#!/usr/bin/env bash
# 对一个方法执行特征化、训练和正常校准；数据集、方法、GPU 编号与实验名必填。
# 共享窗口和图先由 prepare_shared.sh 发布；不在训练进程中重新构建。
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
# 使用服务器原始 GPU 编号，清除继承的可见设备映射；不修改 Agent 推理配置。
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$PROJECT_ROOT"
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- train "$@"
fi
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m apt_detection_agent detector "$@"
