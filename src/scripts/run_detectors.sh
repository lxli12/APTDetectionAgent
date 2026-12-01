#!/usr/bin/env bash
# 对一个方法执行特征化、训练和正常校准；数据集、方法、GPU 编号与实验名必填。
# 共享窗口和图先由 data_process.sh 发布；不在训练进程中重新构建。
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
# 保留命令行可见设备限制，训练只向指定物理卡分配 CUDA 上下文。
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$SOURCE_ROOT"
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- train "$@"
fi
exec "${PYTHON:-$SOURCE_ROOT/../.venv/bin/python}" -m apt_detection_agent detector "$@"
