#!/usr/bin/env bash
# 按必填数据集、方法、GPU 编号和实验名测试一个冻结检测器；不同 tmux 结果互不覆盖。
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$SOURCE_ROOT"
exec "${PYTHON:-$SOURCE_ROOT/../.venv/bin/python}" -m apt_detection_agent.evaluation.eval_det_base "$@"
