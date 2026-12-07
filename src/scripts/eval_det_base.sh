#!/usr/bin/env bash
# 测试冻结检测器；--evaluate-only 只评价现有评分，不需要 GPU。
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
# 保留命令行可见设备限制，检测器子进程只看见指定物理卡。
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$SOURCE_ROOT"
exec "${PYTHON:-$SOURCE_ROOT/../.venv/bin/python}" -m apt_detection_agent.evaluation.eval_det_base "$@"
