#!/usr/bin/env bash
# 运行指定系统 baseline 并独立评价，模型和协议均由命令行选择。
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$SOURCE_ROOT"
case "${1:-}" in
  train|run|evaluate|test) ;;
  *) set -- test "$@" ;;
esac
exec "${PYTHON:-$SOURCE_ROOT/../.venv/bin/python}" -m apt_detection_agent baseline "$@"
