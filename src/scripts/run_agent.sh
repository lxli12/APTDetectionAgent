#!/usr/bin/env bash
# 按必填数据集、准备目录名与调查实验名准备、从第1窗执行或评价 Agent；参数来自统一配置。
# 调查不支持断点恢复和中间窗口起跑，参数统一交给所属命令入口解析。
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 保留命令行可见设备限制，物理卡号在各进程初始化时统一映射。
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$SOURCE_ROOT"
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- prepare "$@"
fi
exec "${PYTHON:-$SOURCE_ROOT/../.venv/bin/python}" -m apt_detection_agent agent-jobs "$@"
