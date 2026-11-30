#!/usr/bin/env bash
# 独立准备正常训练和验证窗口及共享图；数据集与实验名必填，不使用 GPU。
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SOURCE_ROOT"
exec "${PYTHON:-$SOURCE_ROOT/../.venv/bin/python}" -m apt_detection_agent detector prepare-shared "$@"
