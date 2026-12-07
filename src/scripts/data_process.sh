#!/usr/bin/env bash
# 准备共享正常窗口、图和测试评价总体；--universe-only 只补总体，不使用 GPU。
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SOURCE_ROOT"
exec "${PYTHON:-$SOURCE_ROOT/../.venv/bin/python}" -m apt_detection_agent detector prepare-shared "$@"
