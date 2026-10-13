#!/usr/bin/env bash
# 显式选择本仓库源码，避免继承其他旧仓库的 PYTHONPATH。
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT/src"
exec "${PYTHON:-python3}" -m learning.sft "$@"
