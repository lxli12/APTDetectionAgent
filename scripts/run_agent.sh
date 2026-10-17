#!/usr/bin/env bash
# 从当前仓库加载源码；所有实验选择与参数原样传给统一CLI。
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT/src"
cd "$PROJECT_ROOT"
exec "${PYTHON:-python3}" -m main agent-jobs "$@"
