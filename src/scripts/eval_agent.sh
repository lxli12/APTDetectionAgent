#!/usr/bin/env bash
# 仅评价已完成的 Agent 调查轨迹，不执行检测器独立测试。
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SOURCE_ROOT"
exec "${PYTHON:-$SOURCE_ROOT/../.venv/bin/python}" -m apt_detection_agent agent-jobs evaluate "$@"
