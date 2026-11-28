#!/usr/bin/env bash
# 仅评价已完成的 Agent 调查轨迹，不执行检测器独立测试。
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m apt_detection_agent agent-jobs evaluate "$@"
