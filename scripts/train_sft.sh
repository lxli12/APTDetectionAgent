#!/usr/bin/env bash
# 使用方法配置训练；datasets_name 与 exp_name 必填，产物按类别保存于对应实验。
# 配置一次后可直接 bash scripts/train_sft.sh；末尾显式 --config 覆盖默认配置。
# 超参数只维护在 YAML，不在脚本中复制；PYTHON 可指定所需环境的解释器。
set -euo pipefail
DEFAULT_ARGS=(--config "configs/learning/sft.yaml")
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
cd "$PROJECT_ROOT"
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m apt_detection_agent.learning.sft "${DEFAULT_ARGS[@]}" "$@"
