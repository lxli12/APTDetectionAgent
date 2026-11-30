#!/usr/bin/env bash
# 使用 ms-swift 训练；数据集与实验名必填，YAML 提供 GPU 和进程数默认值，启动环境可覆盖。
# 配置一次后可直接 bash scripts/train_sft.sh；末尾显式 --config 覆盖默认配置。
# 超参数只维护在 YAML，不在脚本中复制；PYTHON 可指定所需环境的解释器。
set -euo pipefail
DEFAULT_ARGS=(--config "configs/learning/sft.yaml")
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SOURCE_ROOT"
exec "${PYTHON:-$SOURCE_ROOT/../.venv-learning/bin/python}" -m apt_detection_agent.learning.sft "${DEFAULT_ARGS[@]}" "$@"
