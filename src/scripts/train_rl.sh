#!/usr/bin/env bash
# 使用 ms-swift 训练或 rollout；数据集、实验名和物理卡 --train-gpus / --rollout-gpus 由命令行指定。
# 脚本提供默认配置路径；--config 可覆盖配置，各角色设备仍须显式传入。
# 超参数只维护在 YAML，不在脚本中复制；PYTHON 可指定所需环境的解释器。
set -euo pipefail
DEFAULT_ARGS=(--config "configs/learning/rl.yaml")
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SOURCE_ROOT"
exec "${PYTHON:-$SOURCE_ROOT/../.venv/bin/python}" -m apt_detection_agent.learning.rl "${DEFAULT_ARGS[@]}" "$@"
