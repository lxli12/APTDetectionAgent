#!/usr/bin/env bash
# 执行共享图预处理、方法特征化、模型训练与正常校准；输入为可选子命令／选项，数据集和实验名必填，产物按统一分类路径保存。
# 首次使用前在 YAML 中绑定真实数据快照及路径；随机种子固定为 42；不在 Shell 中复制超参数。
# 默认只选择训练命令和方法配置；数据集及实验名必须显式传入。
set -euo pipefail
DEFAULT_COMMAND=train
DEFAULT_ARGS=(--config configs/detectors.yaml)
# 在 Python/CUDA 初始化前设置确定性计算所需的 cuBLAS 工作区。
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
cd "$PROJECT_ROOT"
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- "$DEFAULT_COMMAND" "${DEFAULT_ARGS[@]}" "$@"
fi
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m apt_detection_agent detector "$@"
