#!/usr/bin/env bash
# 默认执行检测器准备；输入为可选子命令／选项，产物路径由 YAML 指定。
# 首次使用前在 YAML 中绑定真实数据快照及路径；随机种子固定为 42；不在 Shell 中复制超参数。
# 无参数使用下面的默认值；仅传选项时追加覆盖；显式子命令使用其完整 CLI 参数。
set -euo pipefail
DEFAULT_COMMAND=train
DEFAULT_ARGS=(--config configs/detectors.yaml --split agent_train)
# 在 Python/CUDA 初始化前设置确定性计算所需的 cuBLAS 工作区。
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
cd "$PROJECT_ROOT"
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- "$DEFAULT_COMMAND" "${DEFAULT_ARGS[@]}" "$@"
fi
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m apt_detection_agent detector "$@"
