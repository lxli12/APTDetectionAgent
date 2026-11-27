#!/usr/bin/env bash
# 用途：默认准备 Agent 任务，生成配置；prepare 本身不会启动调查或部署服务器。
# 首次使用：将下方 REPLACE_* 改为本次实验真实资源，之后可直接 bash scripts/run_agent.sh。
# 输入：可选子命令／选项；仅传选项时覆盖默认标量参数，--set 等列表选项按 CLI 规则追加。
# 输出：默认写入 paths.yaml 的 result.agent 目录；模型与工具参数由 YAML 管理。
set -euo pipefail
DEFAULT_COMMAND=prepare
DEFAULT_ARGS=(
    --config configs/agent.yaml             # 统一 Agent 参数和模型配置。
    --partition theia_e3                    # 本次调查数据集分区。
    --model local                           # configs/agent.yaml 中的模型配置名。
    --detector-run REPLACE_DETECTOR_RUN      # 已准备检测器产物的运行名称。
    --detector-config configs/detectors/registry.yaml # 必须与已准备产物一致。
    --job jobs/REPLACE_JOB                   # 已准备且可访问的工具任务目录。
    --tool-uid REPLACE_TOOL_UID              # 工具进程的真实数字 UID，不猜测或代用 root。
)
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
if [[ "${HOME:-/}" == / ]]; then export HOME="$PROJECT_ROOT/.runtime/home"; fi
export NLTK_DATA="${NLTK_DATA:-$PROJECT_ROOT/.runtime/nltk_data}"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"
cd "$PROJECT_ROOT"
# 帮助必须先于默认占位参数解析，否则未配置的数字 UID 会阻止 --help。
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m main agent-jobs prepare "$@"
fi
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- "$DEFAULT_COMMAND" "${DEFAULT_ARGS[@]}" "$@"
fi
# 显式 prepare/evaluate/inspect 或其他子命令保留原有完整 CLI 用法。
exec "${PYTHON:-$PROJECT_ROOT/.venv/bin/python}" -m main agent-jobs "$@"
