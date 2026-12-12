#!/usr/bin/env bash
# 按必填数据集、准备目录名与调查实验名准备、执行或评价 Agent；参数来自统一配置。
set -euo pipefail
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 保留命令行可见设备限制，物理卡号在各进程初始化时统一映射。
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$SOURCE_ROOT"
# 总览与 prepare 的参数帮助一起显示，具体选项仍由 Python 命令定义。
if [[ $# -eq 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
    cat <<'HELP'
bash scripts/run_agent.sh prepare|check-model|serve-model|run|evaluate|inspect
在 prepare 中使用 --set context.context_window_tokens=131072 可准备 128K 调查。
--start-window 与 --window-count 指定独立调查范围，--reuse-detectors-from 只复用检测线索。
用 inspect <调用文件> --view messages 查看输入 token 数、消息、工具定义和处置复核。
HELP
fi
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- prepare "$@"
fi
exec "${PYTHON:-$SOURCE_ROOT/../.venv/bin/python}" -m apt_detection_agent agent-jobs "$@"
