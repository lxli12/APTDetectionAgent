#!/bin/bash
# 一键串联执行: 数据预处理 -> 依次运行指定检测器的 run && eval
#
# 用法(在项目根目录下执行):
#   bash scripts/pre_pipeline.sh                                       # 默认 clearscope_e3 / 26112802, nodlink+velox+ocr_apt
#   bash scripts/pre_pipeline.sh --datasets_name 5c_v3 --exp_name 26112901
#   bash scripts/pre_pipeline.sh --detector_name nodlink --gpu 6
#   bash scripts/pre_pipeline.sh --detector_name velox ocr_apt --gpu 6 5
#   bash scripts/pre_pipeline.sh --detector_name nodlink velox ocr_apt --gpu 6   # 只给 1 个 gpu, 所有检测器共用
#
# --detector_name 与 --gpu 按顺序一一对应, 数量必须一致(或只给 1 个 gpu)。

set -u

DATASETS_NAME="clearscope_e3"
EXP_NAME="detector_prepared"
DETECTORS=(nodlink ocr_apt velox orthrus)
GPUS=(6 6 6 6)

usage() {
  echo "用法: bash scripts/pre_pipeline.sh [--datasets_name <name>] [--exp_name <name>]"
  echo "                         [--detector_name <d1> [d2 ...]] [--gpu <g1> [g2 ...]]"
  echo "说明: --gpu 与 --detector_name 按顺序一一对应; 只给 1 个 gpu 时所有检测器共用。"
  echo "默认: datasets_name=$DATASETS_NAME  exp_name=$EXP_NAME"
  echo "      detectors=(${DETECTORS[*]})  gpus=(${GPUS[*]})"
}

die() { echo "错误: $1" >&2; usage >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --datasets_name)
      [[ -n "${2:-}" ]] || die "$1 缺少参数值"
      DATASETS_NAME="$2"; shift 2 ;;
    --exp_name)
      [[ -n "${2:-}" ]] || die "$1 缺少参数值"
      EXP_NAME="$2"; shift 2 ;;
    --detector_name)
      shift
      [[ $# -gt 0 && "${1:-}" != --* ]] || die "--detector_name 至少需要一个检测器名"
      DETECTORS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DETECTORS+=("$1"); shift; done ;;
    --gpu)
      shift
      [[ $# -gt 0 && "${1:-}" != --* ]] || die "--gpu 至少需要一个编号"
      GPUS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do GPUS+=("$1"); shift; done ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      die "未知参数 $1" ;;
  esac
done

# gpu 数量校验: 与检测器一一对应; 只给 1 个 gpu 时广播到所有检测器
if [[ "${#GPUS[@]}" -eq 1 && "${#DETECTORS[@]}" -gt 1 ]]; then
  _only_gpu="${GPUS[0]}"
  GPUS=()
  for _d in "${DETECTORS[@]}"; do GPUS+=("$_only_gpu"); done
fi
if [[ "${#GPUS[@]}" -ne "${#DETECTORS[@]}" ]]; then
  die "--gpu 数量(${#GPUS[@]})须与 --detector_name 数量(${#DETECTORS[@]})一致, 或只给 1 个 gpu"
fi

# 命令里用的是相对路径 scripts/..., 必须在项目根目录运行
if [[ ! -f scripts/data_process.sh ]]; then
  echo "错误: 找不到 scripts/data_process.sh, 请在项目根目录下运行本脚本" >&2
  exit 1
fi

run_one() {
  local detector="$1" gpu="$2"
  echo "===================================================================="
  echo ">> [$DATASETS_NAME / $EXP_NAME] $detector: run_detectors (gpu $gpu) && eval_det_base (gpu $gpu)"
  echo "===================================================================="
  bash scripts/run_detectors.sh \
    --datasets_name "$DATASETS_NAME" \
    --detector_name "$detector" \
    --gpu "$gpu" \
    --exp_name "$EXP_NAME" \
  && bash scripts/eval_det_base.sh \
    --datasets_name "$DATASETS_NAME" \
    --detector_name "$detector" \
    --gpu "$gpu" \
    --exp_name "$EXP_NAME"
}

FAILED=0

# 1. 数据预处理
echo "===================================================================="
echo ">> [$DATASETS_NAME / $EXP_NAME] data_process"
echo "===================================================================="
bash scripts/data_process.sh \
  --datasets_name "$DATASETS_NAME" \
  --exp_name "$EXP_NAME" || FAILED=1

# 2. 按传入顺序依次 run && eval (与手工逐条执行等价)
for _i in "${!DETECTORS[@]}"; do
  run_one "${DETECTORS[$_i]}" "${GPUS[$_i]}" || FAILED=1
done

echo "===================================================================="
if [[ "$FAILED" -eq 0 ]]; then
  echo "全部成功: datasets_name=$DATASETS_NAME exp_name=$EXP_NAME detectors=(${DETECTORS[*]}) gpus=(${GPUS[*]})"
else
  echo "有步骤失败, 请检查上方日志: datasets_name=$DATASETS_NAME exp_name=$EXP_NAME detectors=(${DETECTORS[*]}) gpus=(${GPUS[*]})" >&2
fi
exit "$FAILED"