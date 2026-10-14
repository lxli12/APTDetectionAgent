#!/usr/bin/env bash
# 本轮授权：四个 detector seed42（资源门控两并行），再完成两种 OCR-APT seed2026 协议。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BASE="${DATA_ROOT:-/root/autodl-tmp}"
PYTHON="${PYTHON:-$BASE/envs/runtime/bin/python}"
export PYTHON
export PYTHONPATH="$ROOT/src:$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NLTK_DATA="$BASE/resources/nltk_data"
JOBS="$BASE/jobs/cadets-comparison"
mkdir -p "$JOBS/logs"
"$PYTHON" -m scripts.run_detectors --resume --workers 2 --config "$JOBS/queue.yaml" > "$JOBS/logs/detectors.log" 2>&1
code=$?
printf '%s\n' "$code" > "$JOBS/logs/detectors.exit"
# 已结束 detector 后才启动整图 CPU baseline；不同时保留两张训练整图。
for protocol in official normal_validation; do
  bash scripts/run_baseline.sh --system ocr_apt --dataset CADETS_E3 --seed 2026 --protocol "$protocol" \
    --source-run "$BASE/result/detectors/CADETS_E3/ocr_apt/seed-2026/cadets-e3-2026-aligned/run.json" \
    --data-root "$BASE" > "$JOBS/logs/baseline-$protocol.log" 2>&1
  result=$?
  printf '%s\n' "$result" > "$JOBS/logs/baseline-$protocol.exit"
  if [ "$result" -ne 0 ]; then code="$result"; fi
done
printf '%s\n' "$code" > "$JOBS/logs/comparison.exit"
exit "$code"
