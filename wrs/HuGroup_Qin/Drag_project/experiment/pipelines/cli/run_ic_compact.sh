#!/usr/bin/env bash
# Compact IC Union-repair campaign launcher (raw-recovery v2).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

# Prefer the project conda env that has optuna/torch CUDA builds.
if [[ -x /home/lqin/miniconda3/envs/wrs/bin/python ]]; then
  PYTHON="${PYTHON:-/home/lqin/miniconda3/envs/wrs/bin/python}"
else
  PYTHON="${PYTHON:-python}"
fi

OUT_ROOT="${OUT_ROOT:-experiment/results/paper/bo_ic/ic_repair_compact_v2_raw}"
BO_DIR="${BO_DIR:-experiment/results/paper/bo_ic}"
BASE_CONFIG="${BASE_CONFIG:-experiment/pipelines/pipeline_configs/core_exp.example.json}"
FA_CKPT="${FA_CKPT:-family_aware_ebm/checkpoints/family_aware_ebm/best.pt}"
GO_CKPT="${GO_CKPT:-family_aware_ebm/checkpoints/grasp_only_ebm/best.pt}"
DEVICE="${DEVICE:-cuda}"
ACTION="${1:-campaign}"
EXTRA=("${@:2}")

mkdir -p "$OUT_ROOT/logs"
LOG="$OUT_ROOT/logs/${ACTION}_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$OUT_ROOT/logs/${ACTION}.pid"

echo "[run_ic_compact.sh] action=$ACTION out=$OUT_ROOT python=$PYTHON log=$LOG"
export PYTHONPATH="${PYTHONPATH:-.}"
"$PYTHON" -m experiment.pipelines.cli.run_ic_compact \
  --action "$ACTION" \
  --out_root "$OUT_ROOT" \
  --bo_dir "$BO_DIR" \
  --base_config "$BASE_CONFIG" \
  --family_aware_checkpoint "$FA_CKPT" \
  --grasp_only_checkpoint "$GO_CKPT" \
  --device "$DEVICE" \
  "${EXTRA[@]}" \
  2>&1 | tee -a "$LOG"
