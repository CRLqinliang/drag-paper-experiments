#!/usr/bin/env bash
# Full IC calibration pipeline (protocol j_shgdp_v6_ic_pareto).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

BASE_CONFIG="${BASE_CONFIG:-experiment/pipelines/pipeline_configs/core_exp.example.json}"
OUT_DIR="${OUT_DIR:-experiment/results/paper/bo_ic}"
CACHE="${CACHE:-}"
FA_CKPT="${FA_CKPT:-}"
DEVICE="${DEVICE:-}"
N_CAL="${N_CAL:-30}"
N_UNIQUE="${N_UNIQUE:-80}"
STAGE2_TOP="${STAGE2_TOP:-12}"

EXTRA=()
if [[ -n "$CACHE" ]]; then EXTRA+=(--cache "$CACHE"); fi
if [[ -n "$FA_CKPT" ]]; then EXTRA+=(--family_aware_checkpoint "$FA_CKPT"); fi
if [[ -n "$DEVICE" ]]; then EXTRA+=(--device "$DEVICE"); fi

S="${S:-10}"
K="${K:-5}"
OPT_STEPS="${OPT_STEPS:-5}"

echo "[run_bo_ic_full] stage1+stage2 -> $OUT_DIR (S=$S K=$K opt_steps=$OPT_STEPS)"
python -m experiment.pipelines.cli.run_bo_ic \
  --base_config "$BASE_CONFIG" \
  --out_dir "$OUT_DIR" \
  --n_cal "$N_CAL" \
  --n_unique "$N_UNIQUE" \
  --stage2_top "$STAGE2_TOP" \
  --stage both \
  --S "$S" \
  --K "$K" \
  --opt_steps "$OPT_STEPS" \
  "${EXTRA[@]}"

echo "[run_bo_ic_full] plot pareto"
python -m experiment.pipelines.cli.plot_ic_pareto --bo_dir "$OUT_DIR"

echo "[run_bo_ic_full] cmp diagnostic"
python -m experiment.pipelines.cli.run_ic_cmp_diagnostic \
  --base_config "$BASE_CONFIG" \
  --bo_dir "$OUT_DIR" \
  "${EXTRA[@]}"

echo "[run_bo_ic_full] plot diagnostic"
python -m experiment.pipelines.cli.plot_ic_diagnostic \
  --diagnostic_dir "$OUT_DIR/diagnostic"

echo "[run_bo_ic_full] reverify / final manifest"
python -m experiment.pipelines.cli.run_ic_reverify \
  --base_config "$BASE_CONFIG" \
  --bo_dir "$OUT_DIR" \
  "${EXTRA[@]}"

echo "[run_bo_ic_full] publish paper macros"
python -m experiment.pipelines.cli.publish_ic_results --bo_dir "$OUT_DIR"

echo "[run_bo_ic_full] done"
