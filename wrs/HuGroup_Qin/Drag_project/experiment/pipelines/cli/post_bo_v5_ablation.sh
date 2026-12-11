#!/usr/bin/env bash
# Wait for FP/FC v5 BO winners, then run paired ablation + plot.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH=.
PY=/home/lqin/miniconda3/envs/wrs/bin/python
BO_ROOT=experiment/results/paper/bo_v5_cmp
ABL_OUT=experiment/results/paper/figures/exp2_optimization/ablation_dev_cmp
CFG=experiment/pipelines/pipeline_configs/core_exp.example.json

echo "[post_bo] root=$ROOT"
echo "[post_bo] waiting for FP/FC *_best.json"
while true; do
  if [[ -f "$BO_ROOT/feasible_preserve/feasible_preserve_best.json" \
     && -f "$BO_ROOT/feasible_connectivity/feasible_connectivity_best.json" ]]; then
    break
  fi
  if ! pgrep -f 'run_bo_v5_fp_then_fc.sh|experiment.pipelines.cli.run_bo_v5' >/dev/null 2>&1; then
    echo "[post_bo] BO processes gone but best.json missing" >&2
    ls -la "$BO_ROOT/feasible_preserve" "$BO_ROOT/feasible_connectivity" || true
    exit 1
  fi
  echo "[post_bo] still waiting $(date +%H:%M:%S)"
  sleep 120
done

echo "[post_bo] winners found; launching ablation"
mkdir -p "$ABL_OUT"
# Merge FP/FC winners into one bo_dir layout expected by the ablation CLI.
MERGED="$BO_ROOT/merged_fpfc"
mkdir -p "$MERGED/feasible_preserve" "$MERGED/feasible_connectivity"
cp -f "$BO_ROOT/feasible_preserve/feasible_preserve_best.json" \
      "$MERGED/feasible_preserve/feasible_preserve_best.json"
cp -f "$BO_ROOT/feasible_connectivity/feasible_connectivity_best.json" \
      "$MERGED/feasible_connectivity/feasible_connectivity_best.json"

"$PY" -m experiment.pipelines.cli.run_ablation_dev_cmp \
  --base_config "$CFG" \
  --bo_dir "$MERGED" \
  --out_dir "$ABL_OUT" \
  --n_test 5 --n_seeds 5 --seed 0 \
  --S 10 --K 5 --opt_steps 10 \
  --device cuda \
  2>&1 | tee "$ABL_OUT/run.log"

"$PY" -m experiment.pipelines.cli.plot_ablation_dev_cmp \
  --summary "$ABL_OUT/ablation_dev_cmp_summary.json" \
  --out_dir "$ABL_OUT"

# Copy qualitative figure into the paper imgs/ tree when present.
if [[ -f "$ABL_OUT/exp2_ablation_dev_cmp_qualitative.pdf" ]]; then
  mkdir -p paper/imgs
  cp -f "$ABL_OUT/exp2_ablation_dev_cmp_qualitative.pdf" paper/imgs/
  cp -f "$ABL_OUT/exp2_ablation_dev_cmp_qualitative.png" paper/imgs/ 2>/dev/null || true
fi

"$PY" experiment/pipelines/cli/publish_jcmp_bo_ablation.py \
  --paper paper/main.tex \
  --bo_dir "$BO_ROOT" \
  --ablation_summary "$ABL_OUT/ablation_dev_cmp_summary.json" \
  --write

echo "[post_bo] done"
