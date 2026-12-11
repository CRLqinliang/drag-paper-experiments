#!/bin/bash
# HG-DP discretization sensitivity: 30 feasible x 5x5 (alpha, tau_j) grid.
set -uo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project

BASE_CONFIG=experiment/pipelines/pipeline_configs/core_exp.example.json
CACHE=experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl
OUT=experiment/results/paper/discretization_v2_grid30
mkdir -p "$OUT"

echo "[discretization] $(date +%F\ %T) starting 30 feasible x 25 grid cells"
PYTHONPATH=. python3 -m experiment.pipelines.cli.run_discretization_v2 \
  --base_config "$BASE_CONFIG" \
  --cache "$CACHE" \
  --n_tasks 30 \
  --n_random 0 \
  --tasks_per_worker 1 \
  --max_rss_mb 8000 \
  --out_dir "$OUT" \
  > "$OUT/run.log" 2>&1
ec=$?
echo "[discretization] $(date +%F\ %T) collection finished, exit=$ec"
if [ "$ec" -eq 0 ]; then
  PYTHONPATH=. python3 -m experiment.pipelines.cli.plot_discretization_v2 \
    --summary "$OUT/discretization_v2_summary.json" \
    --out_dir "$OUT" \
    >> "$OUT/run.log" 2>&1
  echo "[discretization] $(date +%F\ %T) plot finished, exit=$?"
fi
exit "$ec"
