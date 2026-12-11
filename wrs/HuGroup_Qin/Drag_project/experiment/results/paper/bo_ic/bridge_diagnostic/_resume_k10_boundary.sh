#!/usr/bin/env bash
set -euo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
PY=/home/lqin/miniconda3/envs/wrs/bin/python
COMMON=(--base_config experiment/pipelines/pipeline_configs/core_exp.example.json --bo_dir experiment/results/paper/bo_ic --device cuda --out_dir experiment/results/paper/bo_ic/bridge_diagnostic)
LOG=experiment/results/paper/bo_ic/bridge_diagnostic/run_k10.log
BCOMMON=(--base_config experiment/pipelines/pipeline_configs/core_exp.example.json --bo_dir experiment/results/paper/bo_ic --device cuda --out_dir experiment/results/paper/bo_ic/boundary_diagnostic)
BLOG=experiment/results/paper/bo_ic/boundary_diagnostic/run.log

echo "[$(date +%H:%M:%S)] RESUME multi_k10_r2 after OOM" | tee -a "$LOG"
"$PY" -m experiment.pipelines.cli.run_ic_bridge_diagnostic "${COMMON[@]}" \
  --condition run --protocol multi --K 10 --seed_rep 2 \
  2>&1 | tee -a "$LOG"
echo "[$(date +%H:%M:%S)] DONE multi_k10_r2" | tee -a "$LOG"
"$PY" -m experiment.pipelines.cli.run_ic_bridge_diagnostic "${COMMON[@]}" --condition summarize 2>&1 | tee -a "$LOG"
echo "[$(date +%H:%M:%S)] BRIDGE_K10_DONE" | tee -a "$LOG"

echo "[$(date +%H:%M:%S)] starting boundary sweep" | tee -a "$BLOG"
for CONDITION in current expand_15 oracle_20; do
  for SEED_REP in 0 1 2; do
    CELL="${CONDITION}_r${SEED_REP}"
    echo "[$(date +%H:%M:%S)] START $CELL" | tee -a "$BLOG"
    "$PY" -m experiment.pipelines.cli.run_ic_boundary_diagnostic "${BCOMMON[@]}" \
      --condition "$CONDITION" --seed_rep "$SEED_REP" \
      2>&1 | tee -a "$BLOG"
    echo "[$(date +%H:%M:%S)] DONE $CELL" | tee -a "$BLOG"
  done
done
"$PY" -m experiment.pipelines.cli.run_ic_boundary_diagnostic "${BCOMMON[@]}" --condition summarize 2>&1 | tee -a "$BLOG"
echo "[$(date +%H:%M:%S)] BOUNDARY_DIAGNOSTIC_DONE" | tee -a "$BLOG"
