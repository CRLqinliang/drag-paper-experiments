#!/usr/bin/env bash
set -euo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
OUT=experiment/results/paper/bo_ic/recovery_regions_v2
echo "[$(date -Is)] CONTINUE full-development" | tee -a "$OUT/run.log"
bash experiment/results/paper/bo_ic/_run_ic_regions_v2.sh full-development
echo "[$(date -Is)] CONTINUE confirmation" | tee -a "$OUT/run.log"
bash experiment/results/paper/bo_ic/_run_ic_regions_v2.sh confirmation
echo "[$(date -Is)] CONTINUE holdout-eval" | tee -a "$OUT/run.log"
bash experiment/results/paper/bo_ic/_run_ic_regions_v2.sh holdout-eval
echo "[$(date -Is)] ALL DONE" | tee -a "$OUT/run.log"
