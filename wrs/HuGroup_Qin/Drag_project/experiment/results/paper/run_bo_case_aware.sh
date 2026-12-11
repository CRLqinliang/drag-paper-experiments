#!/bin/bash
# Case-aware BO restart: BO1 (feasible FP+FC) and BO2 (infeasible IP+IC) in parallel.
# Uses protocol j_shgdp_v1_case_aware (per-case metrics + search spaces).
set -uo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project

BASE_CONFIG=experiment/pipelines/pipeline_configs/core_exp.example.json
CKPT=family_aware_ebm/checkpoints/family_aware_ebm/best.pt
LOG_ROOT=experiment/results/paper/bo_v2

run_bo() {
  local case="$1"
  mkdir -p "$LOG_ROOT/$case"
  echo "[bo_restart] $(date +%H:%M:%S) starting $case (case-aware protocol)"
  PYTHONPATH=. python3 -m experiment.pipelines.cli.run_bo_v2 \
    --base_config "$BASE_CONFIG" \
    --family_aware_checkpoint "$CKPT" \
    --case "$case" \
    --n_cal 20 \
    --n_trials 30 \
    --out_dir "$LOG_ROOT/$case" \
    > "$LOG_ROOT/$case/run.log" 2>&1 &
  echo $!
}

echo "[bo_restart] $(date +%H:%M:%S) launching BO1 + BO2 (4 studies, 4-way parallel)"
PID_FP=$(run_bo feasible_preserve)
PID_FC=$(run_bo feasible_connectivity)
PID_IP=$(run_bo infeasible_preserve)
PID_IC=$(run_bo infeasible_connectivity)
echo "[bo_restart] PIDs: FP=$PID_FP FC=$PID_FC IP=$PID_IP IC=$PID_IC"

wait "$PID_FP"; EC_FP=$?
wait "$PID_FC"; EC_FC=$?
wait "$PID_IP"; EC_IP=$?
wait "$PID_IC"; EC_IC=$?

echo "[bo_restart] $(date +%H:%M:%S) all done: FP=$EC_FP FC=$EC_FC IP=$EC_IP IC=$EC_IC"
if [ "$EC_FP" -eq 0 ] && [ "$EC_FC" -eq 0 ] && [ "$EC_IP" -eq 0 ] && [ "$EC_IC" -eq 0 ]; then
  echo "BO_CASE_AWARE_ALL_DONE"
else
  echo "BO_CASE_AWARE_PARTIAL_FAILURE"
  exit 1
fi
