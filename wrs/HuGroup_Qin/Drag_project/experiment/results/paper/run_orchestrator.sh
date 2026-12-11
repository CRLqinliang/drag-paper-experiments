#!/bin/bash
# Orchestrates the full-scale run per user request: Exp1 alone first, then
# the 4 BO studies two-at-a-time (not 4-way parallel, which was observed to
# push GPU memory to 11.02/11.26 GiB -- essentially at the OOM edge).
set -uo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project

BASE_CONFIG=experiment/pipelines/pipeline_configs/core_exp.example.json
CKPT=family_aware_ebm/checkpoints/family_aware_ebm/best.pt

echo "[orchestrator] $(date +%H:%M:%S) starting Exp1 (alone, full GPU/CPU available to it)"
PYTHONPATH=. python3 -m experiment.pipelines.cli.run_exp1_v2 \
  --base_config "$BASE_CONFIG" --family_aware_checkpoint "$CKPT" \
  --n_tasks 20 --n_calibration_tasks 5 \
  --out_dir experiment/results/paper/exp1_v2 \
  > experiment/results/paper/exp1_v2/run.log 2>&1
exp1_ec=$?
echo "[orchestrator] $(date +%H:%M:%S) Exp1 finished, exit code $exp1_ec"

run_bo_pair() {
  local case_a="$1" case_b="$2"
  echo "[orchestrator] $(date +%H:%M:%S) starting BO pair: $case_a + $case_b"
  PYTHONPATH=. python3 -m experiment.pipelines.cli.run_bo_v2 \
    --base_config "$BASE_CONFIG" --family_aware_checkpoint "$CKPT" \
    --case "$case_a" --n_cal 20 --n_trials 30 \
    --out_dir "experiment/results/paper/bo_v2/$case_a" \
    > "experiment/results/paper/bo_v2/$case_a/run.log" 2>&1 &
  local pid_a=$!
  PYTHONPATH=. python3 -m experiment.pipelines.cli.run_bo_v2 \
    --base_config "$BASE_CONFIG" --family_aware_checkpoint "$CKPT" \
    --case "$case_b" --n_cal 20 --n_trials 30 \
    --out_dir "experiment/results/paper/bo_v2/$case_b" \
    > "experiment/results/paper/bo_v2/$case_b/run.log" 2>&1 &
  local pid_b=$!
  wait "$pid_a"; local ec_a=$?
  wait "$pid_b"; local ec_b=$?
  echo "[orchestrator] $(date +%H:%M:%S) BO pair done: $case_a=$ec_a $case_b=$ec_b"
}

run_bo_pair feasible_preserve feasible_connectivity
run_bo_pair infeasible_preserve infeasible_connectivity

echo "ORCHESTRATOR_ALL_DONE"
