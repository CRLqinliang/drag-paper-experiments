#!/usr/bin/env bash
# Soft-CMA Lambda extension: 0.005 and 0.01 (full cal, 3 seeds, hard-cap=10).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}:${PYTHONPATH:-}"
PY=/home/lqin/miniconda3/envs/wrs/bin/python
OBJ=bottle
OUT_ROOT="ral_v2/${OBJ}/results/RAL_E03_lambda_soft_cma_hc10"
LOG_DIR="ral_v2/logs/lambda_ext_low_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$OUT_ROOT"
echo "$LOG_DIR" > /tmp/lambda_ext_low_logdir.txt

LAMBDAS=(0.005 0.01)
MAX_TASKS="${MAX_TASKS:-20}"
N_SEEDS="${N_SEEDS:-3}"
MAX_NEW="${MAX_NEW_TRIALS:-4}"

for lam in "${LAMBDAS[@]}"; do
  out="${OUT_ROOT}/lam_${lam}"
  mkdir -p "$out"
  echo "=== Lambda=${lam} -> ${out} (tasks=${MAX_TASKS} seeds=${N_SEEDS}) ===" | tee -a "$LOG_DIR/run.log"
  while true; do
    set +e
    "$PY" -m new_experiment.ral_v2.refinement_run \
      --object-id "$OBJ" \
      --cohort-kind refinement \
      --split calibration \
      --methods cma_j_esdp \
      --max-tasks "$MAX_TASKS" \
      --n-seeds "$N_SEEDS" \
      --lambda-opt "$lam" \
      --hard-cap 10 \
      --out-dir "$out" \
      --max-new-trials "$MAX_NEW" \
      --resume \
      >>"$LOG_DIR/lam_${lam}.log" 2>&1
    ec=$?
    set -e
    if [[ $ec -eq 0 ]]; then
      break
    elif [[ $ec -eq 75 ]]; then
      echo "[recycle] Lambda=${lam}" | tee -a "$LOG_DIR/run.log"
      continue
    else
      echo "[fail] Lambda=${lam} exit=$ec" | tee -a "$LOG_DIR/run.log"
      exit "$ec"
    fi
  done
done

echo "DONE log=$LOG_DIR" | tee -a "$LOG_DIR/run.log"
