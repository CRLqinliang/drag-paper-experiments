#!/usr/bin/env bash
# Soft-CMA Lambda sweep on repair calibration (hard-cap=10), for lambda_mechanism panel (d).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}:${PYTHONPATH:-}"
PY=/home/lqin/miniconda3/envs/wrs/bin/python
OBJ=bottle
OUT_ROOT="ral_v2/${OBJ}/results/RAL_E04_lambda_soft_cma_hc10"
LOG_DIR="ral_v2/logs/lambda_repair_soft_cma_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$OUT_ROOT"
echo "$LOG_DIR" > /tmp/lambda_repair_soft_cma_logdir.txt

LAMBDAS=(0.005 0.01 0.05 0.1 0.25 0.5 1.0)
MAX_TASKS="${MAX_TASKS:-20}"
N_SEEDS="${N_SEEDS:-3}"
MAX_NEW="${MAX_NEW_TRIALS:-4}"

for lam in "${LAMBDAS[@]}"; do
  out="${OUT_ROOT}/lam_${lam}"
  mkdir -p "$out"
  echo "=== Lambda=${lam} repair -> ${out} ===" | tee -a "$LOG_DIR/run.log"
  while true; do
    set +e
    "$PY" -m new_experiment.ral_v2.refinement_run \
      --object-id "$OBJ" \
      --cohort-kind repair \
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

"$PY" -m new_experiment.ral_v2.plot_lambda_mechanism \
  --object-id "$OBJ" \
  --soft-root ral_v2/bottle/results/RAL_E03_lambda_soft_cma_hc10 \
  --repair-root "$OUT_ROOT" \
  --out paper/imgs/appendix/lambda_mechanism \
  | tee -a "$LOG_DIR/run.log"

echo "DONE log=$LOG_DIR" | tee -a "$LOG_DIR/run.log"
