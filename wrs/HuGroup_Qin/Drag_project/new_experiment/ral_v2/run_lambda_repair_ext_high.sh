#!/usr/bin/env bash
# Soft-CMA Lambda extension: 2, 5, 10 (repair cal, hard-cap=10).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}:${PYTHONPATH:-}"
PY=/home/lqin/miniconda3/envs/wrs/bin/python
OBJ=bottle
OUT_ROOT="ral_v2/${OBJ}/results/RAL_E04_lambda_soft_cma_hc10"
LOG_DIR="ral_v2/logs/lambda_repair_ext_high_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$OUT_ROOT"
echo "$LOG_DIR" > /tmp/lambda_repair_ext_high_logdir.txt

LAMBDAS=(2.0 5.0 10.0)
MAX_TASKS="${MAX_TASKS:-20}"
N_SEEDS="${N_SEEDS:-3}"
MAX_NEW="${MAX_NEW_TRIALS:-4}"

for lam in "${LAMBDAS[@]}"; do
  out="${OUT_ROOT}/lam_${lam}"
  mkdir -p "$out"
  echo "=== Lambda=${lam} repair -> ${out} (tasks=${MAX_TASKS} seeds=${N_SEEDS}) ===" | tee -a "$LOG_DIR/run.log"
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

echo "DONE log=$LOG_DIR" | tee -a "$LOG_DIR/run.log"
"$PY" -m new_experiment.ral_v2.plot_lambda_mechanism \
  --soft-root ral_v2/bottle/results/RAL_E03_lambda_soft_cma_hc10 \
  --repair-root "$OUT_ROOT" \
  --out paper/imgs/appendix/lambda_mechanism \
  | tee -a "$LOG_DIR/run.log"
cp paper/imgs/appendix/lambda_mechanism.png paper/imgs/appendix/lambda_soft_cma.png
cp paper/imgs/appendix/lambda_mechanism.pdf paper/imgs/appendix/lambda_soft_cma.pdf
echo "PLOT DONE" | tee -a "$LOG_DIR/run.log"
