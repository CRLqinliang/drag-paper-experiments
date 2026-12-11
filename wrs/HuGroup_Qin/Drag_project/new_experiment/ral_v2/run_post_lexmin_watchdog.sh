#!/usr/bin/env bash
# Watchdog loop for long RAL runs (hard CMA / repair / quality).
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
LOG_DIR="${LOG_DIR:-${ROOT}/ral_v2/logs/post_lexmin_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"
echo "LOG_DIR=$LOG_DIR"

run_recycle() {
  local name="$1"; shift
  local log="${LOG_DIR}/${name}.log"
  local attempt=1
  while true; do
    echo "[$(date '+%F %T')] $name attempt=$attempt" | tee -a "$log"
    set +e
    "$@" >>"$log" 2>&1
    local rc=$?
    set -e
    echo "[$(date '+%F %T')] $name rc=$rc" | tee -a "$log"
    if ((rc == 0)); then return 0; fi
    if ((rc != 75)); then sleep 5; fi
    attempt=$((attempt + 1))
  done
}

run_recycle hard_cma "$PY" -m new_experiment.ral_v2.refinement_run \
  --object-id bottle --split test --methods cma_hard \
  --out-dir "${ROOT}/ral_v2/bottle/results/RAL_E03_matched_v3" \
  --max-new-trials 2 --resume

run_recycle repair "$PY" -m new_experiment.ral_v2.refinement_run \
  --object-id bottle --cohort-kind repair --split test \
  --methods cma_j_esdp langevin_j_esdp random_j_esdp \
  --out-dir "${ROOT}/ral_v2/bottle/results/RAL_E04_scalar" \
  --max-new-trials 2 --resume

export OBJECT_ID=bottle CSTAR=1 MAX_NEW_TASKS=1
run_recycle quality_c1 bash "${ROOT}/new_experiment/experiments/e08_downstream_robot/run_quality_b50.sh"

export OBJECT_ID=bottle CSTAR=2 SEED=111 MAX_NEW_TASKS=1
run_recycle quality_c2 bash "${ROOT}/new_experiment/experiments/e08_downstream_robot/run_quality_b50.sh"

echo "all pipelines finished" | tee -a "${LOG_DIR}/done.txt"
