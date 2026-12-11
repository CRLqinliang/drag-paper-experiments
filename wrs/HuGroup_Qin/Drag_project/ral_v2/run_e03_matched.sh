#!/usr/bin/env bash
# RAL-E03 matched refinement launcher (resume-safe), ESDP-CMA proposed.
set -euo pipefail
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

OBJ="${1:?object_id}"
SPLIT="${2:-all}"          # calibration|test|all
PHASE="${3:-soft}"         # soft|hard|all
MAX_TASKS="${4:-}"
N_SEEDS="${5:-}"
OUT="${ROOT}/ral_v2/${OBJ}/results/RAL_E03_matched_v3"
LOG_DIR="${ROOT}/ral_v2/logs"
mkdir -p "$LOG_DIR" "$OUT"

SOFT_METHODS=(cma_j_pos cma_j_esdp_without_beta cma_j_best cma_j_sum cma_j_esdp langevin_j_esdp random_j_esdp)
HARD_METHODS=(cma_hard)

run_one() {
  local methods=("$@")
  local extra=()
  [[ -n "$MAX_TASKS" ]] && extra+=(--max-tasks "$MAX_TASKS")
  [[ -n "$N_SEEDS" ]] && extra+=(--n-seeds "$N_SEEDS")
  python -m new_experiment.ral_v2.refinement_run \
    --object-id "$OBJ" --split "$SPLIT" --out-dir "$OUT" --resume \
    --methods "${methods[@]}" "${extra[@]}"
}

case "$PHASE" in
  soft) run_one "${SOFT_METHODS[@]}" ;;
  hard) run_one "${HARD_METHODS[@]}" ;;
  all)
    run_one "${SOFT_METHODS[@]}"
    run_one "${HARD_METHODS[@]}"
    ;;
  *) echo "phase must be soft|hard|all"; exit 1 ;;
esac

echo "done $OBJ $SPLIT $PHASE -> $OUT"
