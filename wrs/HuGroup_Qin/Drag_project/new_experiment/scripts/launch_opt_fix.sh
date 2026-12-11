#!/usr/bin/env bash
# Single clean launch of parent top-up + bank rebuild for e04 fix.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NEW_EXP="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate wrs
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_ROOT="${NEW_EXP}/logs"
mkdir -p "${LOG_ROOT}"

# Stop prior bank orchestrators only (not parent collector).
pkill -f "${NEW_EXP}/scripts/run_opt_cohort_bank.sh" 2>/dev/null || true
pkill -f "new_experiment.datasets.build_optimization_cohorts" 2>/dev/null || true
sleep 2

# Parent top-up if needed.
if ! pgrep -f "new_experiment.datasets.collect_optimization_parents" >/dev/null; then
  nohup python -m new_experiment.datasets.collect_optimization_parents \
    --n-parents 260 --seed 99 \
    >"${LOG_ROOT}/opt_parents_topup_${STAMP}.log" 2>&1 &
  echo "started parents pid=$!"
else
  echo "parents already running"
fi

export CONFIG="${NEW_EXP}/configs/experiment_opt.yaml"
export LOG_DIR="${LOG_ROOT}/opt_cohort_bank_fix_${STAMP}"
export N_PARALLEL=2
mkdir -p "${LOG_DIR}"
nohup bash "${NEW_EXP}/scripts/run_opt_cohort_bank.sh" \
  >"${LOG_DIR}/outer.log" 2>&1 &
echo "started bank orch pid=$! LOG_DIR=${LOG_DIR}"
