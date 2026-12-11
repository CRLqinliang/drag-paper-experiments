#!/usr/bin/env bash
# Smoke e01–e07 into a separate results tree (does not touch full-run JSONL).
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW_EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRAG_ROOT="$(cd "${NEW_EXP}/.." && pwd)"
cd "${DRAG_ROOT}"
export PYTHONPATH="${DRAG_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate wrs
fi

CFG="${NEW_EXP}/configs/experiment_smoke.yaml"
OUT="${NEW_EXP}/experiments/_smoke_results"
LOG="${NEW_EXP}/logs/smoke_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT}" "${LOG}"
rm -rf "${OUT}"
mkdir -p "${OUT}"

COMMON=(--config "${CFG}" --no-resume)
FAILED=()

run_one() {
  local name="$1"; shift
  local log="${LOG}/${name}.log"
  echo "===== SMOKE ${name} =====" | tee "${log}"
  set +e
  "$@" >>"${log}" 2>&1
  local rc=$?
  set +e
  if (( rc == 0 )); then
    echo "[OK] ${name}" | tee -a "${log}"
  else
    echo "[FAIL] ${name} rc=${rc}  see ${log}" | tee -a "${log}"
    FAILED+=("${name}")
  fi
  return 0
}

run_one e01 python -m new_experiment.experiments.e01_prior_anatomy.run \
  "${COMMON[@]}" --output "${OUT}/e01"

run_one e02 python -m new_experiment.experiments.e02_surrogate_ranking.run \
  "${COMMON[@]}" --output "${OUT}/e02"

run_one e04 python -m new_experiment.experiments.e04_feasible_refinement.run \
  "${COMMON[@]}" --output "${OUT}/e04" --split test --task-end 1

run_one e05 python -m new_experiment.experiments.e05_infeasible_repair.run \
  "${COMMON[@]}" --output "${OUT}/e05" --split test --task-end 1

run_one e07 python -m new_experiment.experiments.e07_discretization.run \
  "${COMMON[@]}" --output "${OUT}/e07" --task-end 2

echo "===== SMOKE SUMMARY ====="
echo "logs: ${LOG}"
echo "out:  ${OUT}"
if ((${#FAILED[@]})); then
  echo "FAILED: ${FAILED[*]}"
  exit 1
fi
echo "all smoke OK"
exit 0
