#!/usr/bin/env bash
# Poll bank orchestrator log; on DONE run calibration+pilot chain.
set -u
NEW_EXP="$(cd "$(dirname "$0")/.." && pwd)"
DRAG_ROOT="$(cd "${NEW_EXP}/.." && pwd)"
cd "${DRAG_ROOT}"
export PYTHONPATH="${DRAG_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

LOG_DIR="${1:-}"
if [[ -z "${LOG_DIR}" ]]; then
  LOG_DIR="$(ls -td "${NEW_EXP}"/logs/opt_cohort_bank_fix_* 2>/dev/null | head -1 || true)"
fi
if [[ -z "${LOG_DIR}" || ! -d "${LOG_DIR}" ]]; then
  echo "no LOG_DIR"; exit 1
fi
ORCH="${LOG_DIR}/orchestrator.log"
echo "watching ${ORCH}"
while true; do
  if [[ -f "${ORCH}" ]] && grep -qE '\] DONE$' "${ORCH}"; then
    echo "bank DONE"
    break
  fi
  if [[ -f "${ORCH}" ]] && grep -qE 'abort with|partial stop:|stop: need more' "${ORCH}"; then
    echo "bank FAILED; see ${ORCH}"
    tail -40 "${ORCH}"
    exit 2
  fi
  sleep 120
done
bash "${NEW_EXP}/scripts/run_after_opt_banks.sh"
