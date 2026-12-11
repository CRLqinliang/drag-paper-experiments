#!/usr/bin/env bash
# Resume domain rebuild from banks onward (after hot-swap / speedups).
set -eu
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

LOG="${NEW_EXP}/logs/domain_rebuild_chain.log"
export N_PARALLEL="${N_PARALLEL:-4}"
export RSS_MAX_GB="${RSS_MAX_GB:-18}"

echo "[$(date)] resume from banks N_PARALLEL=${N_PARALLEL} RSS_MAX=${RSS_MAX_GB}" | tee -a "${LOG}"
for stage in banks cal pilot test; do
  echo "[$(date)] start ${stage}" | tee -a "${LOG}"
  STAGE="${stage}" bash "${NEW_EXP}/scripts/run_domain_rebuild.sh" >>"${LOG}" 2>&1
done
echo "[$(date)] FULL PIPELINE DONE" | tee -a "${LOG}"
