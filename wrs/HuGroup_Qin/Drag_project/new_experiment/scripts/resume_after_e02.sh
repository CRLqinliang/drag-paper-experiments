#!/usr/bin/env bash
# Resume domain rebuild after e01/e02 (one-step e03 removed).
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
STAGE_DIR="${NEW_EXP}/logs/domain_rebuild_20260801_205532/e01_e03_stage"
mkdir -p "${STAGE_DIR}"
printf '%s\n' "$(python -c "from new_experiment.common.config import load_config; print(load_config('${NEW_EXP}/configs/experiment_e01_e03.yaml').config_hash)")" > "${STAGE_DIR}/e03.done"
echo "[$(date)] skip removed one-step e03; continue pipeline" | tee -a "${LOG}"

python - <<PY
from new_experiment.common.cal_knobs import verify_e02_scales, DEFAULT_SCALE_FILE
from pathlib import Path
import shutil
src = Path("new_experiment/experiments/e02_surrogate_ranking/results/e02_scales.json")
assert src.is_file(), src
dst = Path(DEFAULT_SCALE_FILE)
if src.resolve() != dst.resolve():
    shutil.copy2(src, dst)
_, h = verify_e02_scales(dst)
print("frozen", dst, h)
PY

for stage in salvage banks cal pilot test; do
  echo "[$(date)] start ${stage}" | tee -a "${LOG}"
  STAGE="${stage}" bash "${NEW_EXP}/scripts/run_domain_rebuild.sh" >>"${LOG}" 2>&1
done
echo "[$(date)] FULL PIPELINE DONE" | tee -a "${LOG}"
