#!/usr/bin/env bash
# After bank rebuild assemble succeeds: archive old cal/results, joint-calibrate, disc pilot.
set -eu
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW_EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRAG_ROOT="$(cd "${NEW_EXP}/.." && pwd)"
cd "${DRAG_ROOT}"
export PYTHONPATH="${DRAG_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

if [[ "${CONDA_DEFAULT_ENV:-}" != "wrs" ]] && [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate wrs
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
ARCH="${NEW_EXP}/datasets/cache/_archive_cal_${STAMP}"
mkdir -p "${ARCH}"

# Require assembled cohorts with task-level cohort_hash.
python - <<'PY'
from pathlib import Path
from new_experiment.common.results_io import load_json
from new_experiment.datasets.optimization_cohort_utils import assert_cohort_integrity
cache = Path("new_experiment/datasets/cache")
fc = load_json(cache / "feasible_costly.json")
ir = load_json(cache / "infeasible_repair.json")
part = load_json(cache / "parent_partition.json")
assert fc.get("protocol") == "opt_cohort_v2", fc.get("protocol")
assert fc.get("cohort_hash") and fc["cohort_hash"] == ir.get("cohort_hash")
assert_cohort_integrity(fc, ir, part)
print("cohort_ok", fc["cohort_hash"], "e04", len(fc["calibration"]), len(fc["test"]),
      "e05", len(ir["calibration"]), len(ir["test"]))
PY

if [[ -d "${NEW_EXP}/experiments/cal_joint/results_opt" ]]; then
  mv "${NEW_EXP}/experiments/cal_joint/results_opt" \
     "${NEW_EXP}/experiments/cal_joint/results_opt_pre_${STAMP}"
fi
if [[ -f "${NEW_EXP}/configs/experiment_calibrated.yaml" ]]; then
  cp "${NEW_EXP}/configs/experiment_calibrated.yaml" "${ARCH}/experiment_calibrated.yaml"
fi
for d in \
  "${NEW_EXP}/experiments/e04_feasible_refinement/results" \
  "${NEW_EXP}/experiments/e05_infeasible_repair/results" \
  "${NEW_EXP}/experiments/e04_feasible_refinement/results_disc_pilot_opt" \
  "${NEW_EXP}/experiments/e05_infeasible_repair/results_disc_pilot_opt"
do
  if [[ -d "${d}" ]]; then
    mv "${d}" "${d}_pre_${STAMP}"
  fi
done

echo "[after-banks] joint calibration"
CONFIG="${NEW_EXP}/configs/experiment_opt.yaml" \
OUT_CONFIG="${NEW_EXP}/configs/experiment_calibrated.yaml" \
OUT_DIR="${NEW_EXP}/experiments/cal_joint/results_opt" \
bash "${NEW_EXP}/scripts/run_cal_joint_fast.sh"

echo "[after-banks] discrimination pilot"
CONFIG="${NEW_EXP}/configs/experiment_calibrated.yaml" \
N_SEEDS=3 \
bash "${NEW_EXP}/scripts/run_disc_pilot.sh"

echo "[after-banks] DONE archive=${ARCH}"
