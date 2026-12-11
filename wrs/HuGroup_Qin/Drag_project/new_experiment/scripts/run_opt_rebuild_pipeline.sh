#!/usr/bin/env bash
# After opt parents are collected: archive old opt artifacts, build cohorts,
# joint-calibrate, then run the 3-seed discrimination pilot.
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
ARCH="${NEW_EXP}/datasets/cache/_archive_${STAMP}"
mkdir -p "${ARCH}"
for f in feasible_costly.json infeasible_repair.json parent_partition.json difficulty_thresholds.json; do
  if [[ -f "${NEW_EXP}/datasets/cache/${f}" ]]; then
    mv "${NEW_EXP}/datasets/cache/${f}" "${ARCH}/"
  fi
done
if [[ -d "${NEW_EXP}/experiments/cal_joint/results" ]]; then
  mv "${NEW_EXP}/experiments/cal_joint/results" "${NEW_EXP}/experiments/cal_joint/results_pre_opt_${STAMP}"
fi
if [[ -f "${NEW_EXP}/configs/experiment_calibrated.yaml" ]]; then
  cp "${NEW_EXP}/configs/experiment_calibrated.yaml" "${ARCH}/experiment_calibrated.yaml"
fi
for d in \
  "${NEW_EXP}/experiments/e04_feasible_refinement/results" \
  "${NEW_EXP}/experiments/e05_infeasible_repair/results" \
  "${NEW_EXP}/experiments/e04_feasible_refinement/results_disc_pilot" \
  "${NEW_EXP}/experiments/e05_infeasible_repair/results_disc_pilot"
do
  if [[ -d "${d}" ]]; then
    mv "${d}" "${d}_pre_opt_${STAMP}"
  fi
done

echo "[pipeline] build optimization cohorts (per-parent + watchdog)"
CONFIG="${NEW_EXP}/configs/experiment_opt.yaml" \
bash "${NEW_EXP}/scripts/run_opt_cohort_bank.sh"

echo "[pipeline] joint calibration"
CONFIG="${NEW_EXP}/configs/experiment_opt.yaml" \
OUT_CONFIG="${NEW_EXP}/configs/experiment_calibrated.yaml" \
OUT_DIR="${NEW_EXP}/experiments/cal_joint/results_opt" \
bash "${NEW_EXP}/scripts/run_cal_joint_fast.sh"

echo "[pipeline] discrimination pilot (3 seeds)"
CONFIG="${NEW_EXP}/configs/experiment_calibrated.yaml" \
N_SEEDS=3 \
bash "${NEW_EXP}/scripts/run_disc_pilot.sh"

echo "[pipeline] DONE archive=${ARCH}"
