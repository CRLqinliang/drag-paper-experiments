#!/usr/bin/env bash
# Domain-consistency rebuild: archive dirty artifacts, rebuild common pool,
# rerun E01–E03, salvage parents, rebuild banks/cohorts, recalibrate.
set -euo pipefail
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

STAGE="${STAGE:-all}"  # archive|pool|e01e03|salvage|banks|cal|pilot|test|all
STAMP="$(date +%Y%m%d_%H%M%S)"
ARCH="${NEW_EXP}/datasets/cache/_archive_domain_${STAMP}"
LOG_DIR="${NEW_EXP}/logs/domain_rebuild_${STAMP}"
mkdir -p "${LOG_DIR}"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG_DIR}/pipeline.log"; }

do_archive() {
  log "archive -> ${ARCH}"
  mkdir -p "${ARCH}"
  for f in feasible_costly.json infeasible_repair.json parent_partition.json difficulty_thresholds.json; do
    [[ -f "${NEW_EXP}/datasets/cache/${f}" ]] && mv "${NEW_EXP}/datasets/cache/${f}" "${ARCH}/"
  done
  if [[ -d "${NEW_EXP}/datasets/cache/common_pool" ]]; then
    # Keep task_ids.json; move candidate JSONs aside so build regenerates them.
    mkdir -p "${ARCH}/common_pool"
    # shellcheck disable=SC2086
    find "${NEW_EXP}/datasets/cache/common_pool" -maxdepth 1 -type f -name '*.json' ! -name 'task_ids.json' -exec mv {} "${ARCH}/common_pool/" \;
  fi
  if [[ -d "${NEW_EXP}/datasets/cache/opt_candidate_bank" ]]; then
    mv "${NEW_EXP}/datasets/cache/opt_candidate_bank" "${ARCH}/opt_candidate_bank"
  fi
  if [[ -d "${NEW_EXP}/experiments/cal_joint/results_recalibration" ]]; then
    mv "${NEW_EXP}/experiments/cal_joint/results_recalibration" \
      "${NEW_EXP}/experiments/cal_joint/results_recalibration_pre_domain_${STAMP}"
  fi
  if [[ -d "${NEW_EXP}/experiments/cal_joint/results_e04_pareto_cal" ]]; then
    mv "${NEW_EXP}/experiments/cal_joint/results_e04_pareto_cal" \
      "${NEW_EXP}/experiments/cal_joint/results_e04_pareto_cal_pre_domain_${STAMP}"
  fi
  for d in \
    "${NEW_EXP}/experiments/e01_prior_anatomy/results" \
    "${NEW_EXP}/experiments/e02_surrogate_ranking/results" \
    "${NEW_EXP}/experiments/e04_feasible_refinement/results" \
    "${NEW_EXP}/experiments/e05_infeasible_repair/results" \
    "${NEW_EXP}/experiments/visualization/broken_cache.json"
  do
    if [[ -e "${d}" ]]; then
      mv "${d}" "${d}_pre_domain_${STAMP}"
    fi
  done
  # Snapshot dirty parents before salvage filters them in place.
  if [[ -f "${NEW_EXP}/datasets/cache/opt_parents/parents.json" ]]; then
    cp -a "${NEW_EXP}/datasets/cache/opt_parents" "${ARCH}/opt_parents"
  fi
  log "archive done"
}

do_pool() {
  log "rebuild common pool"
  local cfg="${NEW_EXP}/configs/experiment_e01_e03.yaml"
  # Process in chunks until done.
  local done=0
  while (( done < 30 )); do
    python -m new_experiment.datasets.build_common_pool \
      --config "${cfg}" --chunk 2 --resume \
      2>&1 | tee -a "${LOG_DIR}/build_common_pool.log"
    done="$(python - <<PY
from pathlib import Path
from new_experiment.common.results_io import load_json
pool=Path("${NEW_EXP}/datasets/cache/common_pool")
tids=load_json(pool/"task_ids.json")["task_ids"]
print(sum(1 for t in tids if (pool/f"{t}.json").is_file()))
PY
)"
    log "pool tasks done=${done}/30"
  done
  python -m new_experiment.datasets.audit_domain --pool "${NEW_EXP}/datasets/cache/common_pool" \
    --json-out "${LOG_DIR}/audit_pool.json" | tee -a "${LOG_DIR}/audit_pool.log"
}

do_e01e03() {
  log "rerun e01–e03"
  STAGE_DIR="${LOG_DIR}/e01_e03_stage" \
  LOG_DIR="${LOG_DIR}/e01_e03" \
  bash "${NEW_EXP}/scripts/run_e01_e03_unified.sh" 2>&1 | tee -a "${LOG_DIR}/e01_e03_unified.log"
  # Freeze e02 scales into configs path used by cal_knobs.
  local scales="${NEW_EXP}/experiments/e02_surrogate_ranking/results/e02_scales.json"
  [[ -f "${scales}" ]]
  python - <<PY
from new_experiment.common.cal_knobs import e02_scale_hash, verify_e02_scales, DEFAULT_SCALE_FILE
from pathlib import Path
import shutil
src=Path("${scales}")
dst=Path(DEFAULT_SCALE_FILE)
if src.resolve()!=dst.resolve():
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
stats,h=verify_e02_scales(dst)
print("frozen", dst, "hash", h)
PY
}

do_salvage() {
  log "salvage opt parents"
  python -m new_experiment.datasets.salvage_optimization_parents \
    --n-parents 260 \
    2>&1 | tee -a "${LOG_DIR}/salvage_parents.log"
  python -m new_experiment.datasets.audit_domain \
    --parents "${NEW_EXP}/datasets/cache/opt_parents/parents.json" \
    --json-out "${LOG_DIR}/audit_parents.json"
}

do_banks() {
  log "rebuild banks + assemble cohorts"
  CONFIG="${NEW_EXP}/configs/experiment_opt.yaml" \
  N_PARALLEL="${N_PARALLEL:-4}" \
  RSS_MAX_GB="${RSS_MAX_GB:-18}" \
  bash "${NEW_EXP}/scripts/run_opt_cohort_bank.sh" 2>&1 | tee -a "${LOG_DIR}/banks.log"
  python -m new_experiment.datasets.audit_domain \
    --e04 "${NEW_EXP}/datasets/cache/feasible_costly.json" \
    --e05 "${NEW_EXP}/datasets/cache/infeasible_repair.json" \
    --json-out "${LOG_DIR}/audit_cohorts.json"
}

do_cal() {
  log "recalibrate e04/e05"
  CONFIG="${NEW_EXP}/configs/experiment_opt.yaml" \
  OUT_CONFIG="${NEW_EXP}/configs/experiment_calibrated.yaml" \
  OUT_DIR="${NEW_EXP}/experiments/cal_joint/results_recalibration" \
  bash "${NEW_EXP}/scripts/run_cal_joint_fast.sh" 2>&1 | tee -a "${LOG_DIR}/cal.log"
  CFG="${NEW_EXP}/configs/experiment_calibrated.yaml" \
  OUT="${NEW_EXP}/experiments/cal_joint/results_e04_pareto_cal" \
  START_STAGE=split_reuse \
  bash "${NEW_EXP}/scripts/run_e04_pareto_cal.sh" 2>&1 | tee -a "${LOG_DIR}/e04_pareto_cal.log"
}

do_pilot() {
  log "disc pilot"
  CONFIG="${NEW_EXP}/configs/experiment_calibrated.yaml" \
  N_SEEDS=3 \
  bash "${NEW_EXP}/scripts/run_disc_pilot.sh" 2>&1 | tee -a "${LOG_DIR}/pilot.log"
  python -m new_experiment.datasets.audit_domain \
    --results "${NEW_EXP}/experiments/e04_feasible_refinement/results_disc_pilot_recal/e04_rows.jsonl" \
    --results "${NEW_EXP}/experiments/e05_infeasible_repair/results_disc_pilot_recal/e05_rows.jsonl" \
    --json-out "${LOG_DIR}/audit_pilot.json"
}

do_test() {
  log "formal e04/e05 test"
  CONFIG="${NEW_EXP}/configs/experiment_calibrated_e04_pareto.yaml" \
  bash "${NEW_EXP}/scripts/run_e04_e05_test.sh" 2>&1 | tee -a "${LOG_DIR}/test.log"
  python -m new_experiment.datasets.audit_domain \
    --results "${NEW_EXP}/experiments/e04_feasible_refinement/results_test_pareto_50_k10/e04_rows.jsonl=1050" \
    --results "${NEW_EXP}/experiments/e05_infeasible_repair/results_test_pareto_config/e05_rows.jsonl=1800" \
    --json-out "${LOG_DIR}/audit_test.json"
}

case "${STAGE}" in
  archive) do_archive ;;
  pool) do_pool ;;
  e01e03) do_e01e03 ;;
  salvage) do_salvage ;;
  banks) do_banks ;;
  cal) do_cal ;;
  pilot) do_pilot ;;
  test) do_test ;;
  after_pool)
    do_e01e03
    do_salvage
    do_banks
    do_cal
    do_pilot
    do_test
    ;;
  all)
    do_archive
    do_pool
    do_e01e03
    do_salvage
    do_banks
    do_cal
    do_pilot
    do_test
    ;;
  *) echo "unknown STAGE=${STAGE}"; exit 2 ;;
esac

log "STAGE=${STAGE} DONE logs=${LOG_DIR}"
