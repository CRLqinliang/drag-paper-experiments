#!/usr/bin/env bash
# E04/E05 recalibration: frozen E02 scales, regime-specific grids, resume-safe.
# Does NOT move cohort/bank data. Old results_opt is left archived as-is.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW_EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRAG_ROOT="$(cd "${NEW_EXP}/.." && pwd)"
cd "${DRAG_ROOT}"

export PYTHONPATH="${DRAG_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

CONFIG="${CONFIG:-${NEW_EXP}/configs/experiment_opt.yaml}"
OUT_CONFIG="${OUT_CONFIG:-${NEW_EXP}/configs/experiment_calibrated.yaml}"
OUT_DIR="${OUT_DIR:-${NEW_EXP}/experiments/cal_joint/results_recalibration}"
LOG_DIR="${LOG_DIR:-${NEW_EXP}/logs/cal_recal_$(date +%Y%m%d_%H%M%S)}"
MAX_RETRIES="${MAX_RETRIES:-20}"
SLEEP_SEC="${SLEEP_SEC:-15}"
MEM_MIN_GB="${MEM_MIN_GB:-4}"
RSS_MAX_GB="${RSS_MAX_GB:-28}"
MEM_POLL_SEC="${MEM_POLL_SEC:-3}"
N_PARALLEL="${N_PARALLEL:-1}"
N_E04="${N_E04:-9}"
N_E05="${N_E05:-9}"

mkdir -p "${LOG_DIR}" "${OUT_DIR}"

if [[ -z "${CONDA_DEFAULT_ENV:-}" ]] || [[ "${CONDA_DEFAULT_ENV}" != "wrs" ]]; then
  if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
    conda activate wrs
  fi
fi

PY=(python -m new_experiment.experiments.cal_joint.run
  --config "${CONFIG}"
  --out-config "${OUT_CONFIG}"
  --output "${OUT_DIR}"
  --resume
)

mem_avail_gb() {
  awk '/MemAvailable:/ { printf "%.3f", $2 / 1024 / 1024; exit }' /proc/meminfo
}

rss_gb() {
  local pid="$1"
  local kb
  kb="$(awk '/^VmRSS:/ { print $2; exit }' "/proc/${pid}/status" 2>/dev/null || echo 0)"
  awk -v kb="${kb:-0}" 'BEGIN { printf "%.3f", kb / 1024 / 1024 }'
}

log_line() {
  local log="$1"
  shift
  local msg="[$(date '+%F %T')] $*"
  printf '%s\n' "${msg}" | tee -a "${log}"
}

kill_tree() {
  local pid="$1"
  local c
  for c in $(pgrep -P "${pid}" 2>/dev/null || true); do
    kill -TERM "${c}" 2>/dev/null || true
  done
  kill -TERM "${pid}" 2>/dev/null || true
  sleep 3
  for c in $(pgrep -P "${pid}" 2>/dev/null || true); do
    kill -KILL "${c}" 2>/dev/null || true
  done
  if kill -0 "${pid}" 2>/dev/null; then
    kill -KILL "${pid}" 2>/dev/null || true
  fi
}

run_with_retry() {
  local name="$1"
  shift
  local log="${LOG_DIR}/${name}.log"
  local attempt=1
  while (( attempt <= MAX_RETRIES )); do
    local avail
    avail="$(mem_avail_gb)"
    log_line "${log}" "${name} attempt ${attempt}/${MAX_RETRIES} MemAvailable=${avail}G RSS_MAX=${RSS_MAX_GB}G"

    local wait_i=0
    while awk -v a="${avail}" -v m="${MEM_MIN_GB}" 'BEGIN { exit !(a + 0 < m + 0) }'; do
      wait_i=$((wait_i + 1))
      if (( wait_i > 60 )); then
        log_line "${log}" "still low mem after waiting; giving up this attempt"
        break
      fi
      log_line "${log}" "MemAvailable=${avail}G < ${MEM_MIN_GB}G; wait ${SLEEP_SEC}s..."
      sleep "${SLEEP_SEC}"
      avail="$(mem_avail_gb)"
    done

    set +e
    "$@" >>"${log}" 2>&1 &
    local pid=$!
    local rc=0
    local reason=""
    while kill -0 "${pid}" 2>/dev/null; do
      avail="$(mem_avail_gb)"
      local rss
      rss="$(rss_gb "${pid}")"
      if awk -v a="${avail}" -v m="${MEM_MIN_GB}" 'BEGIN { exit !(a + 0 < m + 0) }'; then
        log_line "${log}" "LOW MEM MemAvailable=${avail}G (rss=${rss}G) — kill pid=${pid}"
        kill_tree "${pid}"
        wait "${pid}" 2>/dev/null
        rc=137
        reason="low_mem"
        break
      fi
      if awk -v r="${rss}" -v m="${RSS_MAX_GB}" 'BEGIN { exit !(r + 0 > m + 0) }'; then
        log_line "${log}" "HIGH RSS rss=${rss}G > ${RSS_MAX_GB}G — kill pid=${pid}"
        kill_tree "${pid}"
        wait "${pid}" 2>/dev/null
        rc=137
        reason="high_rss"
        break
      fi
      sleep "${MEM_POLL_SEC}"
    done
    if [[ -z "${reason}" ]]; then
      wait "${pid}"
      rc=$?
    fi
    set -e

    if (( rc == 0 )); then
      log_line "${log}" "${name} OK"
      return 0
    fi
    log_line "${log}" "${name} FAILED rc=${rc} reason=${reason:-none}; sleep ${SLEEP_SEC}s then resume..."
    sleep "${SLEEP_SEC}"
    attempt=$((attempt + 1))
  done
  log_line "${log}" "${name} gave up after ${MAX_RETRIES} attempts"
  return 1
}

ORCH="${LOG_DIR}/orchestrator.log"
log_line "${ORCH}" "log_dir=${LOG_DIR} OUT_DIR=${OUT_DIR}"
log_line "${ORCH}" "checking cohort files (read-only; never rebuild)"

for f in \
  "${NEW_EXP}/datasets/cache/feasible_costly.json" \
  "${NEW_EXP}/datasets/cache/infeasible_repair.json" \
  "${NEW_EXP}/datasets/cache/parent_partition.json" \
  "${NEW_EXP}/experiments/e02_surrogate_ranking/results/e02_scales.json"
do
  [[ -f "${f}" ]] || { log_line "${ORCH}" "missing ${f}"; exit 1; }
done

run_with_retry verify_e02_scales "${PY[@]}" --stage verify_e02_scales
run_with_retry split_tasks "${PY[@]}" --stage split_tasks

run_grid_stage() {
  local exp="$1"
  local stage="$2"
  local n="$3"
  local i
  for ((i=0; i<n; i++)); do
    local name="${exp}_${stage}_${i}"
    if ! run_with_retry "${name}" "${PY[@]}" --stage "${stage}" --config-start "${i}" --config-end "$((i+1))"; then
      return 1
    fi
  done
}

log_line "${ORCH}" "E04 screen/select/validate/finalize"
run_grid_stage e04 e04_screen "${N_E04}"
run_with_retry e04_select "${PY[@]}" --stage e04_select
run_grid_stage e04 e04_validate 2
run_with_retry e04_finalize "${PY[@]}" --stage e04_finalize

log_line "${ORCH}" "E05 screen/select/validate/finalize"
run_grid_stage e05 e05_screen "${N_E05}"
run_with_retry e05_select "${PY[@]}" --stage e05_select
run_grid_stage e05 e05_validate 2
run_with_retry e05_finalize "${PY[@]}" --stage e05_finalize

run_with_retry finalize_config "${PY[@]}" --stage finalize_config

python - <<PY | tee -a "${ORCH}"
from pathlib import Path
import json
out = Path("${OUT_DIR}")
def count(exp, stage):
    d = out / exp / f"{stage}_tasks"
    if not d.is_dir():
        return 0
    return sum(1 for p in d.rglob("*.json") if p.is_file())
print("trial_counts", {
    "e04_screen": count("e04","screen"),
    "e04_validate": count("e04","validate"),
    "e05_screen": count("e05","screen"),
    "e05_validate": count("e05","validate"),
})
man = out / "calibration_manifest.json"
if man.is_file():
    print("manifest", json.loads(man.read_text()))
PY

log_line "${ORCH}" "DONE -> ${OUT_CONFIG}"
