#!/usr/bin/env bash
# E04 Pareto calibration with resume + RSS/mem watchdog.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW_EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRAG_ROOT="$(cd "${NEW_EXP}/.." && pwd)"
cd "${DRAG_ROOT}"

export PYTHONPATH="${DRAG_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

OUT="${OUT:-new_experiment/experiments/cal_joint/results_e04_pareto_cal}"
CFG="${CFG:-new_experiment/configs/experiment_calibrated.yaml}"
LOG_DIR="${LOG_DIR:-${NEW_EXP}/logs/e04_pareto_cal_$(date +%Y%m%d_%H%M%S)}"
MAX_RETRIES="${MAX_RETRIES:-40}"
SLEEP_SEC="${SLEEP_SEC:-15}"
MEM_MIN_GB="${MEM_MIN_GB:-4}"
RSS_MAX_GB="${RSS_MAX_GB:-28}"
MEM_POLL_SEC="${MEM_POLL_SEC:-3}"
START_STAGE="${START_STAGE:-split_reuse}"

mkdir -p "${LOG_DIR}"

if [[ -z "${CONDA_DEFAULT_ENV:-}" ]] || [[ "${CONDA_DEFAULT_ENV}" != "wrs" ]]; then
  if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
    conda activate wrs
  fi
fi

PY=(python -m new_experiment.experiments.cal_joint.e04_pareto_cal
  --config "${CFG}"
  --output "${OUT}"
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

STAGES=(
  split_reuse
  build_lambda_pool
  calibrate_lambda_pos
  langevin_pilot
  langevin_screen_lr_init
  langevin_screen_noise
  langevin_screen_clip
  hard_validate
  freeze
)

ORCH="${LOG_DIR}/orchestrator.log"
log_line "${ORCH}" "log_dir=${LOG_DIR} OUT=${OUT} RSS_MAX=${RSS_MAX_GB}G START_STAGE=${START_STAGE}"

skip=1
for stage in "${STAGES[@]}"; do
  if [[ "${stage}" == "${START_STAGE}" ]]; then
    skip=0
  fi
  if (( skip )); then
    continue
  fi
  if [[ "${stage}" == "freeze" ]]; then
    run_with_retry "${stage}" "${PY[@]}" --stage freeze \
      --out-config new_experiment/configs/experiment_calibrated_e04_pareto.yaml
  elif [[ "${stage}" == "build_lambda_pool" ]]; then
    run_with_retry "${stage}" bash new_experiment/scripts/run_e04_lambda_pool_sharded.sh
  elif [[ "${stage}" == "hard_validate" ]]; then
    run_with_retry "${stage}" bash new_experiment/scripts/run_e04_hard_validate_sharded.sh
  else
    run_with_retry "${stage}" "${PY[@]}" --stage "${stage}"
  fi
done

log_line "${ORCH}" "[done] E04 Pareto calibration -> ${OUT}"
