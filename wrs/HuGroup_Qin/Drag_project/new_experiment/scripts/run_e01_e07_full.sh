#!/usr/bin/env bash
# Full pilot run of e04, e05, and e07 with auto-resume after OOM / crash / low memory.
# e01–e03 must use: bash new_experiment/scripts/run_e01_e03_unified.sh
#
# Usage (from anywhere):
#   bash new_experiment/scripts/run_e01_e07_full.sh
#   MAX_RETRIES=20 bash new_experiment/scripts/run_e01_e07_full.sh
#   ONLY=e04,e05 bash new_experiment/scripts/run_e01_e07_full.sh
#   SKIP=e07 bash new_experiment/scripts/run_e01_e07_full.sh
#   MEM_MIN_GB=3 RSS_MAX_GB=45 bash new_experiment/scripts/run_e01_e07_full.sh
#
# Notes:
# - Relies on each experiment's default --resume (JSONL checkpoint).
# - e04/e05 use --split (default test).
# - Watchdog kills the experiment if EITHER:
#     MemAvailable < MEM_MIN_GB   (default 3 GiB), OR
#     process RSS   > RSS_MAX_GB  (default 45 GiB)
#   RSS limit is required when swap would otherwise keep MemAvailable high
#   until the kernel OOM-killer fires too late.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW_EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRAG_ROOT="$(cd "${NEW_EXP}/.." && pwd)"
cd "${DRAG_ROOT}"

export PYTHONPATH="${DRAG_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

CONFIG="${CONFIG:-${NEW_EXP}/configs/experiment_calibrated.yaml}"
MAX_RETRIES="${MAX_RETRIES:-30}"
SLEEP_SEC="${SLEEP_SEC:-15}"
MEM_MIN_GB="${MEM_MIN_GB:-3}"
RSS_MAX_GB="${RSS_MAX_GB:-45}"
MEM_POLL_SEC="${MEM_POLL_SEC:-3}"
# Default: e04/e05 test; e01–e03 live in run_e01_e03_unified.sh only.
SKIP="${SKIP:-e07}"
SPLIT="${SPLIT:-test}"
LOG_DIR="${LOG_DIR:-${NEW_EXP}/logs/full_run_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}"

ALLOWED="e04,e05,e07"
if [[ -n "${ONLY:-}" ]]; then
  for name in ${ONLY//,/ }; do
    if [[ ",${ALLOWED}," != *",${name},"* ]]; then
      echo "ERROR: ${name} is not supported here; use run_e01_e03_unified.sh for e01–e03" >&2
      exit 2
    fi
  done
fi

# Optional conda
if [[ -z "${CONDA_DEFAULT_ENV:-}" ]] || [[ "${CONDA_DEFAULT_ENV}" != "wrs" ]]; then
  if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
    conda activate wrs
  fi
fi

ONLY="${ONLY:-}"

should_run() {
  local name="$1"
  if [[ -n "${ONLY}" ]]; then
    [[ ",${ONLY}," == *",${name},"* ]] || return 1
  fi
  if [[ -n "${SKIP}" ]]; then
    [[ ",${SKIP}," == *",${name},"* ]] && return 1
  fi
  return 0
}

mem_avail_gb() {
  awk '/MemAvailable:/ { printf "%.3f", $2 / 1024 / 1024; exit }' /proc/meminfo
}

# Process RSS in GiB (0 if pid gone).
rss_gb() {
  local pid="$1"
  local kb
  kb="$(awk '/^VmRSS:/ { print $2; exit }' "/proc/${pid}/status" 2>/dev/null || echo 0)"
  awk -v kb="${kb:-0}" 'BEGIN { printf "%.3f", kb / 1024 / 1024 }'
}

log_line() {
  # Append to experiment log and echo to stdout (script stdout should be
  # line-buffered / stdbuf -oL when launched under nohup).
  local log="$1"
  shift
  local msg="[$(date '+%F %T')] $*"
  printf '%s\n' "${msg}" | tee -a "${log}"
}

kill_tree() {
  local pid="$1"
  local c
  # Children first, then parent.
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
  echo "======== ${name}  (log: ${log})  ========"
  while (( attempt <= MAX_RETRIES )); do
    local avail rss
    avail="$(mem_avail_gb)"
    log_line "${log}" "${name} attempt ${attempt}/${MAX_RETRIES} MemAvailable=${avail}G (min=${MEM_MIN_GB}G) RSS_MAX=${RSS_MAX_GB}G"

    # Wait for memory to recover before starting.
    local wait_i=0
    while awk -v a="${avail}" -v m="${MEM_MIN_GB}" 'BEGIN { exit !(a + 0 < m + 0) }'; do
      wait_i=$((wait_i + 1))
      if (( wait_i > 60 )); then
        log_line "${log}" "still low mem after waiting; giving up this attempt"
        break
      fi
      log_line "${log}" "MemAvailable=${avail}G < ${MEM_MIN_GB}G; wait ${SLEEP_SEC}s before start..."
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
      rss="$(rss_gb "${pid}")"
      if awk -v a="${avail}" -v m="${MEM_MIN_GB}" 'BEGIN { exit !(a + 0 < m + 0) }'; then
        log_line "${log}" "LOW MEM MemAvailable=${avail}G < ${MEM_MIN_GB}G (rss=${rss}G) — killing pid=${pid}"
        kill_tree "${pid}"
        wait "${pid}" 2>/dev/null
        rc=137
        reason="low_mem"
        break
      fi
      if awk -v r="${rss}" -v m="${RSS_MAX_GB}" 'BEGIN { exit !(r + 0 > m + 0) }'; then
        log_line "${log}" "HIGH RSS rss=${rss}G > ${RSS_MAX_GB}G (MemAvailable=${avail}G) — killing pid=${pid}"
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
    set +e

    if (( rc == 0 )); then
      log_line "${log}" "${name} OK"
      return 0
    fi
    if [[ "${reason}" == "low_mem" || "${reason}" == "high_rss" ]]; then
      log_line "${log}" "${name} preempted by watchdog (${reason}) rc=${rc}; sleep ${SLEEP_SEC}s then resume..."
    elif (( rc == 137 || rc == 9 )); then
      log_line "${log}" "${name} FAILED rc=${rc} (OOM-like); sleep ${SLEEP_SEC}s then resume..."
    else
      log_line "${log}" "${name} FAILED rc=${rc}; sleep ${SLEEP_SEC}s then resume..."
    fi
    sleep "${SLEEP_SEC}"
    attempt=$((attempt + 1))
  done
  log_line "${log}" "${name} gave up after ${MAX_RETRIES} attempts"
  return 1
}

PY=(python -m)
COMMON=(--config "${CONFIG}" --resume)

echo "DRAG_ROOT=${DRAG_ROOT}"
echo "CONFIG=${CONFIG}"
echo "LOG_DIR=${LOG_DIR}"
echo "MAX_RETRIES=${MAX_RETRIES}"
echo "MEM_MIN_GB=${MEM_MIN_GB}  RSS_MAX_GB=${RSS_MAX_GB}  MEM_POLL_SEC=${MEM_POLL_SEC}"
echo "conda=${CONDA_DEFAULT_ENV:-none}"

FAILED=()

if should_run e04; then
  run_with_retry e04 "${PY[@]}" new_experiment.experiments.e04_feasible_refinement.run "${COMMON[@]}" --split "${SPLIT}" \
    || FAILED+=(e04)
fi
if should_run e05; then
  run_with_retry e05 "${PY[@]}" new_experiment.experiments.e05_infeasible_repair.run "${COMMON[@]}" --split "${SPLIT}" \
    || FAILED+=(e05)
fi
if should_run e07; then
  run_with_retry e07 "${PY[@]}" new_experiment.experiments.e07_discretization.run "${COMMON[@]}" \
    || FAILED+=(e07)
fi

echo "======== DONE ========"
echo "logs: ${LOG_DIR}"
if ((${#FAILED[@]})); then
  echo "FAILED: ${FAILED[*]}"
  exit 1
fi
echo "all requested experiments finished"
exit 0
