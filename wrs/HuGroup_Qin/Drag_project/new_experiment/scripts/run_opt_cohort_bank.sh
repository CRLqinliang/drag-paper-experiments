#!/usr/bin/env bash
# Per-parent opt cohort bank builder with resume + RSS/mem watchdog.
# Each parent runs in a fresh Python process so RSS cannot accumulate.
# Set N_PARALLEL=4 (default). Prefilter screens reference hard-pass first.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW_EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRAG_ROOT="$(cd "${NEW_EXP}/.." && pwd)"
cd "${DRAG_ROOT}"

export PYTHONPATH="${DRAG_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

CONFIG="${CONFIG:-${NEW_EXP}/configs/experiment_opt.yaml}"
BANK_DIR="${BANK_DIR:-${NEW_EXP}/datasets/cache/opt_candidate_bank}"
LOG_DIR="${LOG_DIR:-${NEW_EXP}/logs/opt_cohort_bank_$(date +%Y%m%d_%H%M%S)}"
MAX_RETRIES="${MAX_RETRIES:-20}"
SLEEP_SEC="${SLEEP_SEC:-15}"
MEM_MIN_GB="${MEM_MIN_GB:-4}"
RSS_MAX_GB="${RSS_MAX_GB:-18}"
MEM_POLL_SEC="${MEM_POLL_SEC:-3}"
N_PARALLEL="${N_PARALLEL:-4}"
STAGGER_SEC="${STAGGER_SEC:-20}"

mkdir -p "${LOG_DIR}" "${BANK_DIR}"
LOCK="${BANK_DIR}/.partition.lock"

if [[ -z "${CONDA_DEFAULT_ENV:-}" ]] || [[ "${CONDA_DEFAULT_ENV}" != "wrs" ]]; then
  if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
    conda activate wrs
  fi
fi

PY=(python -m new_experiment.datasets.build_optimization_cohorts
  --config "${CONFIG}"
  --bank-dir "${BANK_DIR}"
  --reuse-bank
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
    set +e

    if (( rc == 0 )); then
      log_line "${log}" "${name} OK"
      return 0
    fi
    if (( rc == 3 )); then
      log_line "${log}" "${name} UNUSABLE rc=3 (no HG-DP witness)"
      return 3
    fi
    log_line "${log}" "${name} FAILED rc=${rc} reason=${reason:-none}; sleep ${SLEEP_SEC}s then resume..."
    sleep "${SLEEP_SEC}"
    attempt=$((attempt + 1))
  done
  log_line "${log}" "${name} gave up after ${MAX_RETRIES} attempts"
  return 1
}

ORCH="${LOG_DIR}/orchestrator.log"
log_line "${ORCH}" "log_dir=${LOG_DIR} BANK_DIR=${BANK_DIR}"
log_line "${ORCH}" "N_PARALLEL=${N_PARALLEL} MEM_MIN_GB=${MEM_MIN_GB} RSS_MAX_GB=${RSS_MAX_GB}"

log_line "${ORCH}" "stage=partition"
if ! run_with_retry partition "${PY[@]}" --stage partition; then
  exit 1
fi

log_line "${ORCH}" "stage=prefilter (reference HG-DP screen)"
if ! run_with_retry prefilter "${PY[@]}" --stage prefilter; then
  exit 1
fi

declare -A JOB_META=()
declare -A INFLIGHT=()
declare -A DEFERRED=()
running=0
FAILED=0
REPLACE_FAILS=0

launch_one() {
  local idx="$1"
  local parent_id="$2"
  local name="bank_${idx}_${parent_id}"
  local rcfile="${LOG_DIR}/${name}.rc"
  rm -f "${rcfile}"
  log_line "${ORCH}" "launch ${name} (running→$((running + 1))/${N_PARALLEL})"
  (
    set +e
    run_with_retry "${name}" "${PY[@]}" --stage bank-one --parent-id "${parent_id}" --parent-index "${idx}"
    echo $? >"${rcfile}"
  ) &
  local jpid=$!
  JOB_META["${jpid}"]="${idx}|${parent_id}|${name}"
  INFLIGHT["${parent_id}"]=1
  running=$((running + 1))
}

reap_one() {
  local jpid="$1"
  local meta="${JOB_META[${jpid}]:-}"
  if [[ -z "${meta}" ]]; then
    return 0
  fi
  local idx parent_id name
  IFS='|' read -r idx parent_id name <<<"${meta}"
  set +e
  wait "${jpid}"
  set +e
  local rc=1
  if [[ -f "${LOG_DIR}/${name}.rc" ]]; then
    rc="$(cat "${LOG_DIR}/${name}.rc")"
  fi
  unset "JOB_META[${jpid}]"
  unset "INFLIGHT[${parent_id}]"
  running=$((running - 1))
  if (( rc == 0 )); then
    log_line "${ORCH}" "done ${name}"
    return 0
  fi
  if (( rc == 3 )); then
    reason="unusable"
    if [[ -f "${BANK_DIR}/${parent_id}.unusable.json" ]]; then
      reason="$(python -c "import json; print(json.load(open('${BANK_DIR}/${parent_id}.unusable.json')).get('reason','unusable'))")"
    fi
    log_line "${ORCH}" "replace unusable parent ${parent_id} (${reason})"
    # Serialize partition edits across parallel workers.
    if ! flock "${LOCK}" "${PY[@]}" --stage replace-parent --parent-id "${parent_id}" \
         >>"${LOG_DIR}/replace_${parent_id}.log" 2>&1; then
      # Out of spares (or transient failure): defer this parent, keep others moving.
      log_line "${ORCH}" "replace FAILED ${parent_id}; defer (need more parents)"
      DEFERRED["${parent_id}"]=1
      REPLACE_FAILS=$((REPLACE_FAILS + 1))
      return 0
    fi
    log_line "${ORCH}" "replace OK ${parent_id}"
    unset "DEFERRED[${parent_id}]" 2>/dev/null || true
    return 0
  fi
  log_line "${ORCH}" "FAILED ${name} rc=${rc}"
  FAILED=1
  return 1
}

idle_rounds=0
while (( FAILED == 0 )); do
  mapfile -t PENDING < <("${PY[@]}" --stage pending 2>>"${ORCH}")
  # Drop parents already in flight or deferred (no spare yet).
  FILTERED=()
  for pair in "${PENDING[@]+"${PENDING[@]}"}"; do
    p="${pair##* }"
    if [[ -n "${INFLIGHT[${p}]+x}" ]]; then
      continue
    fi
    if [[ -n "${DEFERRED[${p}]+x}" ]]; then
      continue
    fi
    FILTERED+=("${pair}")
  done

  while (( running < N_PARALLEL && ${#FILTERED[@]} > 0 )); do
    pair="${FILTERED[0]}"
    FILTERED=("${FILTERED[@]:1}")
    idx="${pair%% *}"
    parent_id="${pair##* }"
    launch_one "${idx}" "${parent_id}"
    if (( running < N_PARALLEL && ${#FILTERED[@]} > 0 )); then
      sleep "${STAGGER_SEC}"
    fi
  done

  if (( running == 0 )); then
    if (( ${#PENDING[@]} == 0 )); then
      break
    fi
    # Only deferred left, or need a spare refresh.
    if (( ${#FILTERED[@]} == 0 && ${#DEFERRED[@]} > 0 )); then
      idle_rounds=$((idle_rounds + 1))
      log_line "${ORCH}" "only deferred=${#DEFERRED[@]} pending=${#PENDING[@]} (idle_round=${idle_rounds}); waiting for new parents"
      if (( idle_rounds >= 3 )); then
        log_line "${ORCH}" "stop: need more opt parents before finishing e05 (deferred=${#DEFERRED[@]})"
        break
      fi
      # Retry deferred once in case parents.json grew.
      for d in "${!DEFERRED[@]}"; do
        unset "DEFERRED[${d}]"
      done
      sleep 30
      continue
    fi
    log_line "${ORCH}" "idle with pending=${#PENDING[@]} inflight=0; refresh"
    sleep 2
    continue
  fi

  idle_rounds=0
  set +e
  wait -n
  set +e

  # Reap every finished job.
  for jpid in "${!JOB_META[@]}"; do
    if ! kill -0 "${jpid}" 2>/dev/null; then
      if ! reap_one "${jpid}"; then
        break
      fi
    fi
  done
done

# Drain leftovers on hard failure.
if (( FAILED != 0 )); then
  for jpid in "${!JOB_META[@]}"; do
    kill_tree "${jpid}" 2>/dev/null || true
    wait "${jpid}" 2>/dev/null || true
  done
  mapfile -t STILL < <("${PY[@]}" --stage pending 2>>"${ORCH}")
  log_line "${ORCH}" "abort with still_pending=${#STILL[@]}"
  exit 1
fi

mapfile -t STILL < <("${PY[@]}" --stage pending 2>>"${ORCH}")
if (( ${#STILL[@]} > 0 )); then
  log_line "${ORCH}" "partial stop: still_pending=${#STILL[@]} replace_fails=${REPLACE_FAILS}"
  log_line "${ORCH}" "collect more opt parents then re-run this script"
  exit 2
fi

log_line "${ORCH}" "stage=assemble"
if ! run_with_retry assemble "${PY[@]}" --stage assemble; then
  exit 1
fi

log_line "${ORCH}" "DONE"
exit 0
