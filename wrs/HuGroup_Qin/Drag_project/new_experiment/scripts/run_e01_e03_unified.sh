#!/usr/bin/env bash
# Archive + rescore + run e01–e03 under frozen experiment_e01_e03.yaml.
#
# Usage:
#   bash new_experiment/scripts/run_e01_e03_unified.sh
#   MEM_MIN_GB=6 RSS_MAX_GB=28 bash new_experiment/scripts/run_e01_e03_unified.sh
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW_EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRAG_ROOT="$(cd "${NEW_EXP}/.." && pwd)"
cd "${DRAG_ROOT}"

export PYTHONPATH="${DRAG_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

CONFIG="${CONFIG:-${NEW_EXP}/configs/experiment_e01_e03.yaml}"
POOL_DIR="${POOL_DIR:-${NEW_EXP}/datasets/cache/common_pool}"
MAX_RETRIES="${MAX_RETRIES:-30}"
SLEEP_SEC="${SLEEP_SEC:-15}"
MEM_MIN_GB="${MEM_MIN_GB:-6}"
RSS_MAX_GB="${RSS_MAX_GB:-28}"
MEM_POLL_SEC="${MEM_POLL_SEC:-3}"
N_TASKS="${N_TASKS:-30}"
LOG_DIR="${LOG_DIR:-${NEW_EXP}/logs/e01_e03_unified_$(date +%Y%m%d_%H%M%S)}"
STAGE_DIR="${STAGE_DIR:-${NEW_EXP}/logs/e01_e03_stage}"
mkdir -p "${LOG_DIR}" "${STAGE_DIR}"

if [[ -z "${CONDA_DEFAULT_ENV:-}" ]] || [[ "${CONDA_DEFAULT_ENV}" != "wrs" ]]; then
  if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
    conda activate wrs
  fi
fi

mem_avail_gb() {
  awk '/MemAvailable:/ { printf "%.3f", $2 / 1024 / 1024; exit }' /proc/meminfo
}
rss_gb() {
  local pid="$1" kb
  kb="$(awk '/^VmRSS:/ { print $2; exit }' "/proc/${pid}/status" 2>/dev/null || echo 0)"
  awk -v kb="${kb:-0}" 'BEGIN { printf "%.3f", kb / 1024 / 1024 }'
}
log_line() {
  local log="$1"; shift
  local msg="[$(date '+%F %T')] $*"
  printf '%s\n' "${msg}" | tee -a "${log}"
}
kill_tree() {
  local pid="$1" c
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
mark_done() { printf '%s\n' "$2" > "${STAGE_DIR}/$1.done"; }
is_done() {
  local f="${STAGE_DIR}/$1.done"
  [[ -f "${f}" ]] && [[ "$(cat "${f}")" == "$2" ]]
}

run_with_retry() {
  local name="$1"; shift
  local log="${LOG_DIR}/${name}.log"
  local attempt=1
  echo "======== ${name}  (log: ${log})  ========"
  while (( attempt <= MAX_RETRIES )); do
    local avail rss reason="" rc=0
    avail="$(mem_avail_gb)"
    log_line "${log}" "${name} attempt ${attempt}/${MAX_RETRIES} MemAvailable=${avail}G (min=${MEM_MIN_GB}G) RSS_MAX=${RSS_MAX_GB}G"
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
    while kill -0 "${pid}" 2>/dev/null; do
      avail="$(mem_avail_gb)"
      rss="$(rss_gb "${pid}")"
      if awk -v a="${avail}" -v m="${MEM_MIN_GB}" 'BEGIN { exit !(a + 0 < m + 0) }'; then
        log_line "${log}" "LOW MEM MemAvailable=${avail}G — killing pid=${pid}"
        kill_tree "${pid}"; wait "${pid}" 2>/dev/null; rc=137; reason="low_mem"; break
      fi
      if awk -v r="${rss}" -v m="${RSS_MAX_GB}" 'BEGIN { exit !(r + 0 > m + 0) }'; then
        log_line "${log}" "HIGH RSS rss=${rss}G — killing pid=${pid}"
        kill_tree "${pid}"; wait "${pid}" 2>/dev/null; rc=137; reason="high_rss"; break
      fi
      sleep "${MEM_POLL_SEC}"
    done
    if [[ -z "${reason}" ]]; then wait "${pid}"; rc=$?; fi
    set +e
    if (( rc == 0 )); then
      log_line "${log}" "${name} OK"
      return 0
    fi
    log_line "${log}" "${name} FAILED rc=${rc} reason=${reason:-none}; sleep ${SLEEP_SEC}s"
    sleep "${SLEEP_SEC}"
    attempt=$((attempt + 1))
  done
  log_line "${log}" "${name} gave up after ${MAX_RETRIES} attempts"
  return 1
}

CONFIG_HASH="$(python - <<PY
from new_experiment.common.config import load_config
print(load_config("${CONFIG}").config_hash)
PY
)"
echo "DRAG_ROOT=${DRAG_ROOT}"
echo "CONFIG=${CONFIG} hash=${CONFIG_HASH}"
echo "POOL_DIR=${POOL_DIR}"
echo "LOG_DIR=${LOG_DIR}"
echo "MEM_MIN_GB=${MEM_MIN_GB} RSS_MAX_GB=${RSS_MAX_GB}"

# 1) Archive old e01–e03 results if hash mismatch
archive_one() {
  local expdir="$1"
  local res="${expdir}/results"
  [[ -d "${res}" ]] || return 0
  local old_hash=""
  if [[ -f "${res}/e01_summary.json" ]]; then
    old_hash="$(python -c "import json; print(json.load(open('${res}/e01_summary.json')).get('config_hash',''))")"
  elif [[ -f "${res}/e02_macro.json" ]]; then
    old_hash="$(python -c "import json; d=json.load(open('${res}/e02_macro.json')); print(d.get('config_hash') or '')")"
  elif [[ -f "${res}/e03_summary.json" ]]; then
    old_hash="$(python -c "import json; print(json.load(open('${res}/e03_summary.json')).get('config_hash',''))")"
  fi
  if [[ -n "${old_hash}" && "${old_hash}" == "${CONFIG_HASH}" ]]; then
    echo "keep ${res} (hash match)"
    return 0
  fi
  local arch="${expdir}/results_archive_$(date +%Y%m%d_%H%M%S)"
  echo "archive ${res} -> ${arch} (old_hash=${old_hash:-none})"
  mv "${res}" "${arch}"
}

if ! is_done archive "${CONFIG_HASH}"; then
  archive_one "${NEW_EXP}/experiments/e01_prior_anatomy"
  archive_one "${NEW_EXP}/experiments/e02_surrogate_ranking"
  mark_done archive "${CONFIG_HASH}"
fi

# 2) Surrogate rescore per task
for ((i=0; i<N_TASKS; i++)); do
  key="surr_${i}"
  if is_done "${key}" "${CONFIG_HASH}"; then
    continue
  fi
  j=$((i+1))
  run_with_retry "${key}" python -m new_experiment.datasets.rescore_pool_surrogates \
    --config "${CONFIG}" --pool-dir "${POOL_DIR}" \
    --task-start "${i}" --task-end "${j}" || exit 1
  mark_done "${key}" "${CONFIG_HASH}"
done

# 3) HG-DP rescore per task
for ((i=0; i<N_TASKS; i++)); do
  key="hgdp_${i}"
  if is_done "${key}" "${CONFIG_HASH}"; then
    continue
  fi
  j=$((i+1))
  run_with_retry "${key}" python -m new_experiment.datasets.rescore_pool_hgdp \
    --config "${CONFIG}" --pool-dir "${POOL_DIR}" \
    --task-start "${i}" --task-end "${j}" || exit 1
  mark_done "${key}" "${CONFIG_HASH}"
done

# 4) Provenance gate
if ! is_done provenance "${CONFIG_HASH}"; then
  run_with_retry provenance python -m new_experiment.datasets.assert_pool_provenance \
    --config "${CONFIG}" --pool-dir "${POOL_DIR}" --write || exit 1
  mark_done provenance "${CONFIG_HASH}"
fi

# 5) Experiments (e03 one-step gradient direction removed)
for exp in e01 e02; do
  if is_done "${exp}" "${CONFIG_HASH}"; then
    echo "skip ${exp} (done)"
    continue
  fi
  case "${exp}" in
    e01) mod=new_experiment.experiments.e01_prior_anatomy.run ;;
    e02) mod=new_experiment.experiments.e02_surrogate_ranking.run ;;
  esac
  run_with_retry "${exp}" python -m "${mod}" --config "${CONFIG}" --resume || exit 1
  mark_done "${exp}" "${CONFIG_HASH}"
done

echo "======== e01–e02 unified DONE ========"
echo "logs: ${LOG_DIR}"
exit 0
