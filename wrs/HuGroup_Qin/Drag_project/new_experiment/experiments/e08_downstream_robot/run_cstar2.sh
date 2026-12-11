#!/usr/bin/env bash
# E08 C*=2 watchdog: resume jsonl + RSS kill + process recycle (exit 75).
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

MAX_RETRIES="${MAX_RETRIES:-80}"
SLEEP_SEC="${SLEEP_SEC:-10}"
MEM_MIN_GB="${MEM_MIN_GB:-4}"
RSS_MAX_GB="${RSS_MAX_GB:-22}"
MEM_POLL_SEC="${MEM_POLL_SEC:-4}"
LOG_DIR="${LOG_DIR:-${ROOT}/ral_v2/logs/e08_cstar2_watchdog_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}"

mem_avail_gb() {
  awk '/MemAvailable:/ { printf "%.3f", $2 / 1024 / 1024; exit }' /proc/meminfo
}
rss_gb() {
  local pid="$1" kb=0 p c
  local queue=("${pid}")
  while ((${#queue[@]})); do
    p="${queue[0]}"; queue=("${queue[@]:1}")
    kb=$((kb + $(awk '/^VmRSS:/ { print $2; exit }' "/proc/${p}/status" 2>/dev/null || echo 0)))
    for c in $(pgrep -P "${p}" 2>/dev/null || true); do
      queue+=("${c}")
    done
  done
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
  sleep 2
  for c in $(pgrep -P "${pid}" 2>/dev/null || true); do
    kill -KILL "${c}" 2>/dev/null || true
  done
  kill -KILL "${pid}" 2>/dev/null || true
}

run_with_retry() {
  local name="$1"; shift
  local log="${LOG_DIR}/${name}.log"
  local attempt=1
  while (( attempt <= MAX_RETRIES )); do
    local avail; avail="$(mem_avail_gb)"
    log_line "${log}" "${name} attempt ${attempt}/${MAX_RETRIES} MemAvailable=${avail}G RSS_MAX=${RSS_MAX_GB}G"
    local wait_i=0
    while awk -v a="${avail}" -v m="${MEM_MIN_GB}" 'BEGIN { exit !(a + 0 < m + 0) }'; do
      wait_i=$((wait_i + 1))
      if (( wait_i > 60 )); then break; fi
      log_line "${log}" "low mem ${avail}G; wait ${SLEEP_SEC}s"
      sleep "${SLEEP_SEC}"
      avail="$(mem_avail_gb)"
    done
    set +e
    "$@" >>"${log}" 2>&1 &
    local pid=$! rc=0 reason=""
    while kill -0 "${pid}" 2>/dev/null; do
      avail="$(mem_avail_gb)"
      local rss; rss="$(rss_gb "${pid}")"
      if awk -v a="${avail}" -v m="${MEM_MIN_GB}" 'BEGIN { exit !(a + 0 < m + 0) }'; then
        log_line "${log}" "LOW MEM avail=${avail}G rss=${rss}G — kill ${pid}"
        kill_tree "${pid}"; wait "${pid}" 2>/dev/null; rc=137; reason="low_mem"; break
      fi
      if awk -v r="${rss}" -v m="${RSS_MAX_GB}" 'BEGIN { exit !(r + 0 > m + 0) }'; then
        log_line "${log}" "HIGH RSS rss=${rss}G > ${RSS_MAX_GB}G — kill ${pid}"
        kill_tree "${pid}"; wait "${pid}" 2>/dev/null; rc=137; reason="high_rss"; break
      fi
      sleep "${MEM_POLL_SEC}"
    done
    if [[ -z "${reason}" ]]; then wait "${pid}"; rc=$?; fi
    set -e
    if (( rc == 0 )); then
      log_line "${log}" "${name} OK"; return 0
    fi
    if (( rc == 75 )); then
      log_line "${log}" "${name} recycle rc=75; continue"
      attempt=$((attempt + 1)); continue
    fi
    log_line "${log}" "${name} FAILED rc=${rc} reason=${reason:-none}; sleep ${SLEEP_SEC}s"
    sleep "${SLEEP_SEC}"
    attempt=$((attempt + 1))
  done
  log_line "${log}" "${name} gave up"; return 1
}

run_object () {
  local oid="$1" cfg="$2" seed="$3"
  local old="${ROOT}/ral_v2/${oid}/e08_pool_scaled/tasks.json"
  local pool="${ROOT}/ral_v2/${oid}/e08_pool_cstar2"
  local out="${ROOT}/ral_v2/${oid}/results/e08_cstar2"
  mkdir -p "${out}"
  if [[ ! -f "${pool}/tasks.json" ]]; then
    run_with_retry "${oid}_pool" "$PY" -m new_experiment.experiments.e08_downstream_robot.build_pool \
      --object-id "$oid" --config "$cfg" --output "$pool" \
      --n-cal 20 --n-test 40 --n-curves 4 --seed "$seed" \
      --c-star 2 --exclude-pool "$old"
  fi
  run_with_retry "${oid}_verify" "$PY" -m new_experiment.experiments.e08_downstream_robot.verify_curves \
    --pool "$pool" --object-id "$oid" --max-curves 2
  run_with_retry "${oid}_plan" "$PY" -m new_experiment.experiments.e08_downstream_robot.run \
    --mode breadth --config "$cfg" --pool "$pool" --output "$out" \
    --grasp-subsets G10,G20,G40 --action-types regrasp \
    --groups Min-J-C2,Random-C2,P10,P50,P90 \
    --c-star 2 --skip-dense-drag --rrt-max-time 12 --seed "$seed" \
    --resume --max-new-tasks 1 --reload-robot-every 1
  run_with_retry "${oid}_analyze" "$PY" -m new_experiment.experiments.e08_downstream_robot.analyze \
    --rows "${out}/e08_breadth_rows.csv" --output "${out}/analysis" --bootstrap 1000 --seed "$seed"
  "$PY" -m new_experiment.experiments.e08_downstream_robot.plot \
    --summary "${out}/analysis/e08_success_summary.json" --output "${out}/analysis" || true
}

ORCH="${LOG_DIR}/orchestrator.log"
log_line "${ORCH}" "start RSS_MAX=${RSS_MAX_GB}G MEM_MIN=${MEM_MIN_GB}G"
run_object bottle "${ROOT}/new_experiment/configs/experiment_ral_v2_bottle.yaml" 101
run_object bunny "${ROOT}/new_experiment/configs/experiment_ral_v2_bunny.yaml" 202
run_object big_screwer "${ROOT}/new_experiment/configs/experiment_ral_v2_big_screwer.yaml" 303
log_line "${ORCH}" "ALL CSTAR2 DONE"
echo "ALL CSTAR2 DONE"
