#!/usr/bin/env bash
# Equal-C*=1 full-path quality: budget 200, 3 Random trajectory draws.
set -euo pipefail

ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

MAX_RETRIES="${MAX_RETRIES:-120}"
SLEEP_SEC="${SLEEP_SEC:-10}"
MEM_MIN_GB="${MEM_MIN_GB:-4}"
RSS_MAX_GB="${RSS_MAX_GB:-22}"
MEM_POLL_SEC="${MEM_POLL_SEC:-4}"
OBJECTS="${OBJECTS:-bottle}"
LOG_DIR="${LOG_DIR:-${ROOT}/ral_v2/logs/e08_quality_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"

mem_avail_gb() {
  awk '/MemAvailable:/ { printf "%.3f", $2 / 1024 / 1024; exit }' /proc/meminfo
}

rss_gb() {
  local pid="$1" kb=0 p c rss_kb
  local queue=("$pid")
  while ((${#queue[@]})); do
    p="${queue[0]}"; queue=("${queue[@]:1}")
    rss_kb=$(awk '/^VmRSS:/ { print $2; exit }' "/proc/${p}/status" 2>/dev/null || true)
    kb=$((kb + ${rss_kb:-0}))
    for c in $(pgrep -P "$p" 2>/dev/null || true); do queue+=("$c"); done
  done
  awk -v kb="${kb:-0}" 'BEGIN { printf "%.3f", kb / 1024 / 1024 }'
}

kill_tree() {
  local pid="$1" c
  for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill -TERM "$c" 2>/dev/null || true; done
  kill -TERM "$pid" 2>/dev/null || true
  sleep 2
  for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill -KILL "$c" 2>/dev/null || true; done
  kill -KILL "$pid" 2>/dev/null || true
}

run_with_retry() {
  local name="$1"; shift
  local log="${LOG_DIR}/${name}.log" attempt=1
  while ((attempt <= MAX_RETRIES)); do
    local avail; avail="$(mem_avail_gb)"
    printf '[%s] %s attempt %d/%d MemAvailable=%sG\n' \
      "$(date '+%F %T')" "$name" "$attempt" "$MAX_RETRIES" "$avail" | tee -a "$log"
    set +e
    "$@" >>"$log" 2>&1 &
    local pid=$! rc=0 killed=0
    while kill -0 "$pid" 2>/dev/null; do
      avail="$(mem_avail_gb)"
      local rss; rss="$(rss_gb "$pid")"
      if awk -v a="$avail" -v m="$MEM_MIN_GB" 'BEGIN { exit !(a < m) }' \
        || awk -v r="$rss" -v m="$RSS_MAX_GB" 'BEGIN { exit !(r > m) }'; then
        printf '[%s] watchdog kill pid=%s rss=%sG available=%sG\n' \
          "$(date '+%F %T')" "$pid" "$rss" "$avail" | tee -a "$log"
        kill_tree "$pid"; wait "$pid" 2>/dev/null
        rc=137; killed=1; break
      fi
      sleep "$MEM_POLL_SEC"
    done
    if ((killed == 0)); then wait "$pid"; rc=$?; fi
    set -e
    if ((rc == 0)); then return 0; fi
    if ((rc != 75)); then sleep "$SLEEP_SEC"; fi
    attempt=$((attempt + 1))
  done
  return 1
}

run_object() {
  local object_id="$1" seed cfg pool out
  seed="$2"
  cfg="${ROOT}/new_experiment/configs/experiment_ral_v2_${object_id}.yaml"
  pool="${ROOT}/ral_v2/${object_id}/e08_pool_fixed_m"
  out="${ROOT}/ral_v2/${object_id}/results/e08_downstream_quality_b200"
  if [[ ! -f "${pool}/tasks.json" ]]; then
    echo "missing pool ${pool}" >&2
    return 1
  fi
  run_with_retry "${object_id}_plan" "$PY" \
    -m new_experiment.experiments.e08_downstream_robot.run_fixed_m \
    --config "$cfg" --pool "$pool" --output "$out" --object-id "$object_id" \
    --grasp-subsets G10 --action-types release \
    --groups Min-J-C1,Max-J-C1,Random-C1,Max-W1 \
    --c-star 1 --evaluation-objective quality \
    --skeleton-budget 200 --scan-cap 0 --n-replicates 3 \
    --rrt-max-time 12 --seed "$seed" --resume --max-new-tasks 1
  run_with_retry "${object_id}_analyze" "$PY" \
    -m new_experiment.experiments.e08_downstream_robot.analyze_quality \
    --rows "${out}/e08_fixed_m_trials.jsonl" --output "${out}/analysis" \
    --bootstrap 2000 --seed "$seed" --p-sweep 1,5,10,20,50,100,200
}

for object_id in $OBJECTS; do
  case "$object_id" in
    bottle) run_object bottle 101 ;;
    bunny) run_object bunny 202 ;;
    big_screwer) run_object big_screwer 303 ;;
    *) echo "unknown object: $object_id" >&2; exit 2 ;;
  esac
done
