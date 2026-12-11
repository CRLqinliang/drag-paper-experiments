#!/usr/bin/env bash
# E08 quality watchdog: resume + recycle(75) + OOM/low-mem guard.
# Runs alone (flock). Keeps calling run_fixed_m --resume until pool done or target met.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/e08_quality_watchdog_$(date +%Y%m%d_%H%M%S)}"
STATUS="$LOG_DIR/status.json"
PIDF="$ROOT/ral_v2/logs/e08_quality_watchdog.pid"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/e08_quality_watchdog_latest.txt"

MEM_MIN_GB="${MEM_MIN_GB:-10}"
MEM_POLL_SEC="${MEM_POLL_SEC:-5}"
BACKOFF_S="${BACKOFF_S:-15}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-400}"
MAX_NEW_TASKS="${MAX_NEW_TASKS:-1}"
QUALITY_TARGET_TASKS="${QUALITY_TARGET_TASKS:-33}"
CSTAR="${CSTAR:-1}"

exec 9>"$ROOT/ral_v2/logs/e08_quality_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] another e08 quality watchdog holds lock; exit"
  exit 0
fi
echo $$ >"$PIDF"
trap 'rm -f "$PIDF"' EXIT

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/watchdog.log"; }

mem_avail_gb() {
  awk '/MemAvailable:/ { printf "%.3f", $2/1024/1024; exit }' /proc/meminfo
}
kill_tree() {
  local pid="$1" c
  for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill -TERM "$c" 2>/dev/null || true; done
  kill -TERM "$pid" 2>/dev/null || true
  sleep 3
  for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill -KILL "$c" 2>/dev/null || true; done
  kill -KILL "$pid" 2>/dev/null || true
}

quality_done() {
  local file="$1"
  "$PY" - "$file" <<'PY'
import json, sys
from collections import defaultdict
path = sys.argv[1]
need = ["Min-J-C1", "Max-J-C1", "Random-C1", "Max-W1"]
if "C2" in path or path.endswith("_c2"):
    need = ["Min-J-C2", "Max-J-C2", "Random-C2", "Max-W2"]
by = defaultdict(set)
try:
    lines = open(path)
except FileNotFoundError:
    print(0); raise SystemExit
for line in lines:
    if not line.strip():
        continue
    r = json.loads(line)
    tid = r.get("task_id") or r.get("endpoint_id")
    if tid is None:
        continue
    by[str(r.get("method"))].add(tid)
sets = [by[m] for m in need if m in by]
print(len(set.intersection(*sets)) if len(sets) == len(need) else 0)
PY
}

write_status() {
  "$PY" - "$STATUS" "$@" <<'PY'
import json, sys, time
path, phase, done, exp, note = sys.argv[1:6]
json.dump({
    "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "phase": phase, "done": int(done) if str(done).isdigit() else done,
    "expected": int(exp) if str(exp).isdigit() else exp, "note": note,
}, open(path, "w"), indent=2)
PY
}

run_with_guard() {
  local name="$1"; shift
  local attempt=1
  local logf="$LOG_DIR/${name}.out"
  while (( attempt <= MAX_ATTEMPTS )); do
    local avail; avail="$(mem_avail_gb)"
    log "$name attempt=$attempt/$MAX_ATTEMPTS avail=${avail}G"
    local wait_i=0
    while awk -v a="$avail" -v m="$MEM_MIN_GB" 'BEGIN{exit !(a+0 < m+0)}'; do
      wait_i=$((wait_i+1))
      (( wait_i > 120 )) && break
      log "$name wait low-mem avail=${avail}G"
      sleep "$BACKOFF_S"
      avail="$(mem_avail_gb)"
    done
    set +e
    "$@" >>"$logf" 2>&1 &
    local pid=$! rc=0 reason=""
    while kill -0 "$pid" 2>/dev/null; do
      avail="$(mem_avail_gb)"
      if awk -v a="$avail" -v m="$MEM_MIN_GB" 'BEGIN{exit !(a+0 < m+0)}'; then
        log "$name LOW_MEM avail=${avail}G — kill (will resume)"
        kill_tree "$pid"; wait "$pid" 2>/dev/null; rc=137; reason=low_mem; break
      fi
      sleep "$MEM_POLL_SEC"
    done
    if [[ -z "$reason" ]]; then wait "$pid"; rc=$?; fi
    set -e
    if (( rc == 0 )); then
      log "$name OK"; return 0
    fi
    # recycle batch or OOM / low-mem kill
    if (( rc == 75 || rc == 137 || rc == 9 )); then
      log "$name recycle rc=$rc reason=${reason:-none}"
      attempt=$((attempt+1))
      sleep "$BACKOFF_S"
      continue
    fi
    log "$name FAIL rc=$rc reason=${reason:-none}; sleep ${BACKOFF_S}s"
    sleep "$BACKOFF_S"
    attempt=$((attempt+1))
  done
  log "$name gave up"; return 1
}

# NOTE: do not name this GROUPS — bash reserves GROUPS as the GID array (often "1000").
if [[ "$CSTAR" == "1" ]]; then
  POOL=ral_v2/bottle/e08_pool_fixed_m
  OUT=ral_v2/bottle/results/e08_downstream_quality_full
  E08_GROUPS="Min-J-C1,Max-J-C1,Random-C1,Max-W1"
else
  POOL=ral_v2/bottle/e08_pool_cstar2_m
  [[ -f "$POOL/tasks.json" ]] || POOL=ral_v2/bottle/e08_pool_cstar2
  OUT=ral_v2/bottle/results/e08_downstream_quality_full_c2
  E08_GROUPS="Min-J-C2,Max-J-C2,Random-C2,Max-W2"
fi
CFG=new_experiment/configs/experiment_ral_v2_bottle.yaml
ROWS="$OUT/e08_fixed_m_trials.jsonl"

log "=== E08 QUALITY WATCHDOG START mem_min=${MEM_MIN_GB}G max_new=${MAX_NEW_TASKS} target=${QUALITY_TARGET_TASKS} ==="
log "log_dir=$LOG_DIR out=$OUT"

stall=0
prev=-1
while true; do
  done_n=$(quality_done "$ROWS")
  write_status quality_c${CSTAR} "$done_n" "$QUALITY_TARGET_TASKS" running
  log "PHASE quality tasks_with_all4=$done_n target=$QUALITY_TARGET_TASKS"
  if (( done_n >= QUALITY_TARGET_TASKS )); then
    write_status quality_c${CSTAR} "$done_n" "$QUALITY_TARGET_TASKS" done
    break
  fi
  run_with_guard quality_c${CSTAR} \
    "$PY" -m new_experiment.experiments.e08_downstream_robot.run_fixed_m \
    --config "$CFG" --pool "$POOL" --output "$OUT" --object-id bottle \
    --grasp-subsets G10 --action-types release \
    --groups "$E08_GROUPS" \
    --c-star "$CSTAR" --evaluation-objective quality \
    --skeleton-budget 0 --scan-cap 0 --skel-order heuristic \
    --n-replicates 1 \
    --rrt-max-time 12 --seed 101 --resume \
    --max-new-tasks "$MAX_NEW_TASKS"
  rc=$?
  done_n=$(quality_done "$ROWS")
  if (( rc == 0 )); then
    log "run_fixed_m exited 0 done=$done_n/$QUALITY_TARGET_TASKS"
    if (( done_n >= QUALITY_TARGET_TASKS )); then
      write_status quality_c${CSTAR} "$done_n" "$QUALITY_TARGET_TASKS" done
      break
    fi
    # Below target but worker exited 0: either pool exhausted or a bad argv.
    # Retry a few times; then mark pool_done.
    stall=$((stall+1))
    if (( stall >= 3 )); then
      log "pool appears exhausted at done=$done_n; stop"
      write_status quality_c${CSTAR} "$done_n" "$QUALITY_TARGET_TASKS" pool_done
      break
    fi
    sleep "$BACKOFF_S"
    continue
  fi
  if (( done_n == prev )); then
    stall=$((stall+1))
  else
    stall=0
  fi
  prev=$done_n
  if (( stall >= 8 )); then
    log "no progress for $stall cycles; stop"
    write_status quality_c${CSTAR} "$done_n" "$QUALITY_TARGET_TASKS" stalled
    break
  fi
done

"$PY" -m new_experiment.experiments.e08_downstream_robot.analyze_quality \
  --rows "$ROWS" --output "$OUT/analysis" \
  --bootstrap 2000 --seed 101 --p-sweep 1,10,50 \
  >>"$LOG_DIR/analyze.out" 2>&1 || true

write_status all all all complete
log "=== E08 QUALITY WATCHDOG DONE ==="
