#!/usr/bin/env bash
# E08 quality (C*=1, G10) for bunny / big_screwer, same setup as Bottle:
# n_cal=20, n_test=40, n_curves=10, quality target=33.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/e08_objects_watchdog_$(date +%Y%m%d_%H%M%S)}"
STATUS="$LOG_DIR/status.json"
PIDF="$ROOT/ral_v2/logs/e08_objects_watchdog.pid"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/e08_objects_watchdog_latest.txt"

AVAIL_MIN_MB="${AVAIL_MIN_MB:-2048}"
POLL_S="${POLL_S:-5}"
BACKOFF_S="${BACKOFF_S:-15}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-400}"
MAX_NEW_TASKS="${MAX_NEW_TASKS:-1}"
QUALITY_TARGET_TASKS="${QUALITY_TARGET_TASKS:-33}"
CSTAR="${CSTAR:-1}"
N_CAL="${N_CAL:-20}"
N_TEST="${N_TEST:-40}"
N_CURVES="${N_CURVES:-10}"

if [[ -n "${OBJECTS_OVERRIDE:-}" ]]; then
  # shellcheck disable=SC2206
  OBJECTS=($OBJECTS_OVERRIDE)
else
  OBJECTS=(bunny big_screwer)
fi

exec 9>"$ROOT/ral_v2/logs/e08_objects_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] another e08 objects watchdog holds lock; exit"
  exit 0
fi
echo $$ >"$PIDF"
trap 'rm -f "$PIDF"' EXIT

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/watchdog.log"; }

mem_available_mb() {
  awk '/MemAvailable:/ {print int($2/1024); exit}' /proc/meminfo
}

kill_tree() {
  local pid="$1" c
  for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill -TERM "$c" 2>/dev/null || true; done
  kill -TERM "$pid" 2>/dev/null || true
  sleep 3
  for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill -KILL "$c" 2>/dev/null || true; done
  kill -KILL "$pid" 2>/dev/null || true
}

unverified_curves() {
  local pool="$1"
  "$PY" - "$pool" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "tasks.json"
n = 0
for t in json.load(open(p))["tasks"]:
    for c in t.get("candidates") or []:
        if c.get("traj_type") == "curve" and not c.get("live_verified"):
            n += 1
print(n)
PY
}

quality_done() {
  local file="$1"
  "$PY" - "$file" <<'PY'
import json, sys
from collections import defaultdict
path = sys.argv[1]
need = ["Min-J-C1", "Max-J-C1", "Random-C1", "Max-W1"]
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
    local avail; avail="$(mem_available_mb)"
    log "$name attempt=$attempt/$MAX_ATTEMPTS avail=${avail}MB"
    local wait_i=0
    while (( avail < AVAIL_MIN_MB )); do
      wait_i=$((wait_i+1))
      (( wait_i > 120 )) && break
      log "$name wait low-mem avail=${avail}MB"
      sleep "$BACKOFF_S"
      avail="$(mem_available_mb)"
    done
    set +e
    "$@" >>"$logf" 2>&1 &
    local pid=$! rc=0 reason=""
    while kill -0 "$pid" 2>/dev/null; do
      avail="$(mem_available_mb)"
      if (( avail < AVAIL_MIN_MB )); then
        log "$name LOW_MEM avail=${avail}MB — kill (will resume)"
        kill_tree "$pid"; wait "$pid" 2>/dev/null; rc=137; reason=low_mem; break
      fi
      sleep "$POLL_S"
    done
    if [[ -z "$reason" ]]; then wait "$pid"; rc=$?; fi
    set -e
    if (( rc == 0 )); then
      log "$name OK"; return 0
    fi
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

build_pool_if_needed() {
  local obj="$1"
  local pool="$ROOT/ral_v2/${obj}/e08_pool_fixed_m"
  local src="$ROOT/ral_v2/${obj}/e08_pool_scaled"
  local cfg="$ROOT/new_experiment/configs/experiment_ral_v2_${obj}.yaml"
  local need=$((N_CAL + N_TEST))
  if [[ -f "$pool/tasks.json" ]]; then
    local n nc
    n=$("$PY" -c "import json; print(len(json.load(open('$pool/tasks.json'))['tasks']))")
    nc=$("$PY" -c "import json; print(int(json.load(open('$pool/pool_manifest.json')).get('n_curves',0)))" 2>/dev/null || echo 0)
    if (( n >= need && nc >= N_CURVES )); then
      log "pool $obj already has $n tasks n_curves=$nc"
      return 0
    fi
    log "pool $obj n=$n n_curves=$nc; rebuild to n=$need n_curves=$N_CURVES"
    rm -rf "$pool"
  fi
  log "BUILD_POOL $obj n_cal=$N_CAL n_test=$N_TEST n_curves=$N_CURVES c_star=$CSTAR"
  mkdir -p "$pool"
  local extra=()
  if [[ -f "$src/tasks.json" ]]; then
    extra+=(--source-pool "$src")
  fi
  "$PY" -m new_experiment.experiments.e08_downstream_robot.build_pool \
    --object-id "$obj" \
    --config "$cfg" \
    --output "$pool" \
    --n-cal "$N_CAL" \
    --n-test "$N_TEST" \
    --n-curves "$N_CURVES" \
    --c-star "$CSTAR" \
    --seed 101 \
    "${extra[@]}" \
    >>"$LOG_DIR/build_pool_${obj}.out" 2>&1
}

verify_curves_object() {
  local obj="$1"
  local pool="$ROOT/ral_v2/${obj}/e08_pool_fixed_m"
  local stall=0 prev=-1
  while true; do
    local left; left=$(unverified_curves "$pool")
    write_status "${obj}_verify" "$left" 0 running
    log "PHASE $obj verify unverified_curves=$left"
    if (( left == 0 )); then
      write_status "${obj}_verify" 0 0 done
      break
    fi
    run_with_guard "${obj}_verify" \
      "$PY" -m new_experiment.experiments.e08_downstream_robot.verify_curves \
      --pool "$pool" --object-id "$obj" --max-curves "$N_CURVES" --max-new-tasks 1
    local rc=$?
    left=$(unverified_curves "$pool")
    if (( left == 0 )); then
      write_status "${obj}_verify" 0 0 done
      log "$obj verify done"
      break
    fi
    if (( rc == 0 && left == prev )); then
      stall=$((stall+1))
      if (( stall >= 3 )); then
        log "$obj verify stalled left=$left; stop"
        write_status "${obj}_verify" "$left" 0 stalled
        return 1
      fi
    else
      stall=0
    fi
    prev=$left
  done
}

run_quality_object() {
  local obj="$1"
  local pool="ral_v2/${obj}/e08_pool_fixed_m"
  local out="ral_v2/${obj}/results/e08_downstream_quality_full"
  local cfg="new_experiment/configs/experiment_ral_v2_${obj}.yaml"
  local rows="$ROOT/$out/e08_fixed_m_trials.jsonl"
  local E08_GROUPS="Min-J-C1,Max-J-C1,Random-C1,Max-W1"
  mkdir -p "$ROOT/$out"

  local stall=0 prev=-1
  while true; do
    local done_n; done_n=$(quality_done "$rows")
    write_status "${obj}_quality_c${CSTAR}" "$done_n" "$QUALITY_TARGET_TASKS" running
    log "PHASE $obj quality tasks_with_all4=$done_n target=$QUALITY_TARGET_TASKS"
    if (( done_n >= QUALITY_TARGET_TASKS )); then
      write_status "${obj}_quality_c${CSTAR}" "$done_n" "$QUALITY_TARGET_TASKS" done
      break
    fi
    run_with_guard "${obj}_quality_c${CSTAR}" \
      "$PY" -m new_experiment.experiments.e08_downstream_robot.run_fixed_m \
      --config "$cfg" --pool "$pool" --output "$out" --object-id "$obj" \
      --grasp-subsets G10 --action-types release \
      --groups "$E08_GROUPS" \
      --c-star "$CSTAR" --evaluation-objective quality \
      --skeleton-budget 0 --scan-cap 0 --skel-order heuristic \
      --n-replicates 1 \
      --rrt-max-time 12 --seed 101 --resume \
      --max-new-tasks "$MAX_NEW_TASKS"
    local rc=$?
    done_n=$(quality_done "$rows")
    if (( rc == 0 )); then
      log "$obj run_fixed_m exited 0 done=$done_n/$QUALITY_TARGET_TASKS"
      if (( done_n >= QUALITY_TARGET_TASKS )); then
        write_status "${obj}_quality_c${CSTAR}" "$done_n" "$QUALITY_TARGET_TASKS" done
        break
      fi
      stall=$((stall+1))
      if (( stall >= 3 )); then
        log "$obj pool appears exhausted at done=$done_n; stop"
        write_status "${obj}_quality_c${CSTAR}" "$done_n" "$QUALITY_TARGET_TASKS" pool_done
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
      log "$obj no progress for $stall cycles; stop"
      write_status "${obj}_quality_c${CSTAR}" "$done_n" "$QUALITY_TARGET_TASKS" stalled
      break
    fi
  done

  "$PY" -m new_experiment.experiments.e08_downstream_robot.analyze_quality \
    --rows "$rows" --output "$ROOT/$out/analysis" \
    --bootstrap 2000 --seed 101 --p-sweep 1,10,50 \
    >>"$LOG_DIR/analyze_${obj}.out" 2>&1 || true
}

log "=== E08 OBJECTS WATCHDOG START objects=${OBJECTS[*]} target=$QUALITY_TARGET_TASKS G10 C*=$CSTAR n_cal=$N_CAL n_test=$N_TEST n_curves=$N_CURVES ==="
log "log_dir=$LOG_DIR"

for obj in "${OBJECTS[@]}"; do
  build_pool_if_needed "$obj"
  verify_curves_object "$obj"
  run_quality_object "$obj"
done

write_status all all all complete
log "=== E08 OBJECTS WATCHDOG DONE ==="
