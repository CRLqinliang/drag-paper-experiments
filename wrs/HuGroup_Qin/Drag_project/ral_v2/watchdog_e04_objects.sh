#!/usr/bin/env bash
# E04 repair watchdog for one or more objects (resume + avail<2GB).
# Usage: OBJECTS_OVERRIDE="bunny big_screwer" bash watchdog_e04_objects.sh
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/e04_objects_watchdog_$(date +%Y%m%d_%H%M%S)}"
STATUS="$LOG_DIR/status.json"
PIDF="$ROOT/ral_v2/logs/e04_objects_watchdog.pid"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/e04_objects_watchdog_latest.txt"

AVAIL_MIN_MB="${AVAIL_MIN_MB:-2048}"
POLL_S="${POLL_S:-5}"
BACKOFF_S="${BACKOFF_S:-12}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-400}"
MAX_NEW_REPAIR="${MAX_NEW_REPAIR:-3}"

if [[ -n "${OBJECTS_OVERRIDE:-}" ]]; then
  # shellcheck disable=SC2206
  OBJECTS=($OBJECTS_OVERRIDE)
else
  OBJECTS=(bunny big_screwer)
fi

# repair_test size from protocol: bottle=50, others=20
n_test_for() {
  case "$1" in
    bottle) echo 50 ;;
    *) echo 20 ;;
  esac
}

exec 9>"$ROOT/ral_v2/logs/e04_objects_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] another e04 objects watchdog holds lock; exit"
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

count_jsonl_method() {
  local file="$1" split="$2"; shift 2
  "$PY" - "$file" "$split" "$@" <<'PY'
import json, sys
path, split, *methods = sys.argv[1:]
methods = set(methods)
n = 0
try:
    f = open(path)
except FileNotFoundError:
    print(0); raise SystemExit
for line in f:
    if not line.strip():
        continue
    r = json.loads(line)
    m = r.get("method")
    if m == "cma_hard_lex":
        m = "cma_hard"
    if r.get("split") == split and m in methods:
        n += 1
print(n)
PY
}

write_status() {
  "$PY" - "$STATUS" "$@" <<'PY'
import json, sys, time
path, phase, done, exp, note = sys.argv[1:6]
json.dump({
    "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "phase": phase, "done": int(done), "expected": int(exp), "note": note,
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
      (( wait_i > 180 )) && break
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
        log "$name LOW_MEM avail=${avail}MB — kill"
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
      attempt=$((attempt+1)); continue
    fi
    log "$name FAIL rc=$rc reason=${reason:-none}; sleep ${BACKOFF_S}s"
    sleep "$BACKOFF_S"
    attempt=$((attempt+1))
  done
  log "$name gave up"; return 1
}

phase_e04_methods() {
  local obj="$1" name="$2"; shift 2
  local out="$ROOT/ral_v2/${obj}/results/RAL_E04_scalar"
  local n_tasks; n_tasks=$(n_test_for "$obj")
  local exp=$((n_tasks * 3))  # seeds
  mkdir -p "$out"
  while true; do
    local done; done=$(count_jsonl_method "$out/trials.jsonl" repair_test "$@")
    local n_m=$#
    local target=$((exp * n_m))
    write_status "${obj}_${name}" "$done" "$target" running
    log "PHASE $obj/$name $done/$target methods=$*"
    (( done >= target )) && { write_status "${obj}_${name}" "$done" "$target" done; return 0; }
    run_with_guard "${obj}_${name}" \
      "$PY" -m new_experiment.ral_v2.refinement_run \
      --object-id "$obj" --cohort-kind repair --split test \
      --methods "$@" \
      --out-dir "$out" --resume --max-new-trials "$MAX_NEW_REPAIR"
  done
}

log "=== E04 OBJECTS WATCHDOG START objects=${OBJECTS[*]} avail_min=${AVAIL_MIN_MB}MB ==="
log "log_dir=$LOG_DIR"

for obj in "${OBJECTS[@]}"; do
  phase_e04_methods "$obj" e04_soft_obj cma_j_pos cma_j_esdp_without_beta cma_j_best cma_j_sum cma_j_esdp
  phase_e04_methods "$obj" e04_opt cma_j_esdp langevin_j_esdp random_j_esdp
  phase_e04_methods "$obj" e04_hard cma_hard
  "$PY" -m new_experiment.ral_v2.plot_e04_repair \
    --results "$ROOT/ral_v2/${obj}/results/RAL_E04_scalar" \
    --output-dir "$ROOT/ral_v2/${obj}/results/RAL_E04_scalar/plots" \
    >>"$LOG_DIR/plot_e04_${obj}.out" 2>&1 || true
done

write_status all all all complete
log "=== E04 OBJECTS WATCHDOG ALL DONE ==="
