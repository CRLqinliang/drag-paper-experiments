#!/usr/bin/env bash
# Repair-only watchdog (E04). Does not touch quality / E03 workers.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/e04_repair_watchdog_$(date +%Y%m%d_%H%M%S)}"
STATUS="$LOG_DIR/status.json"
PIDF="$ROOT/ral_v2/logs/e04_repair_watchdog.pid"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/e04_repair_watchdog_latest.txt"

MEM_MIN_GB="${MEM_MIN_GB:-8}"
MEM_POLL_SEC="${MEM_POLL_SEC:-5}"
BACKOFF_S="${BACKOFF_S:-12}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-400}"

exec 9>"$ROOT/ral_v2/logs/e04_repair_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] another e04 repair watchdog holds lock; exit"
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
    local avail; avail="$(mem_avail_gb)"
    log "$name attempt=$attempt/$MAX_ATTEMPTS avail=${avail}G"
    local wait_i=0
    while awk -v a="$avail" -v m="$MEM_MIN_GB" 'BEGIN{exit !(a+0 < m+0)}'; do
      wait_i=$((wait_i+1))
      (( wait_i > 90 )) && break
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
        log "$name LOW_MEM avail=${avail}G — kill"
        kill_tree "$pid"; wait "$pid" 2>/dev/null; rc=137; reason=low_mem; break
      fi
      sleep "$MEM_POLL_SEC"
    done
    if [[ -z "$reason" ]]; then wait "$pid"; rc=$?; fi
    set -e
    if (( rc == 0 )); then
      log "$name OK"; return 0
    fi
    if (( rc == 75 )); then
      log "$name recycle rc=75"; attempt=$((attempt+1)); continue
    fi
    log "$name FAIL rc=$rc reason=${reason:-none}; sleep ${BACKOFF_S}s"
    sleep "$BACKOFF_S"
    attempt=$((attempt+1))
  done
  log "$name gave up"; return 1
}

E04=ral_v2/bottle/results/RAL_E04_scalar

phase_e04_methods() {
  local name="$1"; shift
  local exp=150
  while true; do
    local done; done=$(count_jsonl_method "$E04/trials.jsonl" repair_test "$@")
    local n_m=$#
    local target=$((exp * n_m))
    write_status "$name" "$done" "$target" running
    log "PHASE $name $done/$target methods=$*"
    (( done >= target )) && { write_status "$name" "$done" "$target" done; return 0; }
    run_with_guard "$name" \
      "$PY" -m new_experiment.ral_v2.refinement_run \
      --object-id bottle --cohort-kind repair --split test \
      --methods "$@" \
      --out-dir "$E04" --resume --max-new-trials "${MAX_NEW_REPAIR:-3}"
  done
}

log "=== E04 REPAIR WATCHDOG START mem_min=${MEM_MIN_GB}G (avail-only) ==="
log "log_dir=$LOG_DIR"

phase_e04_methods e04_soft_obj cma_j_pos cma_j_esdp_without_beta cma_j_best cma_j_sum cma_j_esdp
phase_e04_methods e04_opt cma_j_esdp langevin_j_esdp random_j_esdp
phase_e04_methods e04_hard cma_hard

"$PY" -m new_experiment.ral_v2.plot_e04_repair \
  --results "$E04" --output-dir paper/imgs/e04 \
  >>"$LOG_DIR/plot_e04.out" 2>&1 || true

write_status all all all complete
log "=== E04 REPAIR WATCHDOG ALL DONE ==="
