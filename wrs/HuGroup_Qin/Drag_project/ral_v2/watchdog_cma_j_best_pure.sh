#!/usr/bin/env bash
# Resume Bottle-only pure J_best (cma_j_best) for E03 then E04.
# Soft recycle every MAX_NEW_TRIALS (exit 75); kill+resume if MemAvailable < AVAIL_MIN_MB.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/cma_j_best_pure_watchdog_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR" "$ROOT/ral_v2/bottle/results/logs"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/cma_j_best_pure_watchdog_latest.txt"
PIDF="$ROOT/ral_v2/logs/cma_j_best_pure_watchdog.pid"

MAX_NEW_TRIALS="${MAX_NEW_TRIALS:-15}"
AVAIL_MIN_MB="${AVAIL_MIN_MB:-2048}"
POLL_S="${POLL_S:-10}"
BACKOFF_S="${BACKOFF_S:-20}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-500}"

exec 9>"$ROOT/ral_v2/logs/cma_j_best_pure_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] another cma_j_best_pure watchdog holds lock; exit"
  exit 0
fi
echo $$ >"$PIDF"
trap 'rm -f "$PIDF"' EXIT

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/watchdog.log"; }

mem_available_mb() {
  awk '/MemAvailable:/ {print int($2/1024); exit}' /proc/meminfo
}

rss_mb() {
  local pid="$1"
  [[ -r "/proc/$pid/status" ]] || { echo 0; return; }
  awk '/VmRSS:/ {print int($2/1024); exit}' "/proc/$pid/status"
}

kill_tree() {
  local pid="$1" c
  for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill -TERM "$c" 2>/dev/null || true; done
  kill -TERM "$pid" 2>/dev/null || true
  sleep 5
  for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill -KILL "$c" 2>/dev/null || true; done
  kill -KILL "$pid" 2>/dev/null || true
}

count_jbest() {
  local trials="$1"
  "$PY" - "$trials" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print(0); raise SystemExit
n = 0
for line in p.open():
    if not line.strip():
        continue
    r = json.loads(line)
    if r.get("method") == "cma_j_best":
        n += 1
print(n)
PY
}

wait_gpu() {
  local i
  for i in $(seq 1 60); do
    if "$PY" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
      return 0
    fi
    log "WAIT_GPU attempt=$i"
    sleep 5
  done
  return 1
}

wait_mem() {
  local avail wait_i=0
  avail=$(mem_available_mb)
  while (( avail < AVAIL_MIN_MB )); do
    wait_i=$((wait_i + 1))
    (( wait_i > 180 )) && { log "WAIT_MEM timeout avail=${avail}MB"; return 1; }
    log "WAIT_MEM avail=${avail}MB < ${AVAIL_MIN_MB}MB"
    sleep "$BACKOFF_S"
    avail=$(mem_available_mb)
  done
  return 0
}

run_phase() {
  local name="$1" cohort="$2" out_dir="$3" target="$4"
  local attempt=1
  local worker_log="$LOG_DIR/${name}.out"
  while (( attempt <= MAX_ATTEMPTS )); do
    local done
    done=$(count_jbest "$out_dir/trials.jsonl")
    log "$name progress=$done/$target attempt=$attempt"
    if (( done >= target )); then
      log "$name DONE"
      return 0
    fi
    wait_gpu || return 2
    wait_mem || { sleep "$BACKOFF_S"; attempt=$((attempt + 1)); continue; }

    set +e
    "$PY" -u -m new_experiment.ral_v2.refinement_run \
      --object-id bottle \
      --cohort-kind "$cohort" \
      --split all \
      --methods cma_j_best \
      --out-dir "$out_dir" \
      --resume \
      --max-new-trials "$MAX_NEW_TRIALS" \
      >>"$worker_log" 2>&1 &
    local pid=$! rc=0 reason=""
    echo "$pid" > "$LOG_DIR/worker.pid"
    while kill -0 "$pid" 2>/dev/null; do
      local avail rss
      avail=$(mem_available_mb)
      rss=$(rss_mb "$pid")
      if (( avail < AVAIL_MIN_MB )); then
        log "$name LOW_MEM avail=${avail}MB < ${AVAIL_MIN_MB}MB rss=${rss}MB — kill+resume"
        kill_tree "$pid"
        wait "$pid" 2>/dev/null
        rc=137
        reason=low_mem
        break
      fi
      sleep "$POLL_S"
    done
    if [[ -z "$reason" ]]; then
      wait "$pid"
      rc=$?
    fi
    set -e

    if (( rc == 0 )); then
      # finished remaining or nothing left; re-check count
      continue
    fi
    if (( rc == 75 || rc == 137 || rc == 9 )); then
      log "$name recycle rc=$rc reason=${reason:-none}"
      attempt=$((attempt + 1))
      sleep "$BACKOFF_S"
      continue
    fi
    log "$name FAIL rc=$rc; sleep ${BACKOFF_S}s"
    sleep "$BACKOFF_S"
    attempt=$((attempt + 1))
  done
  log "$name gave up"
  return 1
}

log "=== CMA_J_BEST_PURE WATCHDOG START max_new=$MAX_NEW_TRIALS avail_min=${AVAIL_MIN_MB}MB ==="
log "log_dir=$LOG_DIR"

run_phase e03_refinement refinement \
  "$ROOT/ral_v2/bottle/results/RAL_E03_matched_v3" 210

run_phase e04_repair repair \
  "$ROOT/ral_v2/bottle/results/RAL_E04_scalar" 150

log "=== ALL DONE ==="
# refresh curves used by paper figs when E03 finishes
"$PY" -u -c "
from pathlib import Path
from new_experiment.ral_v2.plot_e03_refinement import plot_object
from new_experiment.ral_v2.plot_e04_repair import plot as plot_e04
root = Path('ral_v2/bottle/results')
plot_object('bottle', root / 'RAL_E03_matched_v3')
plot_e04(root / 'RAL_E04_scalar')
print('plots refreshed')
" >>"$LOG_DIR/plot_refresh.out" 2>&1 || log "plot refresh failed (ok to rerun later)"
