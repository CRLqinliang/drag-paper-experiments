#!/usr/bin/env bash
# E09 grasp-set size. Waits only for E07 (same robot/EBM host).
# Parallel with lambda; may overlap repair after E07.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
OBJECTS="${OBJECTS:-bottle bunny big_screwer}"
AVAIL_MIN_MB="${AVAIL_MIN_MB:-2048}"
POLL_S="${POLL_S:-20}"
BACKOFF_S="${BACKOFF_S:-12}"
MAX_NEW="${MAX_NEW:-5}"
RECYCLE=75

LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/e09_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/e09_latest.txt"

exec 9>"$ROOT/ral_v2/logs/e09_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] e09 lock held; exit"
  exit 0
fi
echo $$ >"$ROOT/ral_v2/logs/e09_watchdog.pid"
trap 'rm -f "$ROOT/ral_v2/logs/e09_watchdog.pid"' EXIT

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/watchdog.log"; }
mem_available_mb() { awk '/MemAvailable:/ {print int($2/1024); exit}' /proc/meminfo; }

alive() { pgrep -af -- "$1" 2>/dev/null | grep -Fv pgrep >/dev/null; }

wait_upstream() {
  while alive 'watchdog_e07.sh' || alive 'run_e07_ral'; do
    log "wait e07"
    sleep "$POLL_S"
  done
}

expected_rows() {
  local oid="$1"
  "$PY" - "$oid" <<'PY'
import json, sys
from pathlib import Path
oid = sys.argv[1]
c = json.loads(Path(f"ral_v2/{oid}/cohorts.json").read_text())
ids = []
seen = set()
for key in ("refinement_test", "repair_test"):
    for tid in c.get(key) or []:
        if tid in seen:
            continue
        seen.add(tid)
        ids.append(tid)
print(len(ids) * 4 * 3)
PY
}

count_rows() {
  local f="$1"
  if [[ ! -f "$f" ]]; then echo 0; return; fi
  wc -l < "$f"
}

wait_upstream
log "START e09 objects=[$OBJECTS]"
for oid in $OBJECTS; do
  out="ral_v2/${oid}/results/e09_grasp_size"
  exp="$(expected_rows "$oid")"
  round=0
  while true; do
    done_n="$(count_rows "$out/trials.jsonl")"
    log "$oid $done_n/$exp"
    if (( done_n >= exp )); then
      break
    fi
    avail="$(mem_available_mb)"
    if (( avail < AVAIL_MIN_MB )); then
      log "wait mem ${avail}MB"
      sleep "$POLL_S"
      continue
    fi
    round=$((round + 1))
    set +e
    "$PY" -m new_experiment.ral_v2.run_e09_grasp_size --object-id "$oid" --max-new "$MAX_NEW" \
      >"$LOG_DIR/${oid}_r${round}.out" 2>&1
    rc=$?
    set -e
    log "$oid round=$round exit=$rc"
    if [[ "$rc" -eq 0 || "$rc" -eq "$RECYCLE" ]]; then
      continue
    fi
    sleep "$BACKOFF_S"
  done
done
log "ALL DONE"
"$PY" -m new_experiment.ral_v2.plot_e09_grasp_size \
  --output "$ROOT/paper/imgs/e09_grasp_size/e09_grasp_size" \
  >>"$LOG_DIR/plot.out" 2>&1 || log "plot failed"
