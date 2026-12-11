#!/usr/bin/env bash
# E07 discretization on Bottle/Bunny/Pentagon. Waits until lex Hard CMA is idle.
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

LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/e07_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/e07_latest.txt"

exec 9>"$ROOT/ral_v2/logs/e07_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] e07 lock held; exit"
  exit 0
fi
echo $$ >"$ROOT/ral_v2/logs/e07_watchdog.pid"
trap 'rm -f "$ROOT/ral_v2/logs/e07_watchdog.pid"' EXIT

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/watchdog.log"; }
mem_available_mb() { awk '/MemAvailable:/ {print int($2/1024); exit}' /proc/meminfo; }

alive() { pgrep -af -- "$1" 2>/dev/null | grep -Fv pgrep >/dev/null; }

wait_lex_hard() {
  while alive 'watchdog_lex_hard.sh' || alive 'refinement_run.*cma_hard'; do
    log "wait lex hard CMA"
    sleep "$POLL_S"
  done
}

expected_rows() { echo $((35 * 5 * 5)); }

count_rows() {
  local f="$1"
  if [[ ! -f "$f" ]]; then echo 0; return; fi
  wc -l < "$f"
}

wait_lex_hard
log "START e07 objects=[$OBJECTS]"
for oid in $OBJECTS; do
  out="ral_v2/${oid}/results/e07_discretization"
  exp="$(expected_rows)"
  round=0
  while true; do
    done_n="$(count_rows "$out/e07_rows.jsonl")"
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
    "$PY" -m new_experiment.ral_v2.run_e07_ral --object-id "$oid" --max-new "$MAX_NEW" \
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
