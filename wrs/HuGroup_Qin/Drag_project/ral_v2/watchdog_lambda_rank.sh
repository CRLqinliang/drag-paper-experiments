#!/usr/bin/env bash
# Three-object Lambda ranking on the E02 candidate pool.
# CPU/HG-DP lane: no EBM, runs in parallel with E07 / repair / E09.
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
MAX_NEW="${MAX_NEW:-8}"
RECYCLE=75
EXP_ROWS=1860

LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/lambda_rank_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/lambda_rank_latest.txt"

exec 9>"$ROOT/ral_v2/logs/lambda_rank_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] lambda_rank lock held; exit"
  exit 0
fi
echo $$ >"$ROOT/ral_v2/logs/lambda_rank_watchdog.pid"
trap 'rm -f "$ROOT/ral_v2/logs/lambda_rank_watchdog.pid"' EXIT

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/watchdog.log"; }
mem_available_mb() { awk '/MemAvailable:/ {print int($2/1024); exit}' /proc/meminfo; }

count_rows() {
  local f="$1"
  if [[ ! -f "$f" ]]; then echo 0; return; fi
  wc -l < "$f"
}

log "START lambda_rank objects=[$OBJECTS]"
for oid in $OBJECTS; do
  out="ral_v2/${oid}/results/lambda_ranking/lambda_rank_rows.jsonl"
  round=0
  while true; do
    done_n="$(count_rows "$out")"
    log "$oid $done_n/$EXP_ROWS"
    if (( done_n >= EXP_ROWS )); then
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
    "$PY" -m new_experiment.ral_v2.run_lambda_ranking --object-id "$oid" --max-new "$MAX_NEW" \
      >"$LOG_DIR/${oid}_r${round}.out" 2>&1
    rc=$?
    set -e
    log "$oid round=$round exit=$rc"
    if [[ "$rc" -eq 0 ]]; then
      log "$oid finished rows=$(count_rows "$out")"
      break
    fi
    if [[ "$rc" -eq "$RECYCLE" ]]; then
      continue
    fi
    sleep "$BACKOFF_S"
  done
done
log "ALL DONE"
