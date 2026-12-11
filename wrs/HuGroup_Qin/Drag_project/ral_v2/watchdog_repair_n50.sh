#!/usr/bin/env bash
# Expand bunny/Pentagon repair_test to N=50, then run ESDP-CMA only.
# GPU lane B: parallel with E07 / lambda. E09 may overlap after E07.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
OBJECTS="${OBJECTS:-bunny big_screwer}"
AVAIL_MIN_MB="${AVAIL_MIN_MB:-2048}"
POLL_S="${POLL_S:-20}"
BACKOFF_S="${BACKOFF_S:-12}"
MAX_NEW="${MAX_NEW:-5}"
RECYCLE=75
N_TEST=50
N_SEEDS=3

LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/repair_n50_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/repair_n50_latest.txt"

exec 9>"$ROOT/ral_v2/logs/repair_n50_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] repair_n50 lock held; exit"
  exit 0
fi
echo $$ >"$ROOT/ral_v2/logs/repair_n50_watchdog.pid"
trap 'rm -f "$ROOT/ral_v2/logs/repair_n50_watchdog.pid"' EXIT

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/watchdog.log"; }
mem_available_mb() { awk '/MemAvailable:/ {print int($2/1024); exit}' /proc/meminfo; }

count_esdp() {
  local f="$1"
  "$PY" - "$f" <<'PY'
import json, sys
p = sys.argv[1]
n = 0
try:
    lines = open(p)
except FileNotFoundError:
    print(0); raise SystemExit
for line in lines:
    if not line.strip():
        continue
    r = json.loads(line)
    if r.get("method") == "cma_j_esdp" and r.get("split") == "repair_test":
        n += 1
print(n)
PY
}

log "START repair_n50 objects=[$OBJECTS]"
for oid in $OBJECTS; do
  "$PY" -m new_experiment.ral_v2.expand_repair_test --object-id "$oid" --target "$N_TEST" \
    | tee -a "$LOG_DIR/expand_${oid}.out"
  out="ral_v2/${oid}/results/RAL_E04_scalar"
  exp=$((N_TEST * N_SEEDS))
  round=0
  while true; do
    done_n="$(count_esdp "$out/trials.jsonl")"
    log "$oid cma_j_esdp repair_test $done_n/$exp"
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
    "$PY" -m new_experiment.ral_v2.refinement_run \
      --object-id "$oid" --cohort-kind repair --split test \
      --methods cma_j_esdp --out-dir "$out" --resume --max-new-trials "$MAX_NEW" \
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
