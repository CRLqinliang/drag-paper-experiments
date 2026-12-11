#!/usr/bin/env bash
# Rebuild mug/pitcher with start+goal feasible constraint, then E01 G160 pilot.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
OBJECTS="${OBJECTS:-mug pitcher}"
N_BANK="${N_BANK:-100}"
N="${N:-100}"
MAX_NEW="${MAX_NEW:-5}"
RECYCLE=75
AVAIL_MIN_MB="${AVAIL_MIN_MB:-2048}"
POLL_S="${POLL_S:-20}"

LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/e01_mug_pitcher_feasible_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/e01_mug_pitcher_latest.txt"

exec 9>"$ROOT/ral_v2/logs/e01_mug_pitcher_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] e01 mug/pitcher lock held; exit"
  exit 0
fi
echo $$ >"$ROOT/ral_v2/logs/e01_mug_pitcher_watchdog.pid"
trap 'rm -f "$ROOT/ral_v2/logs/e01_mug_pitcher_watchdog.pid"' EXIT

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/watchdog.log"; }
mem_available_mb() { awk '/MemAvailable:/ {print int($2/1024); exit}' /proc/meminfo; }

wait_mem() {
  while true; do
    local avail; avail="$(mem_available_mb)"
    if (( avail >= AVAIL_MIN_MB )); then
      log "safe: MemAvailable=${avail}MB"
      return 0
    fi
    log "wait: MemAvailable=${avail}MB < ${AVAIL_MIN_MB}MB"
    sleep "$POLL_S"
  done
}

build_feasible() {
  local oid="$1"
  local bank="ral_v2/${oid}/straight_bank"
  local arch="ral_v2/${oid}/straight_bank_unconstrained"
  log "feasible bank ${oid} n=${N_BANK}"
  if [[ -d "$bank" && ! -d "$arch" ]]; then
    mv "$bank" "$arch"
  elif [[ -d "$bank" ]]; then
    rm -rf "$bank"
  fi
  # drop old pilot/results so we do not resume unconstrained scores
  rm -rf "ral_v2/${oid}/straight_bank_g160_pilot_n${N}"
  rm -rf "ral_v2/${oid}/straight_bank_g120_pilot_n${N}"
  rm -rf "ral_v2/${oid}/results/RAL_E01_g160_pilot"
  wait_mem
  "$PY" -m new_experiment.ral_v2.feasible_endpoint_sample \
    --object-id "$oid" --n-endpoints "$N_BANK" --out-dir "$ROOT/$bank" \
    >"$LOG_DIR/${oid}_feasible.out" 2>&1
  local rc=$?
  if [[ "$rc" -ne 0 ]]; then
    log "FAIL feasible ${oid} rc=${rc}"
    tail -n 40 "$LOG_DIR/${oid}_feasible.out" | tee -a "$LOG_DIR/watchdog.log"
    return "$rc"
  fi
  log "OK feasible ${oid}"
  "$PY" - <<PY
import json
from pathlib import Path
oid="$oid"
stats=json.loads(Path(f"ral_v2/{oid}/straight_bank/feasible_sample_stats.json").read_text())
print(json.dumps(stats, indent=2))
PY
}

run_e01() {
  local oid="$1"
  local bank="ral_v2/${oid}/straight_bank_g160_pilot_n${N}"
  local resume_flag=""
  if [[ -f "${bank}/endpoints.json" ]]; then
    resume_flag="--resume"
  fi
  local round=0
  while true; do
    round=$((round + 1))
    wait_mem
    log "${oid} e01 round=${round} resume=${resume_flag}"
    set +e
    "$PY" -m new_experiment.ral_v2.run_e01_g160_pilot \
      --object-id "$oid" --n "$N" --max-new-endpoints "$MAX_NEW" $resume_flag \
      >"$LOG_DIR/${oid}_e01_r${round}.out" 2>&1
    local rc=$?
    set -e
    log "${oid} e01 round=${round} exit=${rc}"
    if [[ "$rc" -eq "$RECYCLE" ]]; then
      resume_flag="--resume"
      continue
    fi
    if [[ "$rc" -eq 0 ]]; then
      log "DONE ${oid}"
      return 0
    fi
    log "FAIL ${oid} rc=${rc}; retry --resume"
    sleep 10
    resume_flag="--resume"
  done
}

log "START feasible+E01 objects=[$OBJECTS] N_BANK=$N_BANK"
for oid in $OBJECTS; do
  build_feasible "$oid" || exit 1
  run_e01 "$oid" || exit 1
done
log "ALL DONE"
