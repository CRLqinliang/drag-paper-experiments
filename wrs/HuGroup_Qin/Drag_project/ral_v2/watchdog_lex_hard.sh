#!/usr/bin/env bash
# Rerun Hard CMA only under lexmin(C*, J_shgdp). Soft rows stay.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
OBJECTS="${OBJECTS:-bottle}"
AVAIL_MIN_MB="${AVAIL_MIN_MB:-2048}"
POLL_S="${POLL_S:-15}"
BACKOFF_S="${BACKOFF_S:-12}"
MAX_NEW="${MAX_NEW:-5}"
RECYCLE=75

LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/lex_hard_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/lex_hard_latest.txt"

exec 9>"$ROOT/ral_v2/logs/lex_hard_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] lex_hard lock held; exit"
  exit 0
fi
echo $$ >"$ROOT/ral_v2/logs/lex_hard_watchdog.pid"
trap 'rm -f "$ROOT/ral_v2/logs/lex_hard_watchdog.pid"' EXIT

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/watchdog.log"; }
mem_available_mb() { awk '/MemAvailable:/ {print int($2/1024); exit}' /proc/meminfo; }

count_hard() {
  local file="$1" split="$2"
  "$PY" - "$file" "$split" <<'PY'
import json, sys
path, split = sys.argv[1:3]
n = 0
try:
    lines = open(path)
except FileNotFoundError:
    print(0); raise SystemExit
for line in lines:
    if not line.strip():
        continue
    r = json.loads(line)
    m = r.get("method")
    if m in ("cma_hard", "cma_hard_lex") and r.get("split") == split:
        n += 1
print(n)
PY
}

expected() {
  local kind="$1" obj="$2" split="$3"
  local n_tasks=20
  if [[ "$kind" == "e03" && "$split" == "refinement_test" ]]; then n_tasks=50; fi
  if [[ "$kind" == "e04" && "$obj" == "bottle" ]]; then n_tasks=50; fi
  if [[ "$kind" == "e04" && "$obj" != "bottle" ]]; then n_tasks=20; fi
  echo $((n_tasks * 3))
}

run_one() {
  local kind="$1" obj="$2" split="$3" out="$4" cohort="$5"
  local exp; exp="$(expected "$kind" "$obj" "$split")"
  local round=0
  while true; do
    local done; done="$(count_hard "$out/trials.jsonl" "$split")"
    log "$kind $obj $split $done/$exp"
    if (( done >= exp )); then
      return 0
    fi
    local avail; avail="$(mem_available_mb)"
    if (( avail < AVAIL_MIN_MB )); then
      log "wait mem ${avail}MB"
      sleep "$POLL_S"
      continue
    fi
    round=$((round + 1))
    local arg_split="all"
    [[ "$split" == *calibration ]] && arg_split=calibration
    [[ "$split" == *test ]] && arg_split=test
    set +e
    "$PY" -m new_experiment.ral_v2.refinement_run \
      --object-id "$obj" --cohort-kind "$cohort" --split "$arg_split" \
      --methods cma_hard --out-dir "$out" --resume --max-new-trials "$MAX_NEW" \
      >"$LOG_DIR/${kind}_${obj}_${split}_r${round}.out" 2>&1
    local rc=$?
    set -e
    log "$kind $obj $split round=$round exit=$rc"
    if [[ "$rc" -eq 0 || "$rc" -eq "$RECYCLE" ]]; then
      continue
    fi
    sleep "$BACKOFF_S"
  done
}

log "START lex hard CMA objects=[$OBJECTS]"
for oid in $OBJECTS; do
  run_one e03 "$oid" refinement_calibration "ral_v2/${oid}/results/RAL_E03_matched_v3" refinement
  run_one e03 "$oid" refinement_test "ral_v2/${oid}/results/RAL_E03_matched_v3" refinement
  run_one e04 "$oid" repair_test "ral_v2/${oid}/results/RAL_E04_scalar" repair
done
log "ALL DONE"
