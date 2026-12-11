#!/usr/bin/env bash
# Watchdog + resume for matched RAL-E03.
# - Soft recycle every MAX_NEW_TRIALS (exit 75)
# - Hard recycle if system MemAvailable < AVAIL_MIN_MB
# - Restarts on crash / OOM
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

LOG_DIR="$ROOT/ral_v2/logs"
STATUS="$LOG_DIR/e03_watchdog_status.json"
MAIN_LOG="$LOG_DIR/e03_watchdog.log"
PIDF="$LOG_DIR/e03_watchdog.pid"
mkdir -p "$LOG_DIR"

# Larger process budget; primarily guard by free system memory.
MAX_NEW_TRIALS="${MAX_NEW_TRIALS:-60}"
AVAIL_MIN_MB="${AVAIL_MIN_MB:-2048}"
POLL_S="${POLL_S:-20}"
BACKOFF_S="${BACKOFF_S:-15}"

# Single-instance lock
exec 9>"$LOG_DIR/e03_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] another watchdog holds lock; exit"
  exit 0
fi
echo $$ >"$PIDF"
trap 'rm -f "$PIDF"' EXIT

SOFT_METHODS=(cma_j_pos cma_j_esdp_without_beta cma_j_best cma_j_sum cma_j_esdp langevin_j_esdp random_j_esdp)
HARD_METHODS=(cma_hard)
# Override: OBJECTS_OVERRIDE="bunny big_screwer" bash watchdog_e03.sh
if [[ -n "${OBJECTS_OVERRIDE:-}" ]]; then
  # shellcheck disable=SC2206
  OBJECTS=($OBJECTS_OVERRIDE)
else
  OBJECTS=(bottle bunny big_screwer)
fi
SPLITS=(calibration test)

log() { echo "[$(date -Is)] $*"; }

count_phase_rows() {
  local obj="$1" split="$2" phase="$3"
  local f="$ROOT/ral_v2/${obj}/results/RAL_E03_matched_v3/trials.jsonl"
  [[ -f "$f" ]] || { echo 0; return; }
  python - "$f" "$obj" "$split" "$phase" <<'PY'
import json, sys
path, obj, split, phase = sys.argv[1:5]
key = "refinement_calibration" if split == "calibration" else "refinement_test"
soft = {
    "cma_j_pos","cma_j_esdp_without_beta","cma_j_best","cma_j_sum","cma_j_esdp",
    "langevin_j_esdp","random_j_esdp",
}
hard = {"cma_hard"}
want = soft if phase == "soft" else hard
n = 0
with open(path) as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("object_id") == obj and r.get("split") == key and r.get("method") in want:
            n += 1
print(n)
PY
}

expected_phase() {
  local split="$1" phase="$2"
  local n_tasks=20
  [[ "$split" == "test" ]] && n_tasks=50
  local n_methods=7
  [[ "$phase" == "hard" ]] && n_methods=1
  echo $((n_tasks * 3 * n_methods))
}

write_status() {
  local obj="$1" split="$2" phase="$3" done="$4" exp="$5" note="$6"
  python - "$STATUS" "$obj" "$split" "$phase" "$done" "$exp" "$note" <<'PY'
import json, sys, time
path, obj, split, phase, done, exp, note = sys.argv[1:8]
json.dump({
    "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "object": obj, "split": split, "phase": phase,
    "done": int(done), "expected": int(exp), "note": note,
}, open(path, "w"), indent=2)
PY
}

rss_mb() {
  local pid="$1"
  [[ -r "/proc/$pid/status" ]] || { echo 0; return; }
  awk '/VmRSS:/ {print int($2/1024)}' "/proc/$pid/status"
}

mem_available_mb() {
  awk '/MemAvailable:/ {print int($2/1024)}' /proc/meminfo
}

wait_gpu() {
  local i
  for i in $(seq 1 30); do
    if python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
      return 0
    fi
    log "WAIT_GPU attempt=$i"
    sleep 5
  done
  return 1
}

run_worker() {
  local obj="$1" split="$2" phase="$3"
  shift 3
  local methods=("$@")
  local out="$ROOT/ral_v2/${obj}/results/RAL_E03_matched_v3"
  local worker_log="$LOG_DIR/e03_${obj}_${split}_${phase}.log"
  local max_new="$MAX_NEW_TRIALS"
  # Hard CMA keeps 110 HG-DP graphs; recycle more aggressively.
  if [[ "$phase" == "hard" ]]; then
    max_new="${MAX_NEW_HARD_TRIALS:-10}"
  fi
  mkdir -p "$out"
  if ! wait_gpu; then
    log "GPU_UNAVAILABLE"
    return 2
  fi
  log "START worker obj=$obj split=$split phase=$phase max_new=$max_new avail_min=${AVAIL_MIN_MB}MB"
  # Use run_with_wrs.sh so CUDA/conda env is identical to manual runs.
  bash "$ROOT/ral_v2/run_with_wrs.sh" python -m new_experiment.ral_v2.refinement_run \
    --object-id "$obj" --split "$split" --out-dir "$out" --resume \
    --max-new-trials "$max_new" \
    --methods "${methods[@]}" \
    >>"$worker_log" 2>&1 &
  local pid=$!
  echo "$pid" > "$LOG_DIR/e03_worker.pid"
  while kill -0 "$pid" 2>/dev/null; do
    local avail rss
    avail=$(mem_available_mb)
    rss=$(rss_mb "$pid")
    if (( avail < AVAIL_MIN_MB )); then
      log "AVAIL_KILL pid=$pid avail=${avail}MB < ${AVAIL_MIN_MB}MB rss=${rss}MB"
      kill -TERM "$pid" 2>/dev/null || true
      sleep 10
      kill -KILL "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      return 137
    fi
    sleep "$POLL_S"
  done
  wait "$pid"
  local ec=$?
  log "WORKER_EXIT obj=$obj split=$split phase=$phase code=$ec"
  return "$ec"
}

run_phase() {
  local obj="$1" split="$2" phase="$3"
  local methods=()
  if [[ "$phase" == "soft" ]]; then
    methods=("${SOFT_METHODS[@]}")
  else
    methods=("${HARD_METHODS[@]}")
  fi
  local exp
  exp=$(expected_phase "$split" "$phase")
  while true; do
    local done
    done=$(count_phase_rows "$obj" "$split" "$phase")
    write_status "$obj" "$split" "$phase" "$done" "$exp" "running"
    log "PHASE $obj/$split/$phase done=$done/$exp"
    if (( done >= exp )); then
      log "PHASE_DONE $obj/$split/$phase"
      write_status "$obj" "$split" "$phase" "$done" "$exp" "done"
      return 0
    fi
    set +e
    run_worker "$obj" "$split" "$phase" "${methods[@]}"
    local ec=$?
    set -e
    # 0 = finished remaining in one go; 75 = healthy recycle
    if [[ $ec -eq 0 || $ec -eq 75 ]]; then
      continue
    fi
    log "CRASH/RESTART ec=$ec sleep ${BACKOFF_S}s"
    sleep "$BACKOFF_S"
  done
}

log "=== WATCHDOG START max_new=$MAX_NEW_TRIALS avail_min=${AVAIL_MIN_MB}MB ==="
for obj in "${OBJECTS[@]}"; do
  for split in "${SPLITS[@]}"; do
    run_phase "$obj" "$split" soft
    run_phase "$obj" "$split" hard
  done
done
log "=== WATCHDOG ALL DONE ==="
write_status "all" "all" "all" 5040 5040 "complete"
# finalize plots
bash "$ROOT/ral_v2/plot_e03_all.sh" >>"$MAIN_LOG" 2>&1 || true
