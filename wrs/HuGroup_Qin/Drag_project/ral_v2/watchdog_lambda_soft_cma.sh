#!/usr/bin/env bash
# Finish RAL_E03 lambda soft-CMA sweeps with resume + low-mem/OOM recycle.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
OUT_ROOT="${OUT_ROOT:-ral_v2/bottle/results/RAL_E03_lambda_soft_cma_hc10}"
LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/lambda_soft_cma_watchdog_$(date +%Y%m%d_%H%M%S)}"
PIDF="$ROOT/ral_v2/logs/lambda_soft_cma_watchdog.pid"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/lambda_soft_cma_watchdog_latest.txt"

MEM_MIN_GB="${MEM_MIN_GB:-8}"
MEM_POLL_SEC="${MEM_POLL_SEC:-5}"
BACKOFF_S="${BACKOFF_S:-12}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-400}"
MAX_NEW_TRIALS="${MAX_NEW_TRIALS:-4}"
MAX_TASKS="${MAX_TASKS:-20}"
N_SEEDS="${N_SEEDS:-3}"
TARGET_ROWS="${TARGET_ROWS:-60}"  # 20 tasks * 3 seeds
LAMBDAS=(${LAMBDAS:-0.05 0.1 0.5 1.0})

exec 9>"$ROOT/ral_v2/logs/lambda_soft_cma_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] another lambda soft-cma watchdog holds lock; exit"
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

row_count() {
  local f="$1"
  [[ -f "$f" ]] || { echo 0; return; }
  wc -l <"$f" | tr -d ' '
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
      (( wait_i > 120 )) && break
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
    if (( rc == 0 )); then log "$name OK"; return 0; fi
    if (( rc == 75 || rc == 137 || rc == 9 )); then
      log "$name recycle rc=$rc reason=${reason:-none}"
      attempt=$((attempt+1)); sleep "$BACKOFF_S"; continue
    fi
    log "$name FAIL rc=$rc; sleep ${BACKOFF_S}s"
    sleep "$BACKOFF_S"; attempt=$((attempt+1))
  done
  log "$name gave up"; return 1
}

log "=== LAMBDA SOFT-CMA WATCHDOG START target_rows=$TARGET_ROWS ==="
for lam in "${LAMBDAS[@]}"; do
  out="${OUT_ROOT}/lam_${lam}"
  mkdir -p "$out"
  while true; do
    n=$(row_count "$out/trials.jsonl")
    log "Lambda=${lam} rows=$n/$TARGET_ROWS"
    (( n >= TARGET_ROWS )) && break
    run_with_guard "lam_${lam}" \
      "$PY" -m new_experiment.ral_v2.refinement_run \
      --object-id bottle --cohort-kind refinement --split calibration \
      --methods cma_j_esdp --max-tasks "$MAX_TASKS" --n-seeds "$N_SEEDS" \
      --lambda-opt "$lam" --hard-cap 10 \
      --out-dir "$out" --resume --max-new-trials "$MAX_NEW_TRIALS"
  done
done

"$PY" -m new_experiment.ral_v2.plot_lambda_soft_cma \
  --object-id bottle --root "$OUT_ROOT" \
  --split refinement_calibration \
  --lambdas 0.05 0.1 0.25 0.5 1.0 \
  --out "$OUT_ROOT/plots" \
  >>"$LOG_DIR/plot.out" 2>&1 || true
cp -f "$OUT_ROOT/plots/lambda_soft_cma.png" paper/imgs/appendix/lambda_soft_cma.png 2>/dev/null || true
cp -f "$OUT_ROOT/plots/lambda_soft_cma.pdf" paper/imgs/appendix/lambda_soft_cma.pdf 2>/dev/null || true

log "=== LAMBDA SOFT-CMA WATCHDOG DONE ==="
