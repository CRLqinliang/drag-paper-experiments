#!/usr/bin/env bash
# Post-lexmin watchdog: resume + recycle(75) + OOM/RSS guard.
# Runs remaining Bottle jobs ONE AT A TIME to avoid multi-worker OOM.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/post_lexmin_watchdog_$(date +%Y%m%d_%H%M%S)}"
STATUS="$LOG_DIR/status.json"
PIDF="$ROOT/ral_v2/logs/post_lexmin_watchdog.pid"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/post_lexmin_watchdog_latest.txt"

MEM_MIN_GB="${MEM_MIN_GB:-6}"
MEM_POLL_SEC="${MEM_POLL_SEC:-5}"
BACKOFF_S="${BACKOFF_S:-12}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-400}"

# Single-instance lock
exec 9>"$ROOT/ral_v2/logs/post_lexmin_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] another post_lexmin watchdog holds lock; exit"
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

quality_done() {
  local file="$1"
  "$PY" - "$file" <<'PY'
import json, sys
from collections import defaultdict
path = sys.argv[1]
need = ["Min-J-C1", "Max-J-C1", "Random-C1", "Max-W1"]
by = defaultdict(set)
try:
    lines = open(path)
except FileNotFoundError:
    print(0); raise SystemExit
for line in lines:
    if not line.strip():
        continue
    r = json.loads(line)
    tid = r.get("task_id") or r.get("endpoint_id")
    if tid is None:
        continue
    by[str(r.get("method"))].add(tid)
# eligible complete ≈ tasks present in all 4 groups
common = set.intersection(*(by[m] for m in need if m in by)) if by else set()
print(len(common))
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

# ---------- phases ----------
E03=ral_v2/bottle/results/RAL_E03_matched_v3
E04=ral_v2/bottle/results/RAL_E04_scalar
Q1=ral_v2/bottle/results/e08_downstream_quality_full
CFG=new_experiment/configs/experiment_ral_v2_bottle.yaml
POOL=ral_v2/bottle/e08_pool_fixed_m

phase_e03_hard() {
  local exp=150
  while true; do
    local done; done=$(count_jsonl_method "$E03/trials.jsonl" refinement_test cma_hard)
    write_status e03_hard "$done" "$exp" running
    log "PHASE e03_hard $done/$exp"
    (( done >= exp )) && { write_status e03_hard "$done" "$exp" done; return 0; }
    run_with_guard e03_hard \
      "$PY" -m new_experiment.ral_v2.refinement_run \
      --object-id bottle --split test --methods cma_hard \
      --out-dir "$E03" --resume --max-new-trials "${MAX_NEW_HARD:-3}"
  done
}

phase_e04_methods() {
  local name="$1"; shift
  local exp=150
  while true; do
    local done; done=$(count_jsonl_method "$E04/trials.jsonl" repair_test "$@")
    # for multi-method, done is sum; expected = 150 * n_methods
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

phase_quality_c1() {
  local exp="${QUALITY_TARGET_TASKS:-33}"
  local done; done=$(quality_done "$Q1/e08_fixed_m_trials.jsonl")
  write_status quality_c1 "$done" "$exp" running
  log "PHASE quality_c1 tasks_with_all4=$done (target~$exp)"
  run_with_guard quality_c1 \
    "$PY" -m new_experiment.experiments.e08_downstream_robot.run_fixed_m \
    --config "$CFG" --pool "$POOL" --output "$Q1" --object-id bottle \
    --grasp-subsets G10 --action-types release \
    --groups Min-J-C1,Max-J-C1,Random-C1,Max-W1 \
    --c-star 1 --evaluation-objective quality \
    --skeleton-budget 0 --scan-cap 0 --skel-order heuristic \
    --n-replicates 1 \
    --rrt-max-time 12 --seed 101 --resume \
    --max-new-tasks "${MAX_NEW_QUALITY:-3}"
  done=$(quality_done "$Q1/e08_fixed_m_trials.jsonl")
  write_status quality_c1 "$done" "$exp" done
  "$PY" -m new_experiment.experiments.e08_downstream_robot.analyze_quality \
    --rows "$Q1/e08_fixed_m_trials.jsonl" --output "$Q1/analysis" \
    --bootstrap 2000 --seed 101 --p-sweep 1,10,50 \
    >>"$LOG_DIR/quality_analyze.out" 2>&1 || true
}

log "=== POST_LEXMIN WATCHDOG START mem_min=${MEM_MIN_GB}G (avail-only) ==="
log "log_dir=$LOG_DIR"

# Prefer finishing lighter/critical remaining work first; quality last (high RSS).
phase_e03_hard
phase_e04_methods e04_soft_obj cma_j_pos cma_j_esdp_without_beta cma_j_best cma_j_sum cma_j_esdp
phase_e04_methods e04_opt cma_j_esdp langevin_j_esdp random_j_esdp
phase_e04_methods e04_hard cma_hard
phase_quality_c1

# refresh repair plots if any data
"$PY" -m new_experiment.ral_v2.plot_e04_repair \
  --results "$E04" --output-dir paper/imgs/e04 \
  >>"$LOG_DIR/plot_e04.out" 2>&1 || true

# refresh e03 fig3 if hard complete
"$PY" -m new_experiment.ral_v2.plot_e03_refinement \
  --object-id bottle --results "$E03" --split refinement_test \
  >>"$LOG_DIR/plot_e03.out" 2>&1 || true
cp -f "$E03/plots/fig3_hard_cma.png" paper/imgs/e03/fig3_hard_cma.png 2>/dev/null || true
cp -f "$E03/plots/fig3_hard_cma.pdf" paper/imgs/e03/fig3_hard_cma.pdf 2>/dev/null || true

write_status all all all complete
log "=== POST_LEXMIN WATCHDOG ALL DONE ==="
