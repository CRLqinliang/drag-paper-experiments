#!/usr/bin/env bash
# Expand big_screwer E08 pool until quality all4 >= target (default 33).
# Builds an extra pool excluding current fixed_m endpoints, verifies, merges, resumes quality.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
OBJ=big_screwer
POOL="$ROOT/ral_v2/${OBJ}/e08_pool_fixed_m"
EXTRA="$ROOT/ral_v2/${OBJ}/e08_pool_fixed_m_extra"
CFG="new_experiment/configs/experiment_ral_v2_${OBJ}.yaml"
OUT="ral_v2/${OBJ}/results/e08_downstream_quality_full"
ROWS="$ROOT/$OUT/e08_fixed_m_trials.jsonl"
QUALITY_TARGET_TASKS="${QUALITY_TARGET_TASKS:-33}"
N_EXTRA_CAL="${N_EXTRA_CAL:-12}"
N_EXTRA_TEST="${N_EXTRA_TEST:-28}"
N_CURVES="${N_CURVES:-10}"
CSTAR="${CSTAR:-1}"
AVAIL_MIN_MB="${AVAIL_MIN_MB:-2048}"
POLL_S="${POLL_S:-5}"
BACKOFF_S="${BACKOFF_S:-15}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-400}"
MAX_NEW_TASKS="${MAX_NEW_TASKS:-1}"

LOG_DIR="${LOG_DIR:-$ROOT/ral_v2/logs/e08_expand_pentagon_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/e08_expand_pentagon_latest.txt"

exec 9>"$ROOT/ral_v2/logs/e08_objects_watchdog.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] e08 lock held; exit"
  exit 0
fi
echo $$ >"$ROOT/ral_v2/logs/e08_expand_pentagon.pid"
trap 'rm -f "$ROOT/ral_v2/logs/e08_expand_pentagon.pid"' EXIT

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/watchdog.log"; }
mem_available_mb() { awk '/MemAvailable:/ {print int($2/1024); exit}' /proc/meminfo; }
kill_tree() {
  local pid="$1" c
  for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill -TERM "$c" 2>/dev/null || true; done
  kill -TERM "$pid" 2>/dev/null || true
  sleep 3
  for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill -KILL "$c" 2>/dev/null || true; done
  kill -KILL "$pid" 2>/dev/null || true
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
sets = [by[m] for m in need if m in by]
print(len(set.intersection(*sets)) if len(sets) == len(need) else 0)
PY
}

unverified_curves() {
  local pool="$1"
  "$PY" - "$pool" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "tasks.json"
n = 0
for t in json.load(open(p))["tasks"]:
    for c in t.get("candidates") or []:
        if c.get("traj_type") == "curve" and not c.get("live_verified"):
            n += 1
print(n)
PY
}

c1_ge2() {
  local pool="$1"
  "$PY" - "$pool" <<'PY'
import json, sys
from pathlib import Path
n = 0
for t in json.load(open(Path(sys.argv[1]) / "tasks.json"))["tasks"]:
    elig = 0
    for c in t.get("candidates") or []:
        ss = (c.get("subset_scores") or {}).get("G10") or {}
        if ss.get("hard_pass") and ss.get("c_star") == 1.0:
            elig += 1
    if elig >= 2:
        n += 1
print(n)
PY
}

run_with_guard() {
  local name="$1"; shift
  local attempt=1
  local logf="$LOG_DIR/${name}.out"
  while (( attempt <= MAX_ATTEMPTS )); do
    local avail; avail="$(mem_available_mb)"
    log "$name attempt=$attempt/$MAX_ATTEMPTS avail=${avail}MB"
    local wait_i=0
    while (( avail < AVAIL_MIN_MB )); do
      wait_i=$((wait_i+1))
      (( wait_i > 120 )) && break
      log "$name wait low-mem avail=${avail}MB"
      sleep "$BACKOFF_S"
      avail="$(mem_available_mb)"
    done
    set +e
    "$@" >>"$logf" 2>&1 &
    local pid=$! rc=0 reason=""
    while kill -0 "$pid" 2>/dev/null; do
      avail="$(mem_available_mb)"
      if (( avail < AVAIL_MIN_MB )); then
        log "$name LOW_MEM avail=${avail}MB — kill (will resume)"
        kill_tree "$pid"; wait "$pid" 2>/dev/null; rc=137; reason=low_mem; break
      fi
      sleep "$POLL_S"
    done
    if [[ -z "$reason" ]]; then wait "$pid"; rc=$?; fi
    set -e
    if (( rc == 0 )); then
      log "$name OK"; return 0
    fi
    if (( rc == 75 || rc == 137 || rc == 9 )); then
      log "$name recycle rc=$rc reason=${reason:-none}"
      attempt=$((attempt+1))
      sleep "$BACKOFF_S"
      continue
    fi
    log "$name FAIL rc=$rc reason=${reason:-none}; sleep ${BACKOFF_S}s"
    sleep "$BACKOFF_S"
    attempt=$((attempt+1))
  done
  log "$name gave up"; return 1
}

merge_extra_into_pool() {
  "$PY" - "$POOL" "$EXTRA" <<'PY'
import json, shutil, sys
from pathlib import Path
pool, extra = Path(sys.argv[1]), Path(sys.argv[2])
pt = json.loads((pool / "tasks.json").read_text())
et = json.loads((extra / "tasks.json").read_text())
have = {t["task_id"] for t in pt["tasks"]}
added = 0
(pool / "candidates").mkdir(exist_ok=True)
(pool / "curve_masks").mkdir(exist_ok=True)
for t in et["tasks"]:
    if t["task_id"] in have:
        continue
    for c in t.get("candidates") or []:
        mp = c.get("mask_npz")
        if not mp:
            continue
        mp = Path(mp)
        if mp.is_file():
            dst = pool / "curve_masks" / mp.name
            shutil.copy2(mp, dst)
            c["mask_npz"] = str(dst)
    src = extra / "candidates" / f"{t['task_id']}.json"
    if src.is_file():
        # refresh candidate file with rewritten mask paths
        (pool / "candidates" / f"{t['task_id']}.json").write_text(json.dumps(t, indent=2))
    pt["tasks"].append(t)
    have.add(t["task_id"])
    added += 1
(pool / "tasks.json").write_text(json.dumps({"tasks": pt["tasks"]}, indent=2))
man_p = pool / "pool_manifest.json"
if man_p.is_file():
    man = json.loads(man_p.read_text())
    man["task_ids"] = [t["task_id"] for t in pt["tasks"]]
    man["n_cal"] = sum(1 for t in pt["tasks"] if t.get("split") == "e08_calibration")
    man["n_test"] = sum(1 for t in pt["tasks"] if t.get("split") == "e08_test")
    man_p.write_text(json.dumps(man, indent=2))
print(f"merged added={added} total={len(pt['tasks'])}")
PY
}

log "=== E08 EXPAND PENTAGON START target=$QUALITY_TARGET_TASKS ==="
done_n=$(quality_done "$ROWS")
log "current quality all4=$done_n usable_C1ge2=$(c1_ge2 "$POOL") tasks=$(python3 -c "import json;print(len(json.load(open('$POOL/tasks.json'))['tasks']))")"

round=0
while true; do
  done_n=$(quality_done "$ROWS")
  if (( done_n >= QUALITY_TARGET_TASKS )); then
    log "quality target met $done_n/$QUALITY_TARGET_TASKS"
    break
  fi
  usable=$(c1_ge2 "$POOL")
  if (( usable < QUALITY_TARGET_TASKS )); then
    round=$((round+1))
    log "need more usable tasks usable=$usable target=$QUALITY_TARGET_TASKS; build extra round=$round"
    rm -rf "$EXTRA"
    mkdir -p "$EXTRA"
    "$PY" -m new_experiment.experiments.e08_downstream_robot.build_pool \
      --object-id "$OBJ" \
      --config "$CFG" \
      --output "$EXTRA" \
      --n-cal "$N_EXTRA_CAL" \
      --n-test "$N_EXTRA_TEST" \
      --n-curves "$N_CURVES" \
      --c-star "$CSTAR" \
      --seed $((200 + round)) \
      --exclude-pool "$POOL/tasks.json" \
      >>"$LOG_DIR/build_extra_r${round}.out" 2>&1
    # verify extra in place
    stall=0 prev=-1
    while true; do
      left=$(unverified_curves "$EXTRA")
      log "PHASE extra verify left=$left"
      if (( left == 0 )); then break; fi
      run_with_guard "extra_verify_r${round}" \
        "$PY" -m new_experiment.experiments.e08_downstream_robot.verify_curves \
        --pool "$EXTRA" --object-id "$OBJ" --max-curves "$N_CURVES" --max-new-tasks 1
      left=$(unverified_curves "$EXTRA")
      if (( left == 0 )); then break; fi
      if (( left == prev )); then
        stall=$((stall+1))
        (( stall >= 3 )) && { log "extra verify stalled"; break; }
      else
        stall=0
      fi
      prev=$left
    done
    merge_extra_into_pool | tee -a "$LOG_DIR/watchdog.log"
    log "after merge usable_C1ge2=$(c1_ge2 "$POOL") tasks=$(python3 -c "import json;print(len(json.load(open('$POOL/tasks.json'))['tasks']))")"
  fi

  # quality resume
  stall=0 prev=-1
  while true; do
    done_n=$(quality_done "$ROWS")
    log "PHASE quality all4=$done_n target=$QUALITY_TARGET_TASKS"
    if (( done_n >= QUALITY_TARGET_TASKS )); then break; fi
    usable=$(c1_ge2 "$POOL")
    if (( usable <= done_n )); then
      log "no unused usable tasks (usable=$usable done=$done_n); need another expand"
      break
    fi
    run_with_guard quality_c1 \
      "$PY" -m new_experiment.experiments.e08_downstream_robot.run_fixed_m \
      --config "$CFG" --pool "$POOL" --output "$OUT" --object-id "$OBJ" \
      --grasp-subsets G10 --action-types release \
      --groups "Min-J-C1,Max-J-C1,Random-C1,Max-W1" \
      --c-star "$CSTAR" --evaluation-objective quality \
      --skeleton-budget 0 --scan-cap 0 --skel-order heuristic \
      --n-replicates 1 \
      --rrt-max-time 12 --seed 101 --resume \
      --max-new-tasks "$MAX_NEW_TASKS"
    rc=$?
    done_n=$(quality_done "$ROWS")
    if (( rc == 0 )); then
      log "run_fixed_m exited 0 done=$done_n/$QUALITY_TARGET_TASKS"
      if (( done_n >= QUALITY_TARGET_TASKS )); then break; fi
      stall=$((stall+1))
      if (( stall >= 3 )); then
        log "quality stalled/exhausted at $done_n; expand again if needed"
        break
      fi
      sleep "$BACKOFF_S"
      continue
    fi
    if (( done_n == prev )); then stall=$((stall+1)); else stall=0; fi
    prev=$done_n
    if (( stall >= 8 )); then
      log "quality no progress; stop cycle"
      break
    fi
  done
  if (( round >= 5 )); then
    log "hit max expand rounds; stop at done=$(quality_done "$ROWS")"
    break
  fi
done

"$PY" -m new_experiment.experiments.e08_downstream_robot.analyze_quality \
  --rows "$ROWS" --output "$ROOT/$OUT/analysis" \
  --bootstrap 2000 --seed 101 --p-sweep 1,10,50 \
  >>"$LOG_DIR/analyze.out" 2>&1 || true

log "=== E08 EXPAND PENTAGON DONE all4=$(quality_done "$ROWS") ==="
