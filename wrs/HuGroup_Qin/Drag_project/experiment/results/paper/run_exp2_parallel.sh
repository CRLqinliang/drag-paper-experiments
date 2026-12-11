#!/usr/bin/env bash
# Exp.2 dual-parallel: run two cases at a time, resume from on-disk batches.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

BO_DIR=experiment/results/paper/bo_v2
OUT_DIR=experiment/results/paper/exp2_v2
FULL_CACHE=experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl
BASE_CONFIG=experiment/pipelines/pipeline_configs/core_exp.example.json
CKPT=family_aware_ebm/checkpoints/family_aware_ebm/best.pt
LOG_DIR="$OUT_DIR/logs"
PYTHON_BIN="${PYTHON_BIN:-/home/lqin/miniconda3/envs/wrs/bin/python}"

# Dual workers ~2x RSS; keep each under ~10GB and smaller batches.
TASKS_PER_WORKER=2
MAX_RSS_MB=10000

export PYTHONPATH=.
mkdir -p "$OUT_DIR" "$LOG_DIR"

log() { echo "[exp2_parallel] $(date +%H:%M:%S) $*"; }

run_case() {
  local case="$1"
  local logfile="$LOG_DIR/${case}.log"
  log "start case=$case -> $logfile"
  "$PYTHON_BIN" -m experiment.pipelines.cli.run_exp2_v2 \
    --base_config "$BASE_CONFIG" \
    --cache "$FULL_CACHE" \
    --family_aware_checkpoint "$CKPT" \
    --bo_dir "$BO_DIR" \
    --out_dir "$OUT_DIR" \
    --cases "$case" \
    --n_cal 20 --n_test 100 --seed 0 \
    --S 10 --K 5 --opt_steps 10 \
    --tasks_per_worker "$TASKS_PER_WORKER" \
    --max_rss_mb "$MAX_RSS_MB" \
    >"$logfile" 2>&1
  local rc=$?
  log "finish case=$case rc=$rc"
  return $rc
}

wait_pair() {
  local p1="$1" c1="$2" p2="$3" c2="$4"
  local rc1=0 rc2=0
  wait "$p1" || rc1=$?
  wait "$p2" || rc2=$?
  if [ "$rc1" -ne 0 ] || [ "$rc2" -ne 0 ]; then
    log "ERROR: pair failed ($c1 rc=$rc1, $c2 rc=$rc2)"
    return 1
  fi
  return 0
}

log "writing preset_weights_v2.json"
"$PYTHON_BIN" -m experiment.pipelines.cli.apply_bo_v2_presets --bo_dir "$BO_DIR"

log "wave 1: feasible_preserve + feasible_connectivity"
run_case feasible_preserve &
PID_FP=$!
run_case feasible_connectivity &
PID_FC=$!
wait_pair "$PID_FP" feasible_preserve "$PID_FC" feasible_connectivity

log "wave 2: infeasible_preserve + infeasible_connectivity"
run_case infeasible_preserve &
PID_IP=$!
run_case infeasible_connectivity &
PID_IC=$!
wait_pair "$PID_IP" infeasible_preserve "$PID_IC" infeasible_connectivity

log "final merge of four-case summary"
"$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path
from experiment.pipelines.cli.run_exp2_v2 import _try_merge_all_case_summaries
from experiment.protocol_v2.exp2_v2 import write_four_case_tex

out = Path("experiment/results/paper/exp2_v2")
base = {
    "protocol_version": "j_shgdp_v1_case_aware",
    "cache": "experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl",
    "bo_dir": "experiment/results/paper/bo_v2",
    "parallel": True,
    "cases": {},
    "task_splits": {},
}
# Prefer richest partial summary as seed.
for p in sorted(out.glob("exp2_v2_summary__*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    if len(d.get("cases") or {}) >= len(base.get("cases") or {}):
        base = d
merged = _try_merge_all_case_summaries(out, base)
(out / "exp2_v2_summary.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
write_four_case_tex(merged, out / "four_case_exp.tex")
print("[merge] cases=", sorted((merged.get("cases") or {}).keys()))
print("[merge] ->", out / "exp2_v2_summary.json")
PY

log "generating qualitative 5+5 figures"
"$PYTHON_BIN" -m experiment.pipelines.cli.run_qualitative_v2 \
  --base_config "$BASE_CONFIG" \
  --cache "$FULL_CACHE" \
  --family_aware_checkpoint "$CKPT" \
  --bo_dir "$BO_DIR" \
  --out_dir "$OUT_DIR/figures" \
  --ids_json "$OUT_DIR/figures/qualitative_ids.json" \
  --n_each 5

cp "$OUT_DIR/four_case_exp.tex" paper/tables/ 2>/dev/null || cp "$OUT_DIR/four_case_exp.tex" paper/ 2>/dev/null || true
log "done -> $OUT_DIR/exp2_v2_summary.json"
