#!/usr/bin/env bash
# Re-run Exp.1 then Exp.2 with mu_rg=mu_sw=1.0 (equal release weights).
# Uses fresh output dirs so old mu_sw=0.5 results are not mixed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/lqin/miniconda3/envs/wrs/bin/python}"
BASE_CONFIG=experiment/pipelines/pipeline_configs/core_exp.example.json
FULL_CACHE=experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl
CKPT=family_aware_ebm/checkpoints/family_aware_ebm/best.pt
BO_DIR=experiment/results/paper/bo_v2

EXP1_OUT=experiment/results/paper/exp1_v2_mu1
EXP2_OUT=experiment/results/paper/exp2_v2_mu1
LOG_ROOT=experiment/results/paper/logs_mu1
mkdir -p "$EXP1_OUT" "$EXP2_OUT/logs" "$LOG_ROOT"

export PYTHONPATH=.
log() { echo "[mu1_rerun] $(date '+%F %T') $*"; }

log "=== Exp.1 start -> $EXP1_OUT ==="
"$PYTHON_BIN" -m experiment.pipelines.cli.run_exp1_v2 \
  --base_config "$BASE_CONFIG" \
  --cache "$FULL_CACHE" \
  --family_aware_checkpoint "$CKPT" \
  --n_tasks 20 \
  --n_calibration_tasks 5 \
  --n_random 4 \
  --n_optimized 4 \
  --seed 0 \
  --S 30 \
  --opt_steps 10 \
  --tasks_per_worker 2 \
  --max_rss_mb 16000 \
  --out_dir "$EXP1_OUT" \
  >"$LOG_ROOT/exp1_v2_mu1.log" 2>&1
log "=== Exp.1 done ==="

log "=== Exp.1 plots ==="
"$PYTHON_BIN" -m experiment.pipelines.cli.plot_exp1_v2 \
  --out_dir "$EXP1_OUT" \
  >>"$LOG_ROOT/exp1_v2_mu1.log" 2>&1 || log "WARN: plot_exp1_v2 failed (non-fatal)"
if [[ -f "$EXP1_OUT/exp1_j_path_spectrum.pdf" ]]; then
  cp -f "$EXP1_OUT/exp1_j_path_spectrum.pdf" paper/imgs/exp1_j_path_spectrum.pdf
  log "copied spectrum pdf -> paper/imgs/"
fi

log "=== Exp.2 start -> $EXP2_OUT (BO presets from $BO_DIR; SoftDP/HG-DP use mu_sw=1.0) ==="
"$PYTHON_BIN" -m experiment.pipelines.cli.apply_bo_v2_presets --bo_dir "$BO_DIR"

run_case() {
  local case="$1"
  local logfile="$EXP2_OUT/logs/${case}.log"
  log "start case=$case -> $logfile"
  "$PYTHON_BIN" -m experiment.pipelines.cli.run_exp2_v2 \
    --base_config "$BASE_CONFIG" \
    --cache "$FULL_CACHE" \
    --family_aware_checkpoint "$CKPT" \
    --bo_dir "$BO_DIR" \
    --out_dir "$EXP2_OUT" \
    --cases "$case" \
    --n_cal 30 --n_test 100 --seed 0 \
    --S 10 --K 5 --opt_steps 10 \
    --tasks_per_worker 2 \
    --max_rss_mb 16000 \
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

log "wave 1: FP + FC"
run_case feasible_preserve &
PID_FP=$!
run_case feasible_connectivity &
PID_FC=$!
wait_pair "$PID_FP" feasible_preserve "$PID_FC" feasible_connectivity

log "wave 2: IP + IC"
run_case infeasible_preserve &
PID_IP=$!
run_case infeasible_connectivity &
PID_IC=$!
wait_pair "$PID_IP" infeasible_preserve "$PID_IC" infeasible_connectivity

log "final merge"
"$PYTHON_BIN" - <<PY
import json
from pathlib import Path
from experiment.pipelines.cli.run_exp2_v2 import _try_merge_all_case_summaries
from experiment.protocol_v2.exp2_v2 import write_four_case_tex

out = Path("$EXP2_OUT")
base = {
    "protocol_version": "j_shgdp_v1_case_aware_mu1",
    "cache": "$FULL_CACHE",
    "bo_dir": "$BO_DIR",
    "mu_rg": 1.0,
    "mu_sw": 1.0,
    "parallel": True,
    "cases": {},
    "task_splits": {},
}
for p in sorted(out.glob("exp2_v2_summary__*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    if len(d.get("cases") or {}) >= len(base.get("cases") or {}):
        base = d
merged = _try_merge_all_case_summaries(out, base)
merged["mu_rg"] = 1.0
merged["mu_sw"] = 1.0
(out / "exp2_v2_summary.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
write_four_case_tex(merged, out / "four_case_exp.tex")
print("[merge] cases=", sorted((merged.get("cases") or {}).keys()))
PY

log "ALL DONE"
log "Exp1: $EXP1_OUT"
log "Exp2: $EXP2_OUT"
