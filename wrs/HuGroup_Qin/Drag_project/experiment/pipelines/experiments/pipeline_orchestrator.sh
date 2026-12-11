#!/usr/bin/env bash
# Auto-advance paper experiments (main line: Exp1 + Exp2):
#   Exp1 (consistency) -> BO x4 -> four-case table -> qualitative 5+5 figure
#   -> [appendix] objective ablation (non-gating).
# Every compute phase uses its dedicated *watchdog* CLI (OOM restart + resume).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH=.

CONFIG="$PROJECT_ROOT/experiment/pipelines/pipeline_configs/core_exp.example.json"
DATASET_FULL="$PROJECT_ROOT/experiment/results/paper/dataset"
FULL_CACHE="$PROJECT_ROOT/experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl"

LOG="$PROJECT_ROOT/experiment/results/paper/pipeline_orchestrator.log"
EXP1_OUT="experiment/results/paper/exp1_consistency"
ABLATION_OUT="experiment/results/paper/appendix_ablation"
BO_FEAS_PRES_OUT="experiment/results/paper/bo_feasible_preserve"
BO_FEAS_CONN_OUT="experiment/results/paper/bo_feasible_conn"
BO_INF_PRES_OUT="experiment/results/paper/bo_infeasible_preserve"
BO_INF_CONN_OUT="experiment/results/paper/bo_infeasible"
PAPER_OUT="experiment/results/paper/full_run1"
QUAL_OUT="experiment/results/paper/figures/qualitative_cases"
POLL_SEC="${POLL_SEC:-120}"

log() { echo "[orchestrator $(date '+%Y-%m-%d %H:%M:%S')] $*"; }

BO_STUDIES=(
  feasible_preserve
  feasible_connectivity
  infeasible_preserve
  infeasible_ctrl
)

bo_out_for_study() {
  case "$1" in
    feasible_preserve)     echo "$BO_FEAS_PRES_OUT" ;;
    feasible_connectivity) echo "$BO_FEAS_CONN_OUT" ;;
    infeasible_preserve)   echo "$BO_INF_PRES_OUT" ;;
    infeasible_ctrl)       echo "$BO_INF_CONN_OUT" ;;
    *) return 1 ;;
  esac
}

# Match exact --sweep_out (avoid bo_infeasible matching bo_infeasible_preserve).
_sweep_out_in_line() {
  local line="$1" sweep_out="$2"
  [[ "$line" == *"--sweep_out ${sweep_out}"* ]] \
    || [[ "$line" == *"--sweep_out=${sweep_out}"* ]]
}

_process_lines() {
  local module="$1" sweep_out="$2" want="$3"
  local line
  while IFS= read -r line; do
    [[ "$line" == *python*"-m experiment.pipelines.cli.${module}"* ]] || continue
    [[ "$line" == *cursorsandbox* ]] && continue
    [[ "$line" == *"builtin eval"* ]] && continue
    _sweep_out_in_line "$line" "$sweep_out" || continue
    case "$want" in
      watchdog) [[ "$line" == *"watchdog"* ]] && return 0 ;;
      worker)   [[ "$line" != *"watchdog"* ]] && return 0 ;;
      any)      return 0 ;;
    esac
  done < <(pgrep -af "cli.${module}" 2>/dev/null || true)
  return 1
}

phase_alive() { _process_lines "$1" "$2" any; }

start_exp1_watchdog() {
  mkdir -p "$EXP1_OUT"
  log "starting Exp1 watchdog -> ${EXP1_OUT}"
  nohup python3 -m experiment.pipelines.cli.run_consistency_watchdog \
    --base_config "$CONFIG" \
    --dataset_dir "$DATASET_FULL" \
    --precomputed "$FULL_CACHE" \
    --n_perturb 5 \
    --k 10 \
    --sweep_out "$EXP1_OUT" \
    >> "${EXP1_OUT}/watchdog_stdout.log" 2>&1 &
  log "Exp1 watchdog pid=$!"
}

start_ablation_watchdog() {
  mkdir -p "$ABLATION_OUT"
  log "starting appendix ablation watchdog -> ${ABLATION_OUT}"
  nohup python3 -m experiment.pipelines.cli.run_paper_tables_watchdog \
    --base_config "$CONFIG" \
    --dataset_dir "$DATASET_FULL" \
    --precomputed "$FULL_CACHE" \
    --table table_c_ablation \
    --sweep_out "$ABLATION_OUT" \
    >> "${ABLATION_OUT}/watchdog_stdout.log" 2>&1 &
  log "ablation watchdog pid=$!"
}

start_bo_watchdog() {
  local study="$1" out="$2"
  mkdir -p "$out"
  log "starting BO ${study} watchdog -> ${out} (n_trials=30, max_traj=30)"
  nohup python3 -m experiment.pipelines.cli.run_bo_watchdog \
    --base_config "$CONFIG" \
    --dataset_dir "$DATASET_FULL" \
    --precomputed "$FULL_CACHE" \
    --study "$study" \
    --n_trials 30 \
    --max_traj 30 \
    --sweep_out "$out" \
    >> "${out}/watchdog_stdout.log" 2>&1 &
  log "BO ${study} watchdog pid=$!"
}

start_paper_watchdog() {
  mkdir -p "$PAPER_OUT"
  log "starting four-case (table_b_four_case) watchdog -> ${PAPER_OUT}"
  nohup python3 -m experiment.pipelines.cli.run_paper_tables_watchdog \
    --base_config "$CONFIG" \
    --dataset_dir "$DATASET_FULL" \
    --precomputed "$FULL_CACHE" \
    --table table_b_four_case \
    --preset_weights_path "${DATASET_FULL}/preset_weights.json" \
    --sweep_out "$PAPER_OUT" \
    >> "${PAPER_OUT}/watchdog_stdout.log" 2>&1 &
  log "paper watchdog pid=$!"
}

run_qualitative() {
  log "running qualitative 5+5 figure -> ${QUAL_OUT}"
  python3 -m experiment.pipelines.cli.run_qualitative_cases \
    --base_config "$CONFIG" \
    --dataset_dir "$DATASET_FULL" \
    --precomputed "$FULL_CACHE" \
    --preset_weights_path "${DATASET_FULL}/preset_weights.json" \
    --out_dir "$QUAL_OUT"
}

ensure_exp1_watchdog() {
  if ! phase_alive run_consistency "$EXP1_OUT"; then start_exp1_watchdog; fi
}

ensure_ablation_watchdog() {
  if ! phase_alive run_paper_tables "$ABLATION_OUT"; then start_ablation_watchdog; fi
}

bo_study_done() {
  local study="$1" out="$2"
  python3 - <<PY
import json, sys
from pathlib import Path
p = Path("${out}") / "${study}_best.json"
if not p.exists():
    sys.exit(1)
v = json.load(open(p)).get("best_value")
sys.exit(0 if v is not None and float(v) > -1e5 else 1)
PY
}

stop_bo_for_out() {
  local out="$1" line pid
  while IFS= read -r line; do
    [[ "$line" == *cursorsandbox* ]] && continue
    _sweep_out_in_line "$line" "$out" || continue
    [[ "$line" == *"cli.run_bo"* ]] || continue
    pid="${line%% *}"
    log "stopping BO pid=${pid} (${out})"
    kill -TERM "$pid" 2>/dev/null || true
  done < <(pgrep -af "cli.run_bo" 2>/dev/null || true)
  sleep 2
  while IFS= read -r line; do
    [[ "$line" == *cursorsandbox* ]] && continue
    _sweep_out_in_line "$line" "$out" || continue
    [[ "$line" == *"cli.run_bo"* ]] || continue
    pid="${line%% *}"
    kill -KILL "$pid" 2>/dev/null || true
  done < <(pgrep -af "cli.run_bo" 2>/dev/null || true)
}

current_bo_study() {
  local study out
  for study in "${BO_STUDIES[@]}"; do
    out="$(bo_out_for_study "$study")"
    if ! bo_study_done "$study" "$out"; then
      echo "$study"
      return 0
    fi
  done
  return 1
}

# Run BO studies one at a time (single GPU). Stop stray workers/watchdogs for other outs.
ensure_bo_sequential() {
  local study out current
  if ! current="$(current_bo_study)"; then
    return 0
  fi
  local current_out
  current_out="$(bo_out_for_study "$current")"
  for study in "${BO_STUDIES[@]}"; do
    out="$(bo_out_for_study "$study")"
    [[ "$out" == "$current_out" ]] && continue
    if phase_alive run_bo "$out"; then
      log "BO sequential: stopping finished/pending study ${study} (${out})"
      stop_bo_for_out "$out"
    fi
  done
  if ! phase_alive run_bo "$current_out"; then
    log "BO sequential: starting ${current} -> ${current_out}"
    start_bo_watchdog "$current" "$current_out"
  fi
}

ensure_paper_watchdog() {
  if ! phase_alive run_paper_tables "$PAPER_OUT"; then start_paper_watchdog; fi
}

exp1_done() { [[ -f "${EXP1_OUT}/consistency_summary.json" ]]; }

exp1_progress() {
  python3 - <<'PY'
import json
from pathlib import Path
p = Path("experiment/results/paper/exp1_consistency/consistency_progress.json")
if p.exists():
    d = json.load(open(p))
    print(f"done={len(d.get('done_tids',[]))}/100 entries={len(d.get('entries',[]))}")
else:
    print("done=0/100 (first tid in progress)")
PY
}

check_exp1_gate() {
  python3 - <<'PY'
import json, sys
from pathlib import Path
p = Path("experiment/results/paper/exp1_consistency/consistency_summary.json")
d = json.load(open(p))
rm = d.get("ranking_methods", {})
rand = rm.get("random", {})
candidates = ("sdp_plus_pose_plus_bal", "sdp_plus_pose", "ebm_softdp")
primary_key = next((k for k in candidates if k in rm and rm[k].get("enrich_at_k") is not None), None)
if primary_key is None:
    print("gate: no composition candidate with enrich_at_k")
    sys.exit(1)
prim = rm[primary_key]
rho, kap = prim.get("spearman_rho"), prim.get("kendall_tau")
en_prim, en_rand = prim.get("enrich_at_k"), rand.get("enrich_at_k")
parts = [f"primary={primary_key} rho={rho} kappa={kap} enrich={en_prim} enrich_rand={en_rand}"]
print(" ".join(parts))
ok = (
    rho is not None and float(rho) > 0
    and kap is not None and float(kap) > 0
    and en_prim is not None and en_rand is not None
    and float(en_prim) < float(en_rand)
)
sys.exit(0 if ok else 1)
PY
}

ablation_done() { [[ -f "${ABLATION_OUT}/paper_tables_master.json" ]]; }

ablation_progress() {
  n=$(find "$ABLATION_OUT" -name '*_summary.json' 2>/dev/null | wc -l)
  echo "job_summaries=${n}/7 (appendix ablation)"
}

bo_done() {
  python3 - <<'PY'
import json, sys
from pathlib import Path
paths = [
    Path("experiment/results/paper/bo_feasible_preserve/feasible_preserve_best.json"),
    Path("experiment/results/paper/bo_feasible_conn/feasible_connectivity_best.json"),
    Path("experiment/results/paper/bo_infeasible_preserve/infeasible_preserve_best.json"),
    Path("experiment/results/paper/bo_infeasible/infeasible_ctrl_best.json"),
]
for p in paths:
    if not p.exists():
        sys.exit(1)
    d = json.load(open(p))
    v = d.get("best_value")
    if v is None or float(v) <= -1e5:
        sys.exit(1)
sys.exit(0)
PY
}

bo_progress() {
  local current="${1:-}"
  python3 - <<PY
import sqlite3
from pathlib import Path
def n(db):
    p = Path(db)
    if not p.exists():
        return 0
    return sqlite3.connect(p).execute("select count(*) from trials where state='COMPLETE'").fetchone()[0]
cur = "${current}" or "?"
print(f"current={cur} "
      f"feasible_preserve={n('experiment/results/paper/bo_feasible_preserve/feasible_preserve_study.db')}/30 "
      f"feasible_connectivity={n('experiment/results/paper/bo_feasible_conn/feasible_connectivity_study.db')}/30 "
      f"infeasible_preserve={n('experiment/results/paper/bo_infeasible_preserve/infeasible_preserve_study.db')}/30 "
      f"infeasible_ctrl={n('experiment/results/paper/bo_infeasible/infeasible_ctrl_study.db')}/30")
PY
}

apply_presets() {
  python3 - <<'PY'
from experiment.pipelines.experiments.bo_common import apply_bo_to_presets
from pathlib import Path
feas_pres = Path("experiment/results/paper/bo_feasible_preserve/feasible_preserve_best.json")
feas_conn = Path("experiment/results/paper/bo_feasible_conn/feasible_connectivity_best.json")
inf_pres = Path("experiment/results/paper/bo_infeasible_preserve/infeasible_preserve_best.json")
inf_conn = Path("experiment/results/paper/bo_infeasible/infeasible_ctrl_best.json")
out = Path("experiment/results/paper/dataset/preset_weights.json")
apply_bo_to_presets(feas_pres, feas_conn, inf_pres, inf_conn, out)
print(f"wrote {out}")
PY
}

paper_done() { [[ -f "${PAPER_OUT}/paper_tables_master.json" ]]; }

paper_progress() {
  n=$(find "$PAPER_OUT" -name '*_summary.json' 2>/dev/null | wc -l)
  echo "job_summaries=${n}/4 (table_b_four_case)"
}

qualitative_done() { [[ -f "${QUAL_OUT}/qualitative_manifest.json" ]]; }

log "orchestrator started (poll=${POLL_SEC}s); main line Exp1 -> BO -> four-case -> qualitative -> appendix ablation"

# Phase 1: Exp1
ensure_exp1_watchdog
while ! exp1_done; do
  ensure_exp1_watchdog
  log "Exp1 [watchdog]: $(exp1_progress)"
  sleep "$POLL_SEC"
done
log "Exp1 finished"
if check_exp1_gate; then
  log "Exp1 GATE PASSED -> starting BO"
else
  log "WARNING: Exp1 gate NOT passed; continuing to BO"
fi

# Phase 2: BO x4 (sequential — one study at a time on single GPU)
if ! bo_done; then
  ensure_bo_sequential
  while ! bo_done; do
    ensure_bo_sequential
    cur="$(current_bo_study 2>/dev/null || echo done)"
    log "BO [sequential]: $(bo_progress "$cur")"
    sleep "$POLL_SEC"
  done
  log "BO x4 finished -> apply_presets"
  apply_presets
fi

# Phase 3: Four-case table (full eval set)
if ! paper_done; then
  ensure_paper_watchdog
  while ! paper_done; do
    ensure_paper_watchdog
    log "Four-case [watchdog]: $(paper_progress)"
    sleep "$POLL_SEC"
  done
  log "Four-case finished"
fi

# Phase 4: Qualitative 5+5 figure
if ! qualitative_done; then
  run_qualitative
  log "Qualitative figure finished"
fi

# Phase 5: Appendix ablation (non-gating)
if ! ablation_done; then
  ensure_ablation_watchdog
  while ! ablation_done; do
    ensure_ablation_watchdog
    log "Appendix ablation [watchdog]: $(ablation_progress)"
    sleep "$POLL_SEC"
  done
  log "Appendix ablation finished"
fi

log "PIPELINE COMPLETE. Next: fill main.tex from ${EXP1_OUT}/ + ${PAPER_OUT}/ + ${QUAL_OUT}/ + ${ABLATION_OUT}/"
