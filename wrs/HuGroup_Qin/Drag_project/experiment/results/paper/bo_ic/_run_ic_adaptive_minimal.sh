#!/usr/bin/env bash
# Staged IC adaptive-minimal campaign. Subcommands never auto-cross gates.
#
# Usage:
#   ./_run_ic_adaptive_minimal.sh smoke
#   ./_run_ic_adaptive_minimal.sh seed0
#   ./_run_ic_adaptive_minimal.sh development-rest   # only after Gate A PASS
#   ./_run_ic_adaptive_minimal.sh confirmation        # only after 24/30 on all dev seeds
#   ./_run_ic_adaptive_minimal.sh summarize-dev
#   ./_run_ic_adaptive_minimal.sh summarize-confirm
#   ./_run_ic_adaptive_minimal.sh decision
set -euo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"

BO_DIR=experiment/results/paper/bo_ic
OUT_ROOT="${OUT_ROOT:-$BO_DIR/adaptive_repair_minimal}"
SMOKE_DIR="$OUT_ROOT/_smoke"
COMMON=(
  --base_config experiment/pipelines/pipeline_configs/core_exp.example.json
  --bo_dir "$BO_DIR"
  --device cuda
  --lambda_btl 0
  --cut_window 1
)

ts() { date +%Y-%m-%dT%H:%M:%S; }
log() { echo "[$(ts)] $*" | tee -a "$OUT_ROOT/run.log"; }

mkdir -p "$OUT_ROOT" "$SMOKE_DIR"

cmd="${1:-}"
if [[ -z "$cmd" ]]; then
  echo "usage: $0 {smoke|seed0|development-rest|confirmation|summarize-dev|summarize-confirm|decision}" >&2
  exit 2
fi

run_cell() {
  local phase="$1"
  local seed_rep="$2"
  local out_dir="$3"
  shift 3
  log "START ${phase}_r${seed_rep} out=${out_dir}"
  "$PY" -m experiment.pipelines.cli.run_ic_adaptive_repair "${COMMON[@]}" \
    --out_dir "$out_dir" --condition run --phase "$phase" --seed_rep "$seed_rep" \
    "$@" 2>&1 | tee -a "$OUT_ROOT/run.log"
  log "DONE ${phase}_r${seed_rep}"
}

summarize_phase() {
  local phase="$1"
  local out_dir="$2"
  "$PY" -m experiment.pipelines.cli.run_ic_adaptive_repair "${COMMON[@]}" \
    --out_dir "$out_dir" --condition summarize --phase "$phase" \
    2>&1 | tee -a "$OUT_ROOT/run.log"
}

check_gate_a() {
  "$PY" - <<'PY'
import json, sys
from pathlib import Path
p = Path("experiment/results/paper/bo_ic/adaptive_repair_minimal/summary_development.json")
# Prefer single-seed increments from development_r0 if summary not yet multi-seed.
r0 = Path("experiment/results/paper/bo_ic/adaptive_repair_minimal/development_r0.json")
if not r0.exists() or not json.loads(r0.read_text()).get("complete"):
    print("Gate A blocked: development_r0.json incomplete", file=sys.stderr)
    sys.exit(1)
blob = json.loads(r0.read_text())
inc = blob.get("round_increments")
if not inc:
    from experiment.pipelines.cli.run_ic_adaptive_repair import cell_round_increments
    inc = cell_round_increments(blob)
delta3 = int(inc["delta3"])
print(f"Gate A: delta3={delta3} new_r3={inc.get('new_round3_task_ids')}")
if delta3 < 2:
    print("Gate A FAIL", file=sys.stderr)
    sys.exit(1)
print("Gate A PASS")
PY
}

check_dev_for_confirmation() {
  "$PY" - <<'PY'
import json, sys
from pathlib import Path
p = Path("experiment/results/paper/bo_ic/adaptive_repair_minimal/summary_development.json")
if not p.exists():
    print("missing summary_development.json; run summarize-dev first", file=sys.stderr)
    sys.exit(1)
s = json.loads(p.read_text())
if int(s.get("n_complete_cells", 0)) < 3:
    print("need 3 complete development cells", file=sys.stderr)
    sys.exit(1)
if not s.get("round3_reproducible"):
    print("Round-3 reproducibility FAIL; stop", file=sys.stderr)
    sys.exit(1)
ok = bool(s.get("pass_24_of_30_each_seed"))
r3 = s.get("R3_per_seed", {})
print(f"development R3_per_seed={r3} pass_24={ok}")
if not ok:
    print("Development 24/30 FAIL; do not run confirmation", file=sys.stderr)
    sys.exit(1)
print("Development PASS for confirmation")
PY
}

write_decision() {
  "$PY" - <<'PY'
import json
from datetime import datetime
from pathlib import Path

root = Path("experiment/results/paper/bo_ic/adaptive_repair_minimal")
dev = root / "summary_development.json"
conf = root / "summary_confirmation.json"
r0 = root / "development_r0.json"
decision = {
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "protocol": "adaptive_repair_minimal_n_ctrl8",
    "lambda_btl": 0.0,
    "cut_window": 1,
    "rerun_formal_bo": False,
    "reason": "incomplete",
}
if r0.exists():
    blob = json.loads(r0.read_text())
    decision["seed0_round_increments"] = blob.get("round_increments")
if dev.exists():
    d = json.loads(dev.read_text())
    decision["development"] = {
        "R3_per_seed": d.get("R3_per_seed"),
        "gate_a_seed0": d.get("gate_a_seed0"),
        "round3_reproducible": d.get("round3_reproducible"),
        "pass_24_of_30_each_seed": d.get("pass_24_of_30_each_seed"),
        "round3_new_union": d.get("round3_new_union"),
        "round3_new_repeated_across_seeds": d.get("round3_new_repeated_across_seeds"),
        "stop_notes": d.get("stop_notes"),
    }
    gate = (d.get("gate_a_seed0") or {})
    if gate and not gate.get("pass"):
        decision["reason"] = "Gate A FAIL: Round-3 independent gain < 2 on seed0"
    elif not d.get("round3_reproducible"):
        decision["reason"] = "Round-3 not reproducible across development seeds"
    elif not d.get("pass_24_of_30_each_seed"):
        decision["reason"] = (
            "Development recovered <24/30 on at least one seed; "
            "stop before confirmation; open separate control-resolution plan if needed"
        )
if conf.exists():
    c = json.loads(conf.read_text())
    decision["confirmation"] = c
    decision["rerun_formal_bo"] = bool(c.get("pass_24_of_30_each_seed"))
    decision["reason"] = (
        "CONFIRMATION PASS: each seed >= 24/30"
        if decision["rerun_formal_bo"]
        else "CONFIRMATION FAIL: do not claim 80% / overwrite paper BO"
    )
out = root / "decision.json"
out.write_text(json.dumps(decision, indent=2) + "\n")
print(json.dumps(decision, indent=2))
print(f"wrote {out}")
PY
}

case "$cmd" in
  smoke)
    log "SMOKE two-task development seed0"
    run_cell development 0 "$SMOKE_DIR" \
      --task_ids \
        simple_00194_a001388_s0.0100 \
        simple_00021_a000108_s0.0100
    summarize_phase development "$SMOKE_DIR"
    log "SMOKE_DONE"
    ;;
  seed0)
    log "SEED0 full 30-task Gate A"
    run_cell development 0 "$OUT_ROOT"
    summarize_phase development "$OUT_ROOT"
    check_gate_a
    write_decision
    log "SEED0_DONE"
    ;;
  development-rest)
    log "Checking Gate A before development-rest"
    check_gate_a
    run_cell development 1 "$OUT_ROOT"
    run_cell development 2 "$OUT_ROOT"
    summarize_phase development "$OUT_ROOT"
    write_decision
    log "DEVELOPMENT_REST_DONE"
    ;;
  confirmation)
    log "Checking development gates before confirmation"
    check_dev_for_confirmation
    run_cell confirmation 0 "$OUT_ROOT"
    run_cell confirmation 1 "$OUT_ROOT"
    run_cell confirmation 2 "$OUT_ROOT"
    summarize_phase confirmation "$OUT_ROOT"
    write_decision
    log "CONFIRMATION_DONE"
    ;;
  summarize-dev)
    summarize_phase development "$OUT_ROOT"
    write_decision
    ;;
  summarize-confirm)
    summarize_phase confirmation "$OUT_ROOT"
    write_decision
    ;;
  decision)
    write_decision
    ;;
  *)
    echo "unknown command: $cmd" >&2
    exit 2
    ;;
esac
