#!/usr/bin/env bash
# IC Recovery >85% staged campaign. Subcommands never auto-cross gates.
#
# Usage:
#   ./_run_ic_recovery85.sh freeze-holdout
#   ./_run_ic_recovery85.sh controls
#   ./_run_ic_recovery85.sh control-resolution
#   ./_run_ic_recovery85.sh summarize-control
#   ./_run_ic_recovery85.sh progressive
#   ./_run_ic_recovery85.sh summarize-progressive
#   ./_run_ic_recovery85.sh failure-audit
#   ./_run_ic_recovery85.sh failure-branch
#   ./_run_ic_recovery85.sh freeze-manifest
#   ./_run_ic_recovery85.sh full-development
#   ./_run_ic_recovery85.sh summarize-dev
#   ./_run_ic_recovery85.sh confirmation          # only after 26/30×3
#   ./_run_ic_recovery85.sh summarize-confirm
#   ./_run_ic_recovery85.sh holdout-eval          # only after confirmation PASS
set -euo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"

BO_DIR=experiment/results/paper/bo_ic
OUT_ROOT="${OUT_ROOT:-$BO_DIR/recovery85}"
COMMON=(
  --base_config experiment/pipelines/pipeline_configs/core_exp.example.json
  --bo_dir "$BO_DIR"
  --device cuda
)

ts() { date +%Y-%m-%dT%H:%M:%S; }
log() { echo "[$(ts)] $*" | tee -a "$OUT_ROOT/run.log"; }

mkdir -p "$OUT_ROOT" "$OUT_ROOT/control_resolution" "$OUT_ROOT/progressive" "$OUT_ROOT/full_protocol"

cmd="${1:-}"
if [[ -z "$cmd" ]]; then
  echo "usage: $0 {freeze-holdout|controls|control-resolution|summarize-control|progressive|summarize-progressive|failure-audit|failure-branch|freeze-manifest|full-development|summarize-dev|confirmation|summarize-confirm|holdout-eval}" >&2
  exit 2
fi

run_ctrl() {
  local n_ctrl="$1"
  local seed_rep="$2"
  log "START control_resolution n_ctrl=${n_ctrl} seed_rep=${seed_rep}"
  "$PY" -m experiment.pipelines.cli.run_ic_control_resolution "${COMMON[@]}" \
    --out_dir "$OUT_ROOT/control_resolution" \
    --condition run --seed_rep "$seed_rep" --n_ctrl "$n_ctrl" --panel primary \
    2>&1 | tee -a "$OUT_ROOT/run.log"
  log "DONE control_resolution n_ctrl=${n_ctrl} seed_rep=${seed_rep}"
}

run_prog() {
  local mode="$1"
  local seed_rep="$2"
  local n_ctrl="${3:-8}"
  log "START progressive mode=${mode} seed_rep=${seed_rep} n_ctrl=${n_ctrl}"
  "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
    --out_dir "$OUT_ROOT" --condition progressive --mode "$mode" \
    --seed_rep "$seed_rep" --n_ctrl "$n_ctrl" --panel primary \
    2>&1 | tee -a "$OUT_ROOT/run.log"
  log "DONE progressive mode=${mode} seed_rep=${seed_rep}"
}

run_full() {
  local phase="$1"
  local seed_rep="$2"
  log "START full_protocol phase=${phase} seed_rep=${seed_rep}"
  "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
    --out_dir "$OUT_ROOT" --condition full_protocol --phase "$phase" \
    --seed_rep "$seed_rep" --protocol_json "$OUT_ROOT/frozen_manifest.json" \
    2>&1 | tee -a "$OUT_ROOT/run.log"
  log "DONE full_protocol phase=${phase} seed_rep=${seed_rep}"
}

case "$cmd" in
  freeze-holdout)
    log "START freeze_holdout"
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" --condition freeze_holdout --holdout_n 30 --holdout_seed 85 \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    log "DONE freeze_holdout"
    ;;
  controls)
    "$PY" -m experiment.pipelines.cli.run_ic_control_resolution "${COMMON[@]}" \
      --out_dir "$OUT_ROOT/control_resolution" --condition controls \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  control-resolution)
    for n in 8 13; do
      for r in 0 1 2; do
        run_ctrl "$n" "$r"
      done
    done
    "$PY" -m experiment.pipelines.cli.run_ic_control_resolution "${COMMON[@]}" \
      --out_dir "$OUT_ROOT/control_resolution" --condition summarize \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  summarize-control)
    "$PY" -m experiment.pipelines.cli.run_ic_control_resolution "${COMMON[@]}" \
      --out_dir "$OUT_ROOT/control_resolution" --condition summarize \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  progressive)
    # n_ctrl from control-resolution recommendation if available
    NCTRL=8
    if [[ -f "$OUT_ROOT/control_resolution/summary_control_resolution.json" ]]; then
      NCTRL=$("$PY" - <<'PY'
import json
from pathlib import Path
p=Path("experiment/results/paper/bo_ic/recovery85/control_resolution/summary_control_resolution.json")
s=json.loads(p.read_text())
print(13 if s.get("gate",{}).get("passed") else 8)
PY
)
    fi
    log "progressive using n_ctrl=${NCTRL}"
    for mode in progressive independent; do
      for r in 0 1 2; do
        run_prog "$mode" "$r" "$NCTRL"
      done
    done
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" --condition progressive_summarize \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  summarize-progressive)
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" --condition progressive_summarize \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  failure-audit)
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" --condition failure_audit \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  failure-branch)
    for r in 0 1 2; do
      log "START failure_branch seed_rep=${r}"
      "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
        --out_dir "$OUT_ROOT" --condition failure_branch --seed_rep "$r" --panel primary \
        2>&1 | tee -a "$OUT_ROOT/run.log"
      log "DONE failure_branch seed_rep=${r}"
    done
    ;;
  freeze-manifest)
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" --condition freeze_manifest \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  full-development)
    if [[ ! -f "$OUT_ROOT/frozen_manifest.json" ]]; then
      echo "missing frozen_manifest.json; run freeze-manifest first" >&2
      exit 1
    fi
    for r in 0 1 2; do
      run_full development "$r"
    done
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" --condition full_summarize --phase development \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  summarize-dev)
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" --condition full_summarize --phase development \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  confirmation)
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" --condition confirmation_gate \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    for r in 0 1 2; do
      run_full confirmation "$r"
    done
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" --condition full_summarize --phase confirmation \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  summarize-confirm)
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" --condition full_summarize --phase confirmation \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;
  holdout-eval)
    for r in 0 1 2; do
      log "START holdout_eval seed_rep=${r}"
      "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
        --out_dir "$OUT_ROOT" --condition holdout_eval --seed_rep "$r" \
        --protocol_json "$OUT_ROOT/frozen_manifest.json" \
        2>&1 | tee -a "$OUT_ROOT/run.log"
      log "DONE holdout_eval seed_rep=${r}"
    done
    ;;
  *)
    echo "unknown command: $cmd" >&2
    exit 2
    ;;
esac
