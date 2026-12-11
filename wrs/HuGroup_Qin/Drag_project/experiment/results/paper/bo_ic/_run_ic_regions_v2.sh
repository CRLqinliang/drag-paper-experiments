#!/usr/bin/env bash
# IC union broken-region protocol (recovery_regions_v2).
# Does not touch archived recovery85/. Cut-BTL failure branch is disabled.
#
# Usage:
#   ./_run_ic_regions_v2.sh structure-screen
#   ./_run_ic_regions_v2.sh matched-baseline
#   ./_run_ic_regions_v2.sh summarize-structure
#   ./_run_ic_regions_v2.sh summarize-matched
#   ./_run_ic_regions_v2.sh union-cal
#   ./_run_ic_regions_v2.sh freeze-manifest
#   ./_run_ic_regions_v2.sh full-development
#   ./_run_ic_regions_v2.sh summarize-dev
#   ./_run_ic_regions_v2.sh confirmation
#   ./_run_ic_regions_v2.sh summarize-confirm
#   ./_run_ic_regions_v2.sh holdout-eval
set -euo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"

BO_DIR=experiment/results/paper/bo_ic
OUT_ROOT="${OUT_ROOT:-$BO_DIR/recovery_regions_v2}"
COMMON=(
  --base_config experiment/pipelines/pipeline_configs/core_exp.example.json
  --bo_dir "$BO_DIR"
  --device cuda
  --region_mode union_regions
)

ts() { date +%Y-%m-%dT%H:%M:%S; }
log() { echo "[$(ts)] $*" | tee -a "$OUT_ROOT/run.log"; }

mkdir -p "$OUT_ROOT" \
  "$OUT_ROOT/structure_screen" \
  "$OUT_ROOT/matched_baseline/first_cut" \
  "$OUT_ROOT/matched_baseline/union_regions" \
  "$OUT_ROOT/union_cal" \
  "$OUT_ROOT/progressive" \
  "$OUT_ROOT/full_protocol" \
  "$OUT_ROOT/holdout_eval"

cmd="${1:-}"
if [[ -z "$cmd" ]]; then
  echo "usage: $0 {structure-screen|matched-baseline|summarize-structure|summarize-matched|union-cal|freeze-manifest|full-development|summarize-dev|confirmation|summarize-confirm|holdout-eval|campaign}" >&2
  exit 2
fi

run_union_prog() {
  local out_subdir="$1"
  local mode="$2"
  local seed_rep="$3"
  local n_ctrl="$4"
  local cut_window="$5"
  local region_mode="$6"
  log "START progressive out=${out_subdir} mode=${mode} seed=${seed_rep} n_ctrl=${n_ctrl} window=${cut_window}"
  "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
    --out_dir "$OUT_ROOT/$out_subdir" \
    --condition progressive --mode "$mode" --region_mode "$region_mode" \
    --seed_rep "$seed_rep" --n_ctrl "$n_ctrl" --cut_window "$cut_window" \
    --max_patches 3 --k_verify 5 --panel primary \
    2>&1 | tee -a "$OUT_ROOT/run.log"
  log "DONE progressive out=${out_subdir} mode=${mode} seed=${seed_rep}"
}

case "$cmd" in
  structure-screen)
    # Primary panel × seed0 × {n_ctrl=8,13} × {window=0,1}, union_regions only.
    for n_ctrl in 8 13; do
      for win in 0 1; do
        cell="n${n_ctrl}_w${win}"
        mkdir -p "$OUT_ROOT/structure_screen/$cell"
        run_union_prog "structure_screen/$cell" union_regions 0 "$n_ctrl" "$win" union_regions
      done
    done
    "$0" summarize-structure
    ;;

  matched-baseline)
    # Fair S=10/K=5/steps=5/3-round compare: first-cut vs union (frozen structure if present).
    n_ctrl=8
    win=1
    if [[ -f "$OUT_ROOT/structure_screen/selected.json" ]]; then
      n_ctrl=$("$PY" -c "import json;print(json.load(open('$OUT_ROOT/structure_screen/selected.json'))['n_ctrl'])")
      win=$("$PY" -c "import json;print(json.load(open('$OUT_ROOT/structure_screen/selected.json'))['cut_window'])")
    fi
    for seed in 0 1 2; do
      run_union_prog matched_baseline/first_cut progressive "$seed" "$n_ctrl" "$win" first_cut
      run_union_prog matched_baseline/union_regions union_regions "$seed" "$n_ctrl" "$win" union_regions
    done
    "$0" summarize-matched
    ;;

  summarize-structure)
    "$PY" -m experiment.pipelines.cli.run_ic_regions_v2_helpers \
      --out_root "$OUT_ROOT" --action summarize_structure \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;

  summarize-matched)
    "$PY" -m experiment.pipelines.cli.run_ic_regions_v2_helpers \
      --out_root "$OUT_ROOT" --action summarize_matched \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;

  union-cal)
    # Re-evaluate Stage-2 diverse configs under union_regions repair shell.
    "$PY" -m experiment.pipelines.cli.run_ic_regions_v2_helpers \
      --out_root "$OUT_ROOT" --action union_cal \
      --bo_dir "$BO_DIR" --device cuda \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;

  freeze-manifest)
    n_ctrl=8
    win=1
    if [[ -f "$OUT_ROOT/structure_screen/selected.json" ]]; then
      n_ctrl=$("$PY" -c "import json;print(json.load(open('$OUT_ROOT/structure_screen/selected.json'))['n_ctrl'])")
      win=$("$PY" -c "import json;print(json.load(open('$OUT_ROOT/structure_screen/selected.json'))['cut_window'])")
    fi
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" \
      --condition freeze_manifest --n_ctrl "$n_ctrl" --cut_window "$win" \
      --region_mode union_regions --mode union_regions \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    # Force union semantics into the manifest even if legacy stage files are absent.
    "$PY" - <<PY
import json
from pathlib import Path
p = Path("$OUT_ROOT/frozen_manifest.json")
man = json.loads(p.read_text()) if p.exists() else {}
man.update({
  "protocol_tag": "recovery_regions_v2",
  "region_mode": "union_regions",
  "patch_mode": "union_regions",
  "use_progressive": True,
  "use_cut_btl": False,
  "r3_n_ctrl": int("$n_ctrl"),
  "n_ctrl_r12": 8,
  "cut_window": int("$win"),
  "k_verify": 5,
  "max_patches": 3,
  "notes": list(man.get("notes") or []) + [
    "union_regions v2: no cut-BTL branch; structure from structure_screen/selected.json"
  ],
})
p.write_text(json.dumps(man, indent=2) + "\n")
print(json.dumps(man, indent=2))
PY
    ;;

  full-development)
    for seed in 0 1 2; do
      log "START full_protocol development seed_rep=${seed}"
      "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
        --out_dir "$OUT_ROOT" \
        --condition full_protocol --phase development --seed_rep "$seed" \
        --protocol_json "$OUT_ROOT/frozen_manifest.json" \
        --mode union_regions --region_mode union_regions \
        2>&1 | tee -a "$OUT_ROOT/run.log"
      log "DONE full_protocol development seed_rep=${seed}"
    done
    "$0" summarize-dev
    ;;

  summarize-dev)
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" \
      --condition full_summarize --phase development \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;

  confirmation)
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" \
      --condition confirmation_gate \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    gate=$?
    if [[ $gate -ne 0 ]]; then
      log "confirmation gate FAIL; not launching confirmation seeds"
      exit "$gate"
    fi
    for seed in 0 1 2; do
      log "START full_protocol confirmation seed_rep=${seed}"
      "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
        --out_dir "$OUT_ROOT" \
        --condition full_protocol --phase confirmation --seed_rep "$seed" \
        --protocol_json "$OUT_ROOT/frozen_manifest.json" \
        --mode union_regions --region_mode union_regions \
        2>&1 | tee -a "$OUT_ROOT/run.log"
      log "DONE full_protocol confirmation seed_rep=${seed}"
    done
    "$0" summarize-confirm
    ;;

  summarize-confirm)
    "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
      --out_dir "$OUT_ROOT" \
      --condition full_summarize --phase confirmation \
      2>&1 | tee -a "$OUT_ROOT/run.log"
    ;;

  holdout-eval)
    for seed in 0 1 2; do
      log "START holdout_eval seed_rep=${seed}"
      "$PY" -m experiment.pipelines.cli.run_ic_recovery85 "${COMMON[@]}" \
        --out_dir "$OUT_ROOT" \
        --condition holdout_eval --seed_rep "$seed" \
        --protocol_json "$OUT_ROOT/frozen_manifest.json" \
        --mode union_regions --region_mode union_regions \
        2>&1 | tee -a "$OUT_ROOT/run.log"
      log "DONE holdout_eval seed_rep=${seed}"
    done
    ;;

  campaign)
    # Ordered end-to-end. Gates do not auto-skip failures.
    "$0" structure-screen
    "$0" matched-baseline
    "$0" union-cal
    "$0" freeze-manifest
    "$0" full-development
    # confirmation / holdout require 26/30 gate
    "$0" confirmation
    "$0" holdout-eval
    ;;

  resume)
    # Resume after structure-screen (selected.json present).
    if [[ ! -f "$OUT_ROOT/structure_screen/selected.json" ]]; then
      log "resume requires structure_screen/selected.json"
      exit 1
    fi
    log "RESUME from matched-baseline"
    "$0" matched-baseline
    "$0" union-cal
    "$0" freeze-manifest
    "$0" full-development
    "$0" confirmation
    "$0" holdout-eval
    ;;

  *)
    echo "unknown command: $cmd" >&2
    exit 2
    ;;
esac
