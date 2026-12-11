#!/usr/bin/env bash
# Continue recovery_regions_v2 after matched-baseline.
set -euo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
OUT=experiment/results/paper/bo_ic/recovery_regions_v2
LOG="$OUT/run.log"

ts() { date +%Y-%m-%dT%H:%M:%S; }
log() { echo "[$(ts)] $*" | tee -a "$LOG"; }

log "CONTINUE: union-cal (max_configs=4)"
"$PY" -m experiment.pipelines.cli.run_ic_regions_v2_helpers \
  --out_root "$OUT" --action union_cal \
  --bo_dir experiment/results/paper/bo_ic \
  --device cuda --max_configs 4 2>&1 | tee -a "$LOG"

log "CONTINUE: freeze-manifest"
bash experiment/results/paper/bo_ic/_run_ic_regions_v2.sh freeze-manifest

log "CONTINUE: full-development"
bash experiment/results/paper/bo_ic/_run_ic_regions_v2.sh full-development

log "CONTINUE: confirmation"
bash experiment/results/paper/bo_ic/_run_ic_regions_v2.sh confirmation

log "CONTINUE: holdout-eval"
bash experiment/results/paper/bo_ic/_run_ic_regions_v2.sh holdout-eval

log "CONTINUE: ALL DONE"
