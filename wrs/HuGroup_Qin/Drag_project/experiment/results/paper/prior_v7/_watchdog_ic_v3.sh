#!/usr/bin/env bash
# Lightweight watchdog for prior-v7 IC campaign.
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
cd "$ROOT"
OUT=experiment/results/paper/prior_v7/ic_repair_compact_v3_prior
LOG="$OUT/logs/watchdog.log"
PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
export PYTHONPATH=.

mkdir -p "$OUT/logs"
echo "[wd] start $(date -Iseconds)" | tee -a "$LOG"

while true; do
  phase="$("$PY" - <<'PY'
import json
from pathlib import Path
p = Path("experiment/results/paper/prior_v7/ic_repair_compact_v3_prior/STATUS.json")
print(json.loads(p.read_text()).get("phase", "?") if p.exists() else "missing")
PY
)"
  if [[ "$phase" == "done" || "$phase" == "summarize_done" || "$phase" == "complete" ]]; then
    echo "[wd] finished phase=$phase $(date -Iseconds)" | tee -a "$LOG"
    exit 0
  fi
  if ! pgrep -f 'experiment.pipelines.cli.run_ic_compact --action campaign' >/dev/null; then
    echo "[wd] campaign dead phase=$phase; restart $(date -Iseconds)" | tee -a "$LOG"
    setsid env PYTHONPATH=. "$PY" -m experiment.pipelines.cli.run_ic_compact \
      --action campaign \
      --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
      --cache experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl \
      --family_aware_checkpoint family_aware_ebm/checkpoints/family_aware_ebm/best.pt \
      --grasp_only_checkpoint family_aware_ebm/checkpoints/grasp_only_ebm/best.pt \
      --bo_dir experiment/results/paper/prior_v7/bo_ic \
      --out_root "$OUT" \
      --seed 0 \
      </dev/null >>"$OUT/logs/campaign_latest.log" 2>&1 &
    echo $! > "$OUT/logs/campaign.pid"
    disown || true
    sleep 30
  fi
  sleep 120
done
