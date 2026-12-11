#!/usr/bin/env bash
# Prior-v7 repair BO + IC campaign (ONLY after Exp1/Exp2 freeze).
# Usage (from Drag_project):
#   bash experiment/pipelines/cli/run_prior_v7_bo_ic.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${PYTHONPATH:-.}"
PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"

MANIFEST="${MANIFEST:-experiment/results/paper/prior_v7/manifest.json}"
OUT_ROOT="${OUT_ROOT:-experiment/results/paper/prior_v7}"
BO_DIR="${OUT_ROOT}/bo_ic"
IC_DIR="${OUT_ROOT}/ic_repair_compact_v3_prior"
BASE_CFG="${BASE_CFG:-experiment/pipelines/pipeline_configs/core_exp.example.json}"
CACHE="${CACHE:-/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl}"
FA_CKPT="${FA_CKPT:-family_aware_ebm/checkpoints/family_aware_ebm/best.pt}"
GO_CKPT="${GO_CKPT:-family_aware_ebm/checkpoints/grasp_only_ebm/best.pt}"

mkdir -p "$BO_DIR" "$IC_DIR/logs"

# Freeze holdout IDs for the new IC root.
"$PY" - <<PY
import json
from pathlib import Path
man = json.loads(Path("$MANIFEST").read_text())
hold = {"task_ids": man["ic_holdout_task_ids"], "protocol_version": man["protocol_version"]}
(Path("$IC_DIR") / "holdout_task_ids.json").write_text(json.dumps(hold, indent=2) + "\n")
print("wrote holdout", Path("$IC_DIR") / "holdout_task_ids.json")
PY

echo "[prior_v7_bo_ic] Stage A: recompute prior-v7 ComponentScales on frozen IC IDs"
"$PY" -m experiment.pipelines.cli.recompute_prior_v7_scales \
  --base_config "$BASE_CFG" \
  --manifest "$MANIFEST" \
  --bo_dir "$BO_DIR" \
  --device cuda \
  2>&1 | tee "$IC_DIR/logs/recompute_scales.log"

echo "[prior_v7_bo_ic] Stage B: IC compact campaign (v3 prior) — BO inside campaign"
"$PY" -m experiment.pipelines.cli.run_ic_compact \
  --action campaign \
  --base_config "$BASE_CFG" \
  --cache "$CACHE" \
  --family_aware_checkpoint "$FA_CKPT" \
  --grasp_only_checkpoint "$GO_CKPT" \
  --bo_dir "$BO_DIR" \
  --out_root "$IC_DIR" \
  --seed 0 \
  2>&1 | tee "$IC_DIR/logs/campaign_latest.log"

echo "[prior_v7_bo_ic] done"
