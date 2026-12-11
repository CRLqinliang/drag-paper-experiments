#!/usr/bin/env bash
# Scaled E08 (fixed EE-CD): 3 objects × existing pools × G10/G20/G40 regrasp.
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
cd "$ROOT"
export PYTHONUNBUFFERED=1

N_CAL=20
N_TEST=40
N_CURVES=2
SEED_BOTTLE=101
SEED_BUNNY=202
SEED_SCREWER=303

run_object () {
  local oid="$1"
  local cfg="$2"
  local seed="$3"
  local pool="ral_v2/${oid}/e08_pool_scaled"
  local out="ral_v2/${oid}/results/e08_scaled_v2"
  if [[ ! -f "$ROOT/$pool/tasks.json" ]]; then
    echo "========== [${oid}] build pool =========="
    "$PY" -m new_experiment.experiments.e08_downstream_robot.build_pool \
      --object-id "$oid" --config "$cfg" --output "$ROOT/$pool" \
      --n-cal "$N_CAL" --n-test "$N_TEST" --n-curves 4 --seed "$seed"
  else
    echo "========== [${oid}] reuse pool $pool =========="
  fi
  # ensure live-verified curves exist
  local n_ver
  n_ver="$("$PY" - <<PY
import json
from pathlib import Path
tasks=json.load(open("$ROOT/$pool/tasks.json"))["tasks"]
print(sum(1 for t in tasks for c in t.get("candidates",[]) if c.get("live_verified")))
PY
)"
  if [[ "$n_ver" -lt 1 ]]; then
    echo "========== [${oid}] verify curves =========="
    "$PY" -m new_experiment.experiments.e08_downstream_robot.verify_curves \
      --pool "$ROOT/$pool" --object-id "$oid" --max-curves "$N_CURVES"
  else
    echo "========== [${oid}] curves already verified ($n_ver) =========="
  fi
  echo "========== [${oid}] live planning G10/G20/G40 =========="
  mkdir -p "$ROOT/$out"
  "$PY" -m new_experiment.experiments.e08_downstream_robot.run \
    --mode breadth --config "$cfg" --pool "$ROOT/$pool" --output "$ROOT/$out" \
    --grasp-subsets G10,G20,G40 --action-types regrasp \
    --groups Min-J-C1,Random-C1,P10,P50,P90 \
    --skip-dense-drag --rrt-max-time 12 --seed "$seed"
  echo "========== [${oid}] analyze =========="
  "$PY" -m new_experiment.experiments.e08_downstream_robot.analyze \
    --rows "$ROOT/$out/e08_breadth_rows.csv" \
    --output "$ROOT/$out/analysis" --bootstrap 1000 --seed "$seed"
  "$PY" -m new_experiment.experiments.e08_downstream_robot.plot \
    --summary "$ROOT/$out/analysis/e08_success_summary.json" \
    --output "$ROOT/$out/analysis"
  echo "========== [${oid}] DONE =========="
}

run_object bottle \
  "$ROOT/new_experiment/configs/experiment_ral_v2_bottle.yaml" "$SEED_BOTTLE"
run_object bunny \
  "$ROOT/new_experiment/configs/experiment_ral_v2_bunny.yaml" "$SEED_BUNNY"
run_object big_screwer \
  "$ROOT/new_experiment/configs/experiment_ral_v2_big_screwer.yaml" "$SEED_SCREWER"

echo "ALL OBJECTS DONE"
