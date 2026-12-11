#!/usr/bin/env bash
# One-process-per-task lambda pool builder (avoids RSS growth / OOM).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${OUT:-new_experiment/experiments/cal_joint/results_e04_pareto_cal}"
CFG="${CFG:-new_experiment/configs/experiment_calibrated.yaml}"
SPLIT="$OUT/cal_task_split.json"

mapfile -t TIDS < <(python - <<PY
import json
from pathlib import Path
split=json.loads(Path("$SPLIT").read_text())
for tid in split["e04"]["screen_task_ids"]:
    print(tid)
PY
)

for TID in "${TIDS[@]}"; do
  DEST="$OUT/lambda_pool/${TID}.json"
  if [[ -f "$DEST" ]]; then
    echo "[pool] skip $TID"
    continue
  fi
  echo "[pool] start $TID"
  python -m new_experiment.experiments.cal_joint.e04_pareto_cal \
    --config "$CFG" --output "$OUT" --stage build_lambda_pool \
    --only-task-id "$TID" --resume
done

python -m new_experiment.experiments.cal_joint.e04_pareto_cal \
  --config "$CFG" --output "$OUT" --stage build_lambda_pool --resume
echo "[pool] complete"
