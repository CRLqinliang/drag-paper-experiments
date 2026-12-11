#!/usr/bin/env bash
# One-process-per-trial hard_validate (avoids WRS RSS growth).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${OUT:-new_experiment/experiments/cal_joint/results_e04_pareto_cal}"
CFG="${CFG:-new_experiment/configs/experiment_calibrated.yaml}"

mapfile -t JOBS < <(python - <<PY
import json
from pathlib import Path
from new_experiment.common.cal_knobs import E04_SHORTLIST_K
from new_experiment.experiments.cal_joint.e04_pareto_cal import PROTOCOL_VERSION
out = Path("$OUT")
cfg_path = Path("$CFG")
top3 = json.loads((out / "langevin_screen_clip_summary.json").read_text())["top3"]
n_cfg = len(top3) + 1  # + equal-weight baseline
split = json.loads((out / "cal_task_split.json").read_text())
tids = list(split["e04"]["validate_task_ids"])
raw = __import__("yaml").safe_load(cfg_path.read_text())
seeds = list(raw["proposal"]["seeds"])
ckpt = out / "hard_validate"
for gi in range(n_cfg):
    for tid in tids:
        for seed in seeds:
            path = ckpt / f"{gi:03d}_{tid}_s{seed}.json"
            if path.is_file():
                row = json.loads(path.read_text())
                if (
                    row.get("protocol_version") == PROTOCOL_VERSION
                    and int(row["knobs"]["shortlist_k"]) == E04_SHORTLIST_K
                    and int(row["n_hard"]) <= E04_SHORTLIST_K
                ):
                    continue
            print(f"{gi}\t{tid}\t{seed}")
PY
)

echo "[hard_validate] pending trials: ${#JOBS[@]}"
for job in "${JOBS[@]+"${JOBS[@]}"}"; do
  [[ -z "${job}" ]] && continue
  GI="${job%%$'\t'*}"
  rest="${job#*$'\t'}"
  TID="${rest%%$'\t'*}"
  SEED="${rest##*$'\t'}"
  echo "[hard_validate] start cfg=${GI} task=${TID} seed=${SEED}"
  python -m new_experiment.experiments.cal_joint.e04_pareto_cal \
    --config "$CFG" --output "$OUT" --stage hard_validate --resume \
    --hv-config-idx "$GI" --only-task-id "$TID" --hv-seed "$SEED"
done

python -m new_experiment.experiments.cal_joint.e04_pareto_cal \
  --config "$CFG" --output "$OUT" --stage hard_validate --hv-aggregate-only --resume
echo "[hard_validate] complete"
