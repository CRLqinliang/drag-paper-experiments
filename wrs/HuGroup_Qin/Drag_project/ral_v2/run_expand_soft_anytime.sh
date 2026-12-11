#!/usr/bin/env bash
# Recycle Soft-CMA anytime expand to bound HG-DP memory growth.
set -euo pipefail
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

OBJ="${1:?object_id}"
SPLIT="${2:-test}"
MAX_H="${3:-110}"
MAX_NEW="${4:-3}"
OUT="${ROOT}/ral_v2/${OBJ}/results/RAL_E03_matched_v3"
LOG="${ROOT}/ral_v2/logs/expand_soft_anytime_${OBJ}_${SPLIT}.log"
mkdir -p "${ROOT}/ral_v2/logs" "$OUT"

is_done() {
  python - <<PY
import json
from pathlib import Path
root = Path("$OUT")
rows = [json.loads(l) for l in (root / "trials.jsonl").read_text().splitlines() if l.strip()]
key = "refinement_calibration" if "$SPLIT" == "calibration" else "refinement_test"
if "$SPLIT" == "all":
    soft = [r for r in rows if r["method"] == "cma_j_esdp"]
else:
    soft = [r for r in rows if r["method"] == "cma_j_esdp" and r["split"] == key]
n_done = 0
for r in soft:
    blob = json.loads((root / r["candidate_json"]).read_text())
    elig = sum(1 for s in blob.get("soft") or [] if s.get("eligible"))
    target = min(int("$MAX_H"), elig)
    if blob.get("verified_anytime") and int(blob.get("anytime_H") or 0) >= target:
        n_done += 1
print(f"{n_done}/{len(soft)}", flush=True)
raise SystemExit(0 if soft and n_done >= len(soft) else 1)
PY
}

while true; do
  if PROG=$(is_done); then
    echo "[loop] complete $PROG" | tee -a "$LOG"
    break
  else
    echo "[loop] progress $PROG; run batch max_new=$MAX_NEW" | tee -a "$LOG"
  fi
  python -m new_experiment.ral_v2.expand_soft_cma_anytime \
    --object-id "$OBJ" --split "$SPLIT" --max-h "$MAX_H" --max-new "$MAX_NEW" \
    >>"$LOG" 2>&1
  sleep 1
done
