#!/usr/bin/env bash
# Expand Soft-CMA Lambda sweep: full calibration, 3 seeds, hard-cap=10.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}:${PYTHONPATH:-}"
PY=/home/lqin/miniconda3/envs/wrs/bin/python
OBJ=bottle
OUT_ROOT="ral_v2/${OBJ}/results/RAL_E03_lambda_soft_cma_hc10"
LOG_DIR="ral_v2/logs/lambda_soft_cma_fullcal_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$OUT_ROOT"
echo "$LOG_DIR" > /tmp/lambda_soft_cma_logdir.txt

# 0.25 reused from RAL_E03_matched_v3 in the plotter.
LAMBDAS=(0.05 0.1 0.5 1.0)
MAX_TASKS="${MAX_TASKS:-20}"
N_SEEDS="${N_SEEDS:-3}"
MAX_NEW="${MAX_NEW_TRIALS:-4}"

for lam in "${LAMBDAS[@]}"; do
  out="${OUT_ROOT}/lam_${lam}"
  mkdir -p "$out"
  echo "=== Lambda=${lam} -> ${out} (tasks=${MAX_TASKS} seeds=${N_SEEDS}) ===" | tee -a "$LOG_DIR/run.log"
  while true; do
    set +e
    "$PY" -m new_experiment.ral_v2.refinement_run \
      --object-id "$OBJ" \
      --cohort-kind refinement \
      --split calibration \
      --methods cma_j_esdp \
      --max-tasks "$MAX_TASKS" \
      --n-seeds "$N_SEEDS" \
      --lambda-opt "$lam" \
      --hard-cap 10 \
      --out-dir "$out" \
      --max-new-trials "$MAX_NEW" \
      --resume \
      >>"$LOG_DIR/lam_${lam}.log" 2>&1
    ec=$?
    set -e
    if [[ $ec -eq 0 ]]; then
      break
    elif [[ $ec -eq 75 ]]; then
      echo "[recycle] Lambda=${lam}" | tee -a "$LOG_DIR/run.log"
      continue
    else
      echo "[fail] Lambda=${lam} exit=$ec" | tee -a "$LOG_DIR/run.log"
      exit "$ec"
    fi
  done
done

# Sync Lambda=0.25 from matched_v3 (full cal, all seeds).
"$PY" - <<'PY' | tee -a "$LOG_DIR/run.log"
import json
from pathlib import Path
root = Path("ral_v2/bottle/results/RAL_E03_lambda_soft_cma_hc10")
src = Path("ral_v2/bottle/results/RAL_E03_matched_v3")
dst = root / "lam_0.25"
dst.mkdir(parents=True, exist_ok=True)
keep = []
for line in (src / "trials.jsonl").open():
    if not line.strip():
        continue
    r = json.loads(line)
    if r.get("method") != "cma_j_esdp":
        continue
    if r.get("split") != "refinement_calibration":
        continue
    keep.append(r)
(dst / "trials.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in keep) + "\n")
for name in ("candidates", "trajectories"):
    link = dst / name
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to((src / name).resolve())
print(f"synced lam_0.25 from matched_v3 n={len(keep)}")
PY

"$PY" -m new_experiment.ral_v2.plot_lambda_soft_cma \
  --object-id "$OBJ" \
  --root "$OUT_ROOT" \
  --split refinement_calibration \
  --lambdas 0.05 0.1 0.25 0.5 1.0 \
  --out "$OUT_ROOT/plots" \
  | tee -a "$LOG_DIR/run.log"

echo "DONE log=$LOG_DIR" | tee -a "$LOG_DIR/run.log"
