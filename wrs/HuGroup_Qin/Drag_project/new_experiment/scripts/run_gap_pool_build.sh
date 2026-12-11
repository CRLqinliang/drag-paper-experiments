#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DRAG="$(cd "$ROOT/.." && pwd)"
cd "$DRAG"
export PYTHONPATH=.
PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
LOG_DIR="$ROOT/experiments/e02_surrogate_gap_validation/logs"
POOL="$ROOT/datasets/cache/gap_validation_pool"
mkdir -p "$LOG_DIR" "$POOL"
LOG="$LOG_DIR/build_pool.log"

"$PY" -c "import torch,sys; assert torch.cuda.is_available(), 'CUDA unavailable'; print('[env]', sys.executable, torch.__version__, torch.cuda.get_device_name(0), flush=True)"

i=0
while true; do
  i=$((i + 1))
  echo "==== chunk round $i $(date -Iseconds) wrs+cuda ====" | tee -a "$LOG"
  set +e
  "$PY" -m new_experiment.experiments.e02_surrogate_gap_validation.build_pool --chunk 2 2>&1 | tee -a "$LOG"
  build_rc=${PIPESTATUS[0]}
  set -e
  if [ "$build_rc" -ne 0 ]; then
    echo "BUILD FAILED rc=$build_rc" | tee -a "$LOG"
    exit "$build_rc"
  fi
  set +e
  "$PY" - <<PY
from pathlib import Path
import sys, json
pool = Path("$POOL")
split = pool / "split_manifest.json"
if not split.is_file():
    sys.exit(1)
tids = json.loads(split.read_text())["all_task_ids"]
done = sum(1 for t in tids if (pool / f"{t}.json").is_file())
print(f"[progress] {done}/{len(tids)}", flush=True)
sys.exit(0 if done == len(tids) else 1)
PY
  prog_rc=$?
  set -e
  if [ "$prog_rc" -eq 0 ]; then
    echo "POOL COMPLETE $(date -Iseconds)" | tee -a "$LOG"
    break
  fi
done
