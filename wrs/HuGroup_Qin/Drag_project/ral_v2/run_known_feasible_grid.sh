#!/bin/bash
# 5 objects × {G10,G20,G40} × 100 refinement + 100 repair.
# Each input pool is balanced over verified witness C*=0, C*=1, C*>=2.
# Waits for an existing collector if WAIT_PID is set.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="/home/lqin/Desktop/wrs:${PYTHONPATH:-}"
PY=/home/lqin/miniconda3/envs/wrs/bin/python
LOG=ral_v2/logs/known_connected_v5_grid.log
mkdir -p ral_v2/logs
if [[ -n "${WAIT_PID:-}" ]]; then
  echo "wait pid=$WAIT_PID $(date -Iseconds)" | tee -a "$LOG"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
fi
for subset in G10 G20 G40; do
  for oid in bottle bunny big_screwer mug pitcher; do
    echo "===== $oid $subset $(date -Iseconds) =====" | tee -a "$LOG"
    "$PY" -m new_experiment.ral_v2.generate_known_feasible_rrt \
      --object-id "$oid" --subset "$subset" \
      --n-refinement 100 --n-repair 100 \
      --from-bank --max-attempts 8000 --max-iters 80 --n-modes 4 --n-candidates 24 \
      >>"$LOG" 2>&1
  done
done
echo "ALL DONE $(date -Iseconds)" | tee -a "$LOG"
