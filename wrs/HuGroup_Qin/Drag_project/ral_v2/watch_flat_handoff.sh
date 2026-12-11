#!/bin/bash
# Wait for current CMA to finish, then restart scheduler (paper E02 + g10gate downstream).
set -euo pipefail

ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
WRS="/home/lqin/Desktop/wrs"
LOG="$ROOT/ral_v2/logs/paired_flat_v1"
QUEUE="$LOG/scheduler_queue.json"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
export PYTHONPATH="$WRS:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-GNU}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
cd "$ROOT"

opt_left() {
  "$PY" - <<'PY'
import json
from pathlib import Path
q = json.loads(Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2/logs/paired_flat_v1/scheduler_queue.json").read_text())
n = sum(
    1 for k, v in q.items()
    if k.startswith(("soft_obj_", "main_esdp_", "hard_cma_"))
    and v.get("state") not in ("done", "failed")
)
print(n)
PY
}

opt_procs() {
  pgrep -fc 'new_experiment.ral_v2.run_paired_optimization' || true
}

echo "$(date) watch start; do not stop current CMA"
while true; do
  left="$(opt_left)"
  procs="$(opt_procs)"
  echo "$(date) opt_queue_left=$left opt_procs=$procs"
  if [[ "$left" == 0 && "$procs" == 0 ]]; then
    break
  fi
  sleep 60
done

echo "$(date) opt done; stop old scheduler"
mapfile -t PIDS < <(pgrep -f 'new_experiment.ral_v2.experiment_scheduler --campaign paired_flat_v1' || true)
if ((${#PIDS[@]})); then
  kill "${PIDS[@]}" || true
  sleep 3
fi

"$PY" - <<'PY'
import json
from pathlib import Path
p = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2/logs/paired_flat_v1/scheduler_queue.json")
q = json.loads(p.read_text())
for k in ("down_bottle", "down_big_screwer"):
    if k in q:
        q[k] = {"state": "pending", "rc": None, "reason": "e08_pool_mismatch", "n_requeue": 0}
p.write_text(json.dumps(q, indent=2, sort_keys=True) + "\n")
print("reset", "down_bottle", "down_big_screwer")
PY

echo "$(date) start new scheduler"
nohup "$PY" -u -m new_experiment.ral_v2.experiment_scheduler --campaign paired_flat_v1 \
  >> "$LOG/scheduler.out" 2>&1 &
echo "$(date) new scheduler pid=$!"
