#!/bin/bash
# Loop cstar1_setup until 30 usable tasks are planned for long_bench.
set -u
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONUNBUFFERED=1
PY=/home/lqin/miniconda3/envs/wrs/bin/python
LOG=ral_v2/logs/lb_e08_cstar1_watchdog.log
POOL=ral_v2/long_bench/e08_g10gate_pool_paired_flat_v1_famgap/tasks.json
OUT=ral_v2/long_bench/results/RAL_E08_paired_flat_v1_famgap_G10

echo "$(date -Is) watchdog start" >> "$LOG"
while true; do
  if [[ ! -f "$POOL" ]]; then
    echo "$(date -Is) waiting for famgap pool" >> "$LOG"
    sleep 30
    continue
  fi
  # stop if already have 30 planned usable (best-effort; setup itself decides)
  if [[ -f "$OUT/e08_fixed_m_trials.jsonl" ]]; then
    n=$($PY - <<'PY'
import json
from pathlib import Path
from collections import defaultdict
from new_experiment.ral_v2.run_e08_g10gate import _usable_of
root = Path("ral_v2/long_bench")
tasks = json.loads((root / "e08_g10gate_pool_paired_flat_v1_famgap" / "tasks.json").read_text())["tasks"]
usable = {t["task_id"] for t in _usable_of(tasks)}
planned = set()
p = root / "results" / "RAL_E08_paired_flat_v1_famgap_G10" / "e08_fixed_m_trials.jsonl"
if p.is_file():
    for line in p.read_text().splitlines():
        if line.strip():
            planned.add(json.loads(line)["task_id"])
print(len(usable & planned), len(usable))
PY
)
    ok=${n%% *}; have=${n##* }
    echo "$(date -Is) planned_usable=$ok usable=$have" >> "$LOG"
    if [[ "$ok" -ge 30 ]]; then
      echo "$(date -Is) done" >> "$LOG"
      exit 0
    fi
  fi
  echo "$(date -Is) cstar1_setup" >> "$LOG"
  $PY -m new_experiment.ral_v2.run_e08_g10gate --object-id long_bench --stage cstar1_setup >> "$LOG" 2>&1
  rc=$?
  echo "$(date -Is) exit=$rc" >> "$LOG"
  if [[ $rc -eq 0 ]]; then
    echo "$(date -Is) setup returned 0" >> "$LOG"
    sleep 5
    continue
  fi
  # 75 = more work pending; other = retry after pause
  sleep 2
done
