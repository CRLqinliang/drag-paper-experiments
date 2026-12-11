#!/bin/bash
set -euo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
LOG=ral_v2/logs/e01_g120_pilot_n100.log
PY=/home/lqin/miniconda3/envs/wrs/bin/python
export PYTHONPATH=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project:/home/lqin/Desktop/wrs

echo "======== NOHUP $(date) pid=$$ ========" >> "$LOG"
"$PY" -m new_experiment.ral_v2.run_e01_g120_pilot --object-id bottle --n 100 --resume >> "$LOG" 2>&1
echo "======== DONE bottle $(date) ========" >> "$LOG"
for oid in bunny big_screwer; do
  echo "======== START $oid $(date) ========" >> "$LOG"
  "$PY" -m new_experiment.ral_v2.run_e01_g120_pilot --object-id "$oid" --n 100 >> "$LOG" 2>&1
  echo "======== DONE $oid $(date) ========" >> "$LOG"
done
echo "======== ALL DONE $(date) ========" >> "$LOG"
