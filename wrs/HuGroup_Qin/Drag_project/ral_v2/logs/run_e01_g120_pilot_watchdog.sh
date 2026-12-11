#!/bin/bash
# Watchdog: recycle worker every --max-new-endpoints (exit 75 = healthy recycle).
set -u
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
LOG=ral_v2/logs/e01_g120_pilot_n100.log
PY=/home/lqin/miniconda3/envs/wrs/bin/python
export PYTHONPATH=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project:/home/lqin/Desktop/wrs
N=100
MAX_NEW=20
RECYCLE=75

run_object() {
  local oid="$1"
  local resume_flag="$2"
  local round=0
  while true; do
    round=$((round + 1))
    echo "======== ${oid} round=${round} resume=${resume_flag} $(date) ========" >> "$LOG"
    set +e
    "$PY" -m new_experiment.ral_v2.run_e01_g120_pilot \
      --object-id "$oid" --n "$N" --max-new-endpoints "$MAX_NEW" $resume_flag \
      >> "$LOG" 2>&1
    rc=$?
    set -e
    echo "======== ${oid} round=${round} exit=${rc} $(date) ========" >> "$LOG"
    if [[ "$rc" -eq "$RECYCLE" ]]; then
      resume_flag="--resume"
      continue
    fi
    if [[ "$rc" -eq 0 ]]; then
      echo "======== DONE ${oid} $(date) ========" >> "$LOG"
      return 0
    fi
    echo "======== FAIL ${oid} rc=${rc}; retry with --resume in 5s $(date) ========" >> "$LOG"
    sleep 5
    resume_flag="--resume"
  done
}

echo "======== WATCHDOG START pid=$$ $(date) ========" >> "$LOG"
# bottle already prepared; resume. others prepare once then resume via recycle.
run_object bottle "--resume"
run_object bunny ""
run_object big_screwer ""
echo "======== ALL DONE $(date) ========" >> "$LOG"
