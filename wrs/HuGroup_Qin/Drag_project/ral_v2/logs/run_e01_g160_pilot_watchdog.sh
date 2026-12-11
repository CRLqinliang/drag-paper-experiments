#!/bin/bash
# Watchdog for G160 pilot (exit 75 = healthy recycle).
set -u
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
LOG=ral_v2/logs/e01_g160_pilot_n100.log
PY=/home/lqin/miniconda3/envs/wrs/bin/python
export PYTHONPATH=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project:/home/lqin/Desktop/wrs
N=100
MAX_NEW=15
RECYCLE=75

run_object() {
  local oid="$1"
  local bank="ral_v2/${oid}/straight_bank_g160_pilot_n${N}"
  local resume_flag=""
  if [[ -f "${bank}/endpoints.json" ]]; then
    resume_flag="--resume"
  fi
  local round=0
  while true; do
    round=$((round + 1))
    echo "======== ${oid} round=${round} resume=${resume_flag} $(date) ========" >> "$LOG"
    set +e
    "$PY" -m new_experiment.ral_v2.run_e01_g160_pilot \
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
    echo "======== FAIL ${oid} rc=${rc}; retry --resume in 5s $(date) ========" >> "$LOG"
    sleep 5
    resume_flag="--resume"
  done
}

echo "======== WATCHDOG START pid=$$ $(date) ========" >> "$LOG"
for oid in bottle bunny big_screwer; do
  run_object "$oid"
done
echo "======== ALL DONE $(date) ========" >> "$LOG"
