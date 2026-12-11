#!/bin/bash
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PATH="/home/lqin/miniconda3/bin:$PATH"
export PYTHONPATH=/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
LOG=ral_v2/fig7_cd_ks3_watchdog.log
PY=/home/lqin/miniconda3/envs/wrs/bin/python
PAT="python -u -m new_experiment.ral_v2.run_fig7_cd_ks3"
KILL_BELOW_KB=2000000
START_ABOVE_KB=6000000

mem_kb() { awk '/MemAvailable/ {print $2; exit}' /proc/meminfo; }

stop_job() {
  local pid
  for pid in $(pgrep -f "$PAT"); do
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
  done
  sleep 5
  for pid in $(pgrep -f "$PAT"); do
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
  done
}

echo "$(date -Is) watchdog up" >> "$LOG"
while true; do
  avail=$(mem_kb)
  if pgrep -f "$PAT" >/dev/null; then
    if [ "$avail" -lt "$KILL_BELOW_KB" ]; then
      echo "$(date -Is) kill avail_kB=$avail below ${KILL_BELOW_KB}" >> "$LOG"
      stop_job
      echo "$(date -Is) killed, will resume above ${START_ABOVE_KB}" >> "$LOG"
    fi
  else
    echo "$(date -Is) down avail_kB=$avail" >> "$LOG"
    if [ "$avail" -lt "$START_ABOVE_KB" ]; then
      echo "$(date -Is) wait, available memory below 6GB" >> "$LOG"
      sleep 30
      continue
    fi
    "$PY" -u -m new_experiment.ral_v2.run_fig7_cd_ks3 >> "$LOG" 2>&1 &
    echo "$(date -Is) started pid $!" >> "$LOG"
  fi
  sleep 10
done
