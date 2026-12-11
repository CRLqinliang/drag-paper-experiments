#!/usr/bin/env bash
# Start (or restart) the OOM watchdog for ic_repair_compact_v2_raw.
# Run this in a normal terminal as user lqin (not inside Cursor sandbox):
#   bash experiment/results/paper/bo_ic/_start_watchdog_ic_compact_v2_raw.sh
set -euo pipefail

cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RUNTIME_DIR}/bus}"

OUT=experiment/results/paper/bo_ic/ic_repair_compact_v2_raw
WD_UNIT=ic-compact-v2-raw-watchdog
WD_SCRIPT="$(pwd)/experiment/results/paper/bo_ic/_watchdog_ic_compact_v2_raw.sh"

mkdir -p "$OUT/logs"

# Stop previous watchdog (do NOT match this starter script name).
systemctl --user stop "${WD_UNIT}.service" 2>/dev/null || true
systemctl --user reset-failed "${WD_UNIT}.service" 2>/dev/null || true
# Match only: bash .../_watchdog_ic_compact_v2_raw.sh  (not _start_watchdog_...)
pkill -f '/bash .*/_watchdog_ic_compact_v2_raw\.sh' 2>/dev/null || true
pkill -f '/bin/bash .*/_watchdog_ic_compact_v2_raw\.sh' 2>/dev/null || true
sleep 1

if systemctl --user status >/dev/null 2>&1; then
  systemd-run --user \
    --unit="$WD_UNIT" \
    --working-directory="$(pwd)" \
    --property=Environment=PYTHONPATH=. \
    --property=Environment=MIN_AVAIL_GB=3.0 \
    --property=Environment=HARD_AVAIL_GB=1.5 \
    --property=Environment=MAX_RSS_GB=50 \
    --property=Environment=RESUME_AVAIL_GB=6.0 \
    --property=Environment=RESUME_WAIT_SEC=120 \
    --property=Environment=COOLDOWN_SEC=180 \
    --property=Environment=POLL_SEC=15 \
    /bin/bash "$WD_SCRIPT"
  sleep 2
  systemctl --user --no-pager status "${WD_UNIT}.service" | head -25
  MAINPID="$(systemctl --user show -p MainPID --value "${WD_UNIT}.service")"
  echo "$MAINPID" >"$OUT/logs/watchdog.pid"
  echo "started systemd unit=${WD_UNIT}.service pid=$MAINPID"
else
  nohup env \
    MIN_AVAIL_GB=3.0 HARD_AVAIL_GB=1.5 MAX_RSS_GB=50 \
    RESUME_AVAIL_GB=6.0 RESUME_WAIT_SEC=120 COOLDOWN_SEC=180 POLL_SEC=15 \
    /bin/bash "$WD_SCRIPT" >"$OUT/logs/watchdog.log" 2>&1 &
  echo $! | tee "$OUT/logs/watchdog.pid"
  echo "started nohup pid=$(cat "$OUT/logs/watchdog.pid")"
fi

echo "log:   tail -f $OUT/logs/watchdog.log"
echo "stop:  systemctl --user stop ${WD_UNIT}.service   # or kill \$(cat $OUT/logs/watchdog.pid)"
