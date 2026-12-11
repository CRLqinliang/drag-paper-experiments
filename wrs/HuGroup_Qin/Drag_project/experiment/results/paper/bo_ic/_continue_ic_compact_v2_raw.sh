#!/usr/bin/env bash
# Resume ic_repair_compact_v2_raw after OOM (resume-safe campaign).
# Prefer systemd-run --user so the job is NOT under Chromium/Cursor cgroup.
# Falls back to nohup if user systemd bus is unavailable.
set -euo pipefail

cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RUNTIME_DIR}/bus}"

PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
OUT="${OUT:-experiment/results/paper/bo_ic/ic_repair_compact_v2_raw}"
BO_DIR="${BO_DIR:-experiment/results/paper/bo_ic}"
DEVICE="${DEVICE:-cuda}"
UNIT="${UNIT:-ic-compact-v2-raw}"
CAMPAIGN_PAT='experiment.pipelines.cli.run_ic_compact --action campaign --out_root.*ic_repair_compact_v2_raw'

mkdir -p "$OUT/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_ABS="$(pwd)/$OUT/logs/campaign_resume_${STAMP}.log"
PID_FILE="$OUT/logs/campaign.pid"
STATUS="$OUT/STATUS.json"

ts() { date +%Y-%m-%dT%H:%M:%S; }
log() { echo "[$(ts)] $*" | tee -a "$LOG_ABS"; }

campaign_pids() {
  # Only real python workers (ignore Cursor sandbox shells that embed cmdline).
  pgrep -f "$CAMPAIGN_PAT" 2>/dev/null | while read -r p; do
    local cmd exe
    cmd="$(tr '\0' ' ' <"/proc/$p/cmdline" 2>/dev/null || true)"
    [[ -z "$cmd" ]] && continue
    case "$cmd" in
      *cursorsandbox*|*builtin\ eval*|*snap=\$\(command\ cat*) continue ;;
    esac
    exe="$(readlink -f "/proc/$p/exe" 2>/dev/null || true)"
    case "$exe" in
      *python*) ;;
      *) continue ;;
    esac
    if [[ "$cmd" == *"-m experiment.pipelines.cli.run_ic_compact --action campaign"* ]]; then
      echo "$p"
    fi
  done
}

alive="$(campaign_pids || true)"
if [[ -n "${alive}" ]]; then
  log "ABORT: campaign already running: $alive"
  systemctl --user status "${UNIT}.service" --no-pager 2>/dev/null | head -20 || true
  exit 1
fi

log "RESUME start out=$OUT device=$DEVICE unit=$UNIT"
log "Expected: skip finished markers; resume stage2 from stage2_union_results.partial.json if present"
if [[ -f "$STATUS" ]]; then
  log "STATUS before:"
  cat "$STATUS" | tee -a "$LOG_ABS"
fi
ls -lt "$OUT/weight_search"/*partial*.json "$OUT"/winner_surrogate.json 2>/dev/null | head -20 | tee -a "$LOG_ABS" || true
ls -lt "$OUT/surrogate_ablation"/*partial*.json 2>/dev/null | head -10 | tee -a "$LOG_ABS" || true

systemctl --user stop "${UNIT}.service" 2>/dev/null || true
systemctl --user reset-failed "${UNIT}.service" 2>/dev/null || true

MAINPID=""
USE_SYSTEMD=0
if systemctl --user status >/dev/null 2>&1; then
  USE_SYSTEMD=1
  systemd-run --user \
    --unit="$UNIT" \
    --working-directory="$(pwd)" \
    --property=Environment=PYTHONPATH=. \
    --property=Environment=PYTHONUNBUFFERED=1 \
    --property="StandardOutput=append:${LOG_ABS}" \
    --property="StandardError=append:${LOG_ABS}" \
    "$PY" -m experiment.pipelines.cli.run_ic_compact \
      --action campaign \
      --out_root "$OUT" \
      --bo_dir "$BO_DIR" \
      --device "$DEVICE"
  sleep 3
  MAINPID="$(systemctl --user show -p MainPID --value "${UNIT}.service")"
else
  log "WARN user systemd unavailable; falling back to nohup+setsid"
  nohup setsid "$PY" -m experiment.pipelines.cli.run_ic_compact \
    --action campaign \
    --out_root "$OUT" \
    --bo_dir "$BO_DIR" \
    --device "$DEVICE" \
    >>"$LOG_ABS" 2>&1 < /dev/null &
  MAINPID=$!
  sleep 3
fi

echo "${MAINPID}" >"$PID_FILE"
ln -sfn "campaign_resume_${STAMP}.log" "$OUT/logs/campaign_latest.log"

python3 - <<PY | tee -a "$LOG_ABS"
import json, time
from pathlib import Path
status = Path("$OUT") / "STATUS.json"
blob = json.loads(status.read_text()) if status.exists() else {}
blob.update({
    "phase": blob.get("phase", "stage2"),
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "protocol_tag": "ic_repair_compact_v2_raw",
    "launch_pid": int("$MAINPID" or 0),
    "launch_log": "$OUT/logs/campaign_resume_${STAMP}.log",
    "systemd_unit": "${UNIT}.service" if $USE_SYSTEMD else "nohup",
    "note": "resumed after OOM; continue from stage2 partial (s1_25/s1_3/s1_6 done)",
})
status.write_text(json.dumps(blob, indent=2) + "\n")
print(json.dumps(blob, indent=2))
PY

log "launched pid=$MAINPID log=$LOG_ABS unit=${UNIT}.service systemd=$USE_SYSTEMD"
log "watch:  tail -f $OUT/logs/campaign_latest.log"
log "status: systemctl --user status ${UNIT}.service"
log "stop:   systemctl --user stop ${UNIT}.service   # or kill $MAINPID"

if [[ -n "${MAINPID}" && "${MAINPID}" != "0" ]] && ps -p "$MAINPID" >/dev/null 2>&1; then
  log "OK process alive"
  ps -p "$MAINPID" -o pid,etime,pcpu,pmem,rss,cmd | tee -a "$LOG_ABS"
  echo "cgroup:" | tee -a "$LOG_ABS"
  cat "/proc/$MAINPID/cgroup" | head -3 | tee -a "$LOG_ABS" || true
else
  # Child may have re-exec'd; accept any matching python campaign pid.
  alive="$(campaign_pids || true)"
  if [[ -n "${alive}" ]]; then
    MAINPID="$(echo "$alive" | head -1)"
    echo "$MAINPID" >"$PID_FILE"
    log "OK campaign alive via pgrep pids=$alive"
  else
    log "FAIL process not running; see log / journal"
    systemctl --user --no-pager status "${UNIT}.service" 2>/dev/null | tee -a "$LOG_ABS" || true
    tail -n 40 "$LOG_ABS" || true
    exit 1
  fi
fi
