#!/usr/bin/env bash
# Watchdog for ic_repair_compact_v2_raw:
#   - if MemAvailable (or campaign RSS) approaches OOM -> SIGTERM/SIGKILL
#   - wait for memory to free
#   - resume via _continue_ic_compact_v2_raw.sh (config-level resume-safe)
#
# Usage:
#   bash experiment/results/paper/bo_ic/_watchdog_ic_compact_v2_raw.sh
#   # or background:
#   systemd-run --user --unit=ic-compact-v2-raw-watchdog \
#     bash /abs/path/to/_watchdog_ic_compact_v2_raw.sh
set -u

cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project

OUT="${OUT:-experiment/results/paper/bo_ic/ic_repair_compact_v2_raw}"
CONTINUE="${CONTINUE:-experiment/results/paper/bo_ic/_continue_ic_compact_v2_raw.sh}"
UNIT="${UNIT:-ic-compact-v2-raw}"
WD_UNIT="${WD_UNIT:-ic-compact-v2-raw-watchdog}"

mkdir -p "$OUT/logs"
LOG="$OUT/logs/watchdog.log"
PID_FILE="$OUT/logs/watchdog.pid"
CAMPAIGN_PID_FILE="$OUT/logs/campaign.pid"
STATUS="$OUT/STATUS.json"

# Thresholds (override via env)
POLL_SEC="${POLL_SEC:-15}"
MIN_AVAIL_GB="${MIN_AVAIL_GB:-3.0}"       # soft: kill+resume when available RAM below this
HARD_AVAIL_GB="${HARD_AVAIL_GB:-1.5}"     # hard: always kill even inside cooldown
MAX_RSS_GB="${MAX_RSS_GB:-50}"            # soft: kill if campaign RSS above this
RESUME_AVAIL_GB="${RESUME_AVAIL_GB:-6.0}" # wait until this much free before relaunch
RESUME_WAIT_SEC="${RESUME_WAIT_SEC:-120}"
COOLDOWN_SEC="${COOLDOWN_SEC:-180}"       # min gap between soft restarts
MAX_RESTARTS="${MAX_RESTARTS:-40}"

CAMPAIGN_PAT='experiment.pipelines.cli.run_ic_compact --action campaign --out_root.*ic_repair_compact_v2_raw'

ts() { date +%Y-%m-%dT%H:%M:%S; }
# Avoid double-logging when stdout is already redirected to $LOG.
log() {
  local msg="[$(ts)] $*"
  echo "$msg"
  if [[ -n "${LOG:-}" ]]; then
    # If stdout is not already the log file, append once.
    if [[ ! -e /proc/self/fd/1 ]] || ! readlink -f /proc/self/fd/1 2>/dev/null | grep -qx "$(readlink -f "$LOG" 2>/dev/null || true)"; then
      echo "$msg" >>"$LOG"
    fi
  fi
}

echo $$ >"$PID_FILE"
log "WATCHDOG start pid=$$ out=$OUT min_avail=${MIN_AVAIL_GB}G hard=${HARD_AVAIL_GB}G max_rss=${MAX_RSS_GB}G"

mem_kb() {
  # prints: available_kb free_kb
  awk '/^MemAvailable:/{a=$2} /^MemFree:/{f=$2} END{print a+0, f+0}' /proc/meminfo
}

gb() {
  # KB -> GB string
  awk -v k="$1" 'BEGIN{printf "%.2f", k/1024/1024}'
}

campaign_pids() {
  # Only real python workers. Ignore Cursor sandbox / shell wrappers that merely
  # mention the campaign cmdline in their own argv.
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

campaign_rss_kb() {
  local sum=0 p
  for p in $(campaign_pids); do
    local rss
    rss=$(awk '/^VmRSS:/{print $2; exit}' "/proc/$p/status" 2>/dev/null || echo 0)
    sum=$((sum + rss))
  done
  echo "$sum"
}

is_complete() {
  # Final campaign marker, or STATUS phase
  if [[ -f "$OUT/tables/table_surrogate_ablation.json" ]] && [[ -f "$OUT/holdout_summary.json" ]]; then
    return 0
  fi
  if [[ -f "$STATUS" ]]; then
    python3 - <<'PY'
import json, sys
from pathlib import Path
p = Path("experiment/results/paper/bo_ic/ic_repair_compact_v2_raw/STATUS.json")
try:
    b = json.loads(p.read_text())
except Exception:
    sys.exit(1)
sys.exit(0 if b.get("phase") == "campaign_complete" else 1)
PY
    return $?
  fi
  return 1
}

update_status_note() {
  local note="$1"
  python3 - <<PY
import json, time
from pathlib import Path
p = Path("$STATUS")
b = json.loads(p.read_text()) if p.exists() else {}
b["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
b["watchdog_pid"] = int("$$")
b["watchdog_note"] = """$note"""
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(b, indent=2) + "\n")
PY
}

kill_campaign() {
  local reason="$1"
  log "KILL campaign reason=$reason"
  update_status_note "watchdog kill: $reason"

  # Prefer systemd stop — this works for user-owned units and releases RAM cleanly.
  if systemctl --user stop "${UNIT}.service" 2>>"$LOG"; then
    log "systemctl --user stop ${UNIT}.service OK"
  else
    log "WARN systemctl stop failed (will try signals)"
  fi

  local pids
  pids="$(campaign_pids || true)"
  if [[ -n "${pids}" ]]; then
    log "SIGTERM pids: $pids"
    # shellcheck disable=SC2086
    /bin/kill -TERM $pids >>"$LOG" 2>&1 || log "WARN SIGTERM failed"
    for _ in $(seq 1 20); do
      sleep 1
      pids="$(campaign_pids || true)"
      [[ -z "${pids}" ]] && break
    done
  fi
  pids="$(campaign_pids || true)"
  if [[ -n "${pids}" ]]; then
    log "SIGKILL pids: $pids"
    # shellcheck disable=SC2086
    /bin/kill -KILL $pids >>"$LOG" 2>&1 || log "WARN SIGKILL failed"
    sleep 2
  fi
  pids="$(campaign_pids || true)"
  if [[ -n "${pids}" ]]; then
    log "ERROR still alive after SIGKILL: $pids"
  else
    log "campaign processes gone"
  fi

  systemctl --user reset-failed "${UNIT}.service" 2>/dev/null || true
  log "waiting for memory release (target avail>=${RESUME_AVAIL_GB}G, max ${RESUME_WAIT_SEC}s)"
  local t=0
  while (( t < RESUME_WAIT_SEC )); do
    read -r avail_kb free_kb < <(mem_kb)
    local avail_g
    avail_g="$(gb "$avail_kb")"
    log "mem wait avail=${avail_g}G free=$(gb "$free_kb")G t=${t}s"
    awk -v a="$avail_g" -v t="$RESUME_AVAIL_GB" 'BEGIN{exit !(a+0 >= t+0)}' && break
    # If no campaign left and avail is already decent, don't wait forever.
    if [[ -z "$(campaign_pids || true)" ]] && awk -v a="$avail_g" 'BEGIN{exit !(a+0 >= 4.0)}'; then
      log "mem wait early-exit: no campaign + avail=${avail_g}G"
      break
    fi
    sleep 3
    t=$((t + 3))
  done
  sync 2>/dev/null || true
}

resume_campaign() {
  local reason="$1"
  if is_complete; then
    log "COMPLETE detected; not resuming"
    return 0
  fi
  if [[ -n "$(campaign_pids || true)" ]]; then
    log "resume skipped: campaign still running"
    return 0
  fi
  log "RESUME via $CONTINUE ($reason)"
  update_status_note "watchdog resume: $reason"
  # continue script uses systemd-run; capture its log into watchdog log too
  if ! bash "$CONTINUE" >>"$LOG" 2>&1; then
    log "WARN continue script exit=$?; will retry later"
    return 1
  fi
  sleep 5
  local pids
  pids="$(campaign_pids || true)"
  if [[ -n "${pids}" ]]; then
    log "RESUME OK pids=$pids"
    echo "$pids" | head -1 >"$CAMPAIGN_PID_FILE"
    return 0
  fi
  log "RESUME FAIL: no campaign pid after continue"
  return 1
}

restarts=0
last_soft_restart_epoch=0

# If already critically low at start, proactively recycle once.
read -r avail_kb free_kb < <(mem_kb)
log "boot mem avail=$(gb "$avail_kb")G free=$(gb "$free_kb")G rss=$(gb "$(campaign_rss_kb)")G"
if awk -v a="$(gb "$avail_kb")" -v h="$HARD_AVAIL_GB" 'BEGIN{exit !(a+0 < h+0)}'; then
  if [[ -n "$(campaign_pids || true)" ]]; then
    kill_campaign "boot hard low mem avail=$(gb "$avail_kb")G"
    resume_campaign "boot hard low mem"
    last_soft_restart_epoch=$(date +%s)
    restarts=$((restarts + 1))
  elif ! is_complete; then
    resume_campaign "boot: campaign dead + hard low mem"
    last_soft_restart_epoch=$(date +%s)
    restarts=$((restarts + 1))
  fi
fi

while true; do
  if is_complete; then
    log "DONE campaign_complete; watchdog exit"
    update_status_note "watchdog exit: campaign_complete"
    exit 0
  fi

  read -r avail_kb free_kb < <(mem_kb)
  avail_g="$(gb "$avail_kb")"
  rss_kb="$(campaign_rss_kb)"
  rss_g="$(gb "$rss_kb")"
  pids="$(campaign_pids || true)"
  now=$(date +%s)

  if [[ -z "${pids}" ]]; then
    log "campaign dead avail=${avail_g}G; attempting resume (restarts=$restarts/$MAX_RESTARTS)"
    if (( restarts >= MAX_RESTARTS )); then
      log "ERROR max restarts reached; giving up"
      update_status_note "watchdog give up: max restarts"
      exit 2
    fi
    if resume_campaign "campaign process missing"; then
      restarts=$((restarts + 1))
      last_soft_restart_epoch=$now
    fi
    sleep "$POLL_SEC"
    continue
  fi

  hard_low=0
  soft_low=0
  awk -v a="$avail_g" -v h="$HARD_AVAIL_GB" 'BEGIN{exit !(a+0 < h+0)}' && hard_low=1
  awk -v a="$avail_g" -v m="$MIN_AVAIL_GB" 'BEGIN{exit !(a+0 < m+0)}' && soft_low=1
  awk -v r="$rss_g" -v m="$MAX_RSS_GB" 'BEGIN{exit !(r+0 > m+0)}' && soft_low=1

  if (( hard_low == 1 || soft_low == 1 )); then
    cooldown_ok=1
    if (( now - last_soft_restart_epoch < COOLDOWN_SEC )) && (( hard_low == 0 )); then
      cooldown_ok=0
      log "soft pressure avail=${avail_g}G rss=${rss_g}G but cooldown active; skip"
    fi
    if (( hard_low == 1 || cooldown_ok == 1 )); then
      if (( restarts >= MAX_RESTARTS )); then
        log "ERROR max restarts; not killing again"
        update_status_note "watchdog give up: max restarts under pressure"
        exit 2
      fi
      local_reason="avail=${avail_g}G rss=${rss_g}G hard=$hard_low soft=$soft_low"
      kill_campaign "$local_reason"
      if resume_campaign "$local_reason"; then
        restarts=$((restarts + 1))
        last_soft_restart_epoch=$(date +%s)
      fi
      sleep "$POLL_SEC"
      continue
    fi
  else
    # heartbeat every ~minute
    if (( now % 60 < POLL_SEC )); then
      log "ok pids=$pids avail=${avail_g}G rss=${rss_g}G restarts=$restarts"
    fi
  fi

  sleep "$POLL_SEC"
done
