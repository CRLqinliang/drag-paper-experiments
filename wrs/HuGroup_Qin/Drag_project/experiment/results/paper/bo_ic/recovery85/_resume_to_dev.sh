#!/usr/bin/env bash
# Resume recovery85 through failure-branch + freeze + full-development.
# Stops BEFORE confirmation so the §6 +β/−β paired ablation can be wired first.
set -euo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
PY=/home/lqin/miniconda3/envs/wrs/bin/python
OUT=experiment/results/paper/bo_ic/recovery85
RUNNER=experiment/results/paper/bo_ic/_run_ic_recovery85.sh
LOG=$OUT/campaign.log
mkdir -p "$OUT" "$OUT/progressive/failure_branch"

ts(){ date +%Y-%m-%dT%H:%M:%S; }
log(){ echo "[$(ts)] $*" | tee -a "$LOG"; }

log "RESUME_TO_DEV START (stop before confirmation)"

# Skip already-complete early stages.
if [[ ! -f "$OUT/progressive/failure_audit.json" ]]; then
  log "ERROR: failure_audit missing; cannot resume"
  exit 1
fi

BRANCH_DIR="$OUT/progressive/failure_branch"
if [[ ! -f "$BRANCH_DIR/progressive_r2.json" ]]; then
  log "STAGE failure-branch (cut_conditioned_objective, mask fix)"
  bash "$RUNNER" failure-branch
else
  log "SKIP failure-branch (cells exist)"
fi

log "STAGE freeze-manifest"
bash "$RUNNER" freeze-manifest

if [[ ! -f "$OUT/full_protocol/summary_development.json" ]]; then
  log "STAGE full-development"
  bash "$RUNNER" full-development
else
  log "SKIP full-development (summary exists)"
fi

DEV_PASS=$("$PY" - <<'PY'
import json
from pathlib import Path
p = Path("experiment/results/paper/bo_ic/recovery85/full_protocol/summary_development.json")
print("1" if p.exists() and json.loads(p.read_text()).get("pass_26_of_30_each_seed") else "0")
PY
)

if [[ "$DEV_PASS" == "1" ]]; then
  log "DEVELOPMENT PASS 26/30×3 — STOP before confirmation; run §6 −β ablation next"
  echo '{"status":"development_pass_stop_before_confirmation","next":"family_conditioning_optimization_ablation"}' \
    > "$OUT/closure.json"
else
  log "DEVELOPMENT FAIL — stop per plan; do not run confirmation"
  echo '{"status":"development_fail","stop":true}' > "$OUT/closure.json"
fi

log "RESUME_TO_DEV COMPLETE"
