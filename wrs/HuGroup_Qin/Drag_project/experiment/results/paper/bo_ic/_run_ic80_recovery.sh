#!/usr/bin/env bash
# IC 80% recovery campaign: anatomy -> btl sweep -> adaptive development -> confirmation
set -euo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
PY=/home/lqin/miniconda3/envs/wrs/bin/python
COMMON=(
  --base_config experiment/pipelines/pipeline_configs/core_exp.example.json
  --bo_dir experiment/results/paper/bo_ic
  --device cuda
)

ANAT_DIR=experiment/results/paper/bo_ic/failure_anatomy
BTL_DIR=experiment/results/paper/bo_ic/btl_diagnostic
ADAPT_DIR=experiment/results/paper/bo_ic/adaptive_repair
LOG_ROOT=experiment/results/paper/bo_ic
mkdir -p "$ANAT_DIR" "$BTL_DIR" "$ADAPT_DIR"

ts() { date +%H:%M:%S; }

echo "[$(ts)] ANATOMY run" | tee -a "$ANAT_DIR/run.log"
"$PY" -m experiment.pipelines.cli.run_ic_failure_anatomy "${COMMON[@]}" \
  --out_dir "$ANAT_DIR" --condition run 2>&1 | tee -a "$ANAT_DIR/run.log"
echo "[$(ts)] ANATOMY group" | tee -a "$ANAT_DIR/run.log"
"$PY" -m experiment.pipelines.cli.run_ic_failure_anatomy "${COMMON[@]}" \
  --out_dir "$ANAT_DIR" --condition group 2>&1 | tee -a "$ANAT_DIR/run.log"
echo "[$(ts)] ANATOMY_DONE" | tee -a "$ANAT_DIR/run.log"

echo "[$(ts)] BTL sweep start" | tee -a "$BTL_DIR/run.log"
for LAM in 0 0.25 0.5 1 2 4; do
  for SEED_REP in 0 1 2; do
    CELL="btl_${LAM}_r${SEED_REP}"
    echo "[$(ts)] START $CELL" | tee -a "$BTL_DIR/run.log"
    "$PY" -m experiment.pipelines.cli.run_ic_btl_diagnostic "${COMMON[@]}" \
      --out_dir "$BTL_DIR" --condition run --lambda_btl "$LAM" --seed_rep "$SEED_REP" \
      2>&1 | tee -a "$BTL_DIR/run.log"
    echo "[$(ts)] DONE $CELL" | tee -a "$BTL_DIR/run.log"
  done
done
"$PY" -m experiment.pipelines.cli.run_ic_btl_diagnostic "${COMMON[@]}" \
  --out_dir "$BTL_DIR" --condition summarize 2>&1 | tee -a "$BTL_DIR/run.log"
"$PY" -m experiment.pipelines.cli.run_ic_btl_diagnostic "${COMMON[@]}" \
  --out_dir "$BTL_DIR" --condition recheck 2>&1 | tee -a "$BTL_DIR/run.log"
echo "[$(ts)] BTL_DONE" | tee -a "$BTL_DIR/run.log"

# Resolve lambda_btl from gated summary (fallback knee 0.0)
LAM_BTL=$("$PY" - <<'PY'
import json
from pathlib import Path
p = Path("experiment/results/paper/bo_ic/btl_diagnostic/summary.json")
lam = 0.0
if p.exists():
    s = json.loads(p.read_text())
    sel = s.get("gate", {}).get("selected_lambda_btl") or []
    if sel:
        lam = float(sel[0])
print(lam)
PY
)
echo "[$(ts)] Using lambda_btl=$LAM_BTL for adaptive" | tee -a "$ADAPT_DIR/run.log"

echo "[$(ts)] ADAPTIVE development" | tee -a "$ADAPT_DIR/run.log"
for SEED_REP in 0 1 2; do
  echo "[$(ts)] START development_r${SEED_REP}" | tee -a "$ADAPT_DIR/run.log"
  "$PY" -m experiment.pipelines.cli.run_ic_adaptive_repair "${COMMON[@]}" \
    --out_dir "$ADAPT_DIR" --condition run --phase development \
    --seed_rep "$SEED_REP" --lambda_btl "$LAM_BTL" \
    2>&1 | tee -a "$ADAPT_DIR/run.log"
  echo "[$(ts)] DONE development_r${SEED_REP}" | tee -a "$ADAPT_DIR/run.log"
done
"$PY" -m experiment.pipelines.cli.run_ic_adaptive_repair "${COMMON[@]}" \
  --out_dir "$ADAPT_DIR" --condition summarize --phase development \
  2>&1 | tee -a "$ADAPT_DIR/run.log"

# Optional one-shot cut_window ablation if R3 < 0.8
NEED_ABLATION=$("$PY" - <<'PY'
import json
from pathlib import Path
p = Path("experiment/results/paper/bo_ic/adaptive_repair/summary_development.json")
need = False
if p.exists():
    s = json.loads(p.read_text())
    need = float(s.get("R3_mean", 0)) < 0.80
print("1" if need else "0")
PY
)
if [[ "$NEED_ABLATION" == "1" ]]; then
  echo "[$(ts)] R3<0.8: one cut_window=2 ablation on development_r0" | tee -a "$ADAPT_DIR/run.log"
  "$PY" -m experiment.pipelines.cli.run_ic_adaptive_repair "${COMMON[@]}" \
    --out_dir "$ADAPT_DIR/cut_window2" --condition run --phase development \
    --seed_rep 0 --lambda_btl "$LAM_BTL" --cut_window 2 \
    2>&1 | tee -a "$ADAPT_DIR/run.log"
  "$PY" -m experiment.pipelines.cli.run_ic_adaptive_repair "${COMMON[@]}" \
    --out_dir "$ADAPT_DIR/cut_window2" --condition summarize --phase development \
    2>&1 | tee -a "$ADAPT_DIR/run.log"
  # If ablation better, freeze cut_window=2 for confirmation
  BETTER=$("$PY" - <<'PY'
import json
from pathlib import Path
base = json.loads(Path("experiment/results/paper/bo_ic/adaptive_repair/summary_development.json").read_text())
abl = Path("experiment/results/paper/bo_ic/adaptive_repair/cut_window2/summary_development.json")
ok = False
if abl.exists():
    a = json.loads(abl.read_text())
    ok = float(a.get("R3_mean", 0)) > float(base.get("R3_mean", 0)) + 1e-12
print("1" if ok else "0")
PY
)
  if [[ "$BETTER" == "1" ]]; then
    CUT_WINDOW=2
    echo "[$(ts)] freeze cut_window=2" | tee -a "$ADAPT_DIR/run.log"
  else
    CUT_WINDOW=1
    echo "[$(ts)] keep cut_window=1 after ablation" | tee -a "$ADAPT_DIR/run.log"
  fi
else
  CUT_WINDOW=1
  echo "[$(ts)] no cut_window ablation needed" | tee -a "$ADAPT_DIR/run.log"
fi

echo "[$(ts)] ADAPTIVE confirmation cut_window=$CUT_WINDOW" | tee -a "$ADAPT_DIR/run.log"
for SEED_REP in 0 1 2; do
  echo "[$(ts)] START confirmation_r${SEED_REP}" | tee -a "$ADAPT_DIR/run.log"
  "$PY" -m experiment.pipelines.cli.run_ic_adaptive_repair "${COMMON[@]}" \
    --out_dir "$ADAPT_DIR" --condition run --phase confirmation \
    --seed_rep "$SEED_REP" --lambda_btl "$LAM_BTL" --cut_window "$CUT_WINDOW" \
    2>&1 | tee -a "$ADAPT_DIR/run.log"
  echo "[$(ts)] DONE confirmation_r${SEED_REP}" | tee -a "$ADAPT_DIR/run.log"
done
"$PY" -m experiment.pipelines.cli.run_ic_adaptive_repair "${COMMON[@]}" \
  --out_dir "$ADAPT_DIR" --condition summarize --phase confirmation \
  2>&1 | tee -a "$ADAPT_DIR/run.log"

echo "[$(ts)] IC80_RECOVERY_PIPELINE_DONE" | tee -a "$LOG_ROOT/ic80_recovery.log"
# Write freeze decision
"$PY" - <<'PY'
import json
from pathlib import Path
from datetime import datetime
out = Path("experiment/results/paper/bo_ic/adaptive_repair/freeze_decision.json")
conf = Path("experiment/results/paper/bo_ic/adaptive_repair/summary_confirmation.json")
dev = Path("experiment/results/paper/bo_ic/adaptive_repair/summary_development.json")
btl = Path("experiment/results/paper/bo_ic/btl_diagnostic/summary.json")
decision = {
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "rerun_formal_bo": False,
    "reason": "confirmation incomplete",
}
if conf.exists():
    c = json.loads(conf.read_text())
    decision["confirmation"] = c
    decision["rerun_formal_bo"] = bool(c.get("pass_24_of_30_each_seed"))
    decision["reason"] = (
        "each confirmation seed >= 24/30; re-run formal IC BO from Stage 1"
        if decision["rerun_formal_bo"]
        else "confirmation did not reach 24/30 on every seed; do not overwrite paper BO"
    )
if dev.exists():
    decision["development"] = json.loads(dev.read_text())
if btl.exists():
    decision["btl_selected"] = json.loads(btl.read_text()).get("gate", {}).get("selected_lambda_btl")
out.write_text(json.dumps(decision, indent=2) + "\n")
print(json.dumps(decision, indent=2))
PY

echo "[$(ts)] ALL_DONE" | tee -a "$LOG_ROOT/ic80_recovery.log"
