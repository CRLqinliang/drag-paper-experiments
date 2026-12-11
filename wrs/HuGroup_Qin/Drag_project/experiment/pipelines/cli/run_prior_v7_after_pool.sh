#!/usr/bin/env bash
# After common_pool finishes: Exp1 spectrum + Exp2 surrogate + (optional) BO/IC.
# Usage:
#   bash experiment/pipelines/cli/run_prior_v7_after_pool.sh           # Exp1+2 only
#   bash experiment/pipelines/cli/run_prior_v7_after_pool.sh --with-bo  # then BO+IC
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${PYTHONPATH:-.}"
PY="${PY:-/home/lqin/miniconda3/envs/wrs/bin/python}"
MANIFEST="${MANIFEST:-experiment/results/paper/prior_v7/manifest.json}"
OUT="${OUT:-experiment/results/paper/prior_v7}"
POOL="${OUT}/common_pool/test_pools.json"
WITH_BO=0
for a in "$@"; do
  [[ "$a" == "--with-bo" ]] && WITH_BO=1
done

if [[ ! -f "$POOL" ]]; then
  echo "missing $POOL — wait for common pool to finish"
  exit 1
fi

echo "[prior_v7] Exp1 spectrum"
"$PY" -m experiment.pipelines.cli.analyze_prior_v7_exp1 \
  --manifest "$MANIFEST" \
  --pools "$POOL" \
  --out_dir "${OUT}/exp1_utility"

echo "[prior_v7] Exp2 surrogate"
"$PY" -m experiment.pipelines.cli.analyze_prior_v7_exp2 \
  --manifest "$MANIFEST" \
  --pools "$POOL" \
  --out_dir "${OUT}/exp2_surrogate"

echo "[prior_v7] sync figures into paper/imgs"
mkdir -p paper/imgs
cp -f "${OUT}/exp1_utility/exp1_qk_fk_spectrum.pdf" paper/imgs/exp1_j_path_spectrum.pdf 2>/dev/null || true
cp -f "${OUT}/exp2_surrogate/exp2_surrogate_scatter.pdf" paper/imgs/exp2_surrogate_scatter.pdf 2>/dev/null || true
cp -f "${OUT}/exp2_surrogate/exp2_topk_sweep.pdf" paper/imgs/exp2_topk_sweep.pdf 2>/dev/null || true

# Freeze marker so BO cannot silently rewrite Exp1/2 conventions.
"$PY" - <<PY
import json, time
from pathlib import Path
root = Path("$OUT")
gate = {}
e2 = root / "exp2_surrogate" / "exp2_surrogate_summary.json"
if e2.exists():
    gate = json.loads(e2.read_text()).get("gate", {})
blob = {
    "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "protocol_tag": "prior_v7",
    "exp1_summary": str(root / "exp1_utility" / "exp1_spectrum_summary.json"),
    "exp2_summary": str(e2),
    "exp2_gate": gate,
    "note": "BO/IC must not modify Exp1/2 pools or frozen_scale after this marker",
}
(root / "EXP12_FROZEN.json").write_text(json.dumps(blob, indent=2) + "\n")
print(json.dumps(blob, indent=2))
PY

if [[ "$WITH_BO" -eq 1 ]]; then
  GATE_PASS="$("$PY" - <<'PY'
import json
from pathlib import Path
p = Path("experiment/results/paper/prior_v7/exp2_surrogate/exp2_surrogate_summary.json")
print("1" if p.exists() and json.loads(p.read_text()).get("gate", {}).get("pass") else "0")
PY
)"
  if [[ "$GATE_PASS" != "1" ]]; then
    echo "Exp2 gate failed; refusing to start BO. Inspect exp2_surrogate_summary.json"
    exit 2
  fi
  bash experiment/pipelines/cli/run_prior_v7_bo_ic.sh
fi

echo "[prior_v7] after-pool done"
