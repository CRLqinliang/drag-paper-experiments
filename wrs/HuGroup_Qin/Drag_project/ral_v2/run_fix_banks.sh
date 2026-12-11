#!/usr/bin/env bash
# Rebuild bunny with multi-FS; expand bottle/big_screwer; re-annotate; rebuild cohorts/E01.
set -euo pipefail
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project${PYTHONPATH:+:$PYTHONPATH}"
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
cd "$ROOT"
PY="$CONDA_PREFIX/bin/python"

echo "======== archive+rebuild bunny $(date -Is) ========"
if [[ -d ral_v2/bunny/straight_bank ]]; then
  rm -rf ral_v2/bunny/straight_bank_fs0_bad
  mv ral_v2/bunny/straight_bank ral_v2/bunny/straight_bank_fs0_bad
fi
"$PY" -m new_experiment.ral_v2.build_straight_bank \
  --object-id bunny --n-endpoints 1200 --out-dir "$ROOT/ral_v2/bunny/straight_bank"
"$PY" -m new_experiment.ral_v2.attach_full40_masks \
  --object-id bunny --bank-dir "$ROOT/ral_v2/bunny/straight_bank"

echo "======== expand bottle repair pool $(date -Is) ========"
# keep existing FS0 endpoints; append multi-FS samples
"$PY" -m new_experiment.ral_v2.append_straight_bank \
  --object-id bottle --bank-dir "$ROOT/ral_v2/bottle/straight_bank" --n-new 1200 --seed 9101
"$PY" -m new_experiment.ral_v2.attach_full40_masks \
  --object-id bottle --bank-dir "$ROOT/ral_v2/bottle/straight_bank"

echo "======== expand big_screwer $(date -Is) ========"
"$PY" -m new_experiment.ral_v2.append_straight_bank \
  --object-id big_screwer --bank-dir "$ROOT/ral_v2/big_screwer/straight_bank" --n-new 800 --seed 9303
"$PY" -m new_experiment.ral_v2.attach_full40_masks \
  --object-id big_screwer --bank-dir "$ROOT/ral_v2/big_screwer/straight_bank"

for oid in bunny bottle big_screwer; do
  echo "======== cohorts+E01 $oid $(date -Is) ========"
  "$PY" -m new_experiment.ral_v2.build_cohorts \
    --object-id "$oid" --bank-dir "$ROOT/ral_v2/$oid/straight_bank" \
    --out "$ROOT/ral_v2/$oid/cohorts.json"
  "$PY" -m new_experiment.ral_v2.run_e01_connectivity \
    --object-id "$oid" --bank-dir "$ROOT/ral_v2/$oid/straight_bank" \
    --out-dir "$ROOT/ral_v2/$oid/results/RAL_E01"
done

"$PY" - <<'PY'
import json
from pathlib import Path
from collections import Counter
audit = {}
for oid in ("bottle", "bunny", "big_screwer"):
    eps = json.loads(Path(f"ral_v2/{oid}/straight_bank/endpoints.json").read_text())
    done = [e for e in eps if e.get("masks_attached")]
    cohorts = json.loads(Path(f"ral_v2/{oid}/cohorts.json").read_text())
    audit[oid] = {
        "n": len(done),
        "buckets": dict(Counter(e.get("natural_cstar_bucket") for e in done)),
        "ref_pool": sum(1 for e in done if e.get("endpoint_valid") and 0 < float(e.get("c_star", 1e9)) < float("inf")),
        "repair_pool": sum(1 for e in done if e.get("endpoint_valid") and not e.get("hard_pass")),
        "sizes_actual": cohorts.get("sizes_actual"),
    }
Path("ral_v2/stage_c_fix_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
print(json.dumps(audit, indent=2))
PY

echo "======== FIX BANKS DONE $(date -Is) ========"
