#!/usr/bin/env bash
# Expand feasible banks until repair pools meet tier targets.
set -euo pipefail
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project${PYTHONPATH:+:$PYTHONPATH}"
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
cd "$ROOT"
PY="$CONDA_PREFIX/bin/python"

# repair_cal + repair_test
declare -A NEED=([bottle]=70 [bunny]=30 [big_screwer]=30)
declare -A BATCH=([bottle]=500 [bunny]=250 [big_screwer]=300)
declare -A SEED0=([bottle]=19101 [bunny]=19202 [big_screwer]=19303)

repair_count() {
  local oid="$1"
  "$PY" - <<PY
import json
from pathlib import Path
eps=json.loads(Path("ral_v2/$oid/straight_bank/endpoints.json").read_text())
n=sum(1 for e in eps if e.get("masks_attached") and e.get("endpoint_valid") and not e.get("hard_pass"))
print(n)
PY
}

for oid in bottle bunny big_screwer; do
  need="${NEED[$oid]}"
  batch="${BATCH[$oid]}"
  seed="${SEED0[$oid]}"
  round=0
  while true; do
    cur="$(repair_count "$oid")"
    echo "======== $oid repair_pool=$cur need=$need round=$round $(date -Is) ========"
    if [[ "$cur" -ge "$need" ]]; then
      echo "$oid repair pool filled"
      break
    fi
    if [[ "$round" -ge 12 ]]; then
      echo "ERROR: $oid reached max rounds with repair_pool=$cur" >&2
      exit 1
    fi
    "$PY" -m new_experiment.ral_v2.append_feasible_bank \
      --object-id "$oid" \
      --bank-dir "$ROOT/ral_v2/$oid/straight_bank" \
      --n-new "$batch" \
      --seed "$((seed + round))"
    "$PY" -m new_experiment.ral_v2.attach_full40_masks \
      --object-id "$oid" --bank-dir "$ROOT/ral_v2/$oid/straight_bank"
    # gate: no endpoint_invalid among annotated
    "$PY" - <<PY
import json
from pathlib import Path
oid="$oid"
eps=json.loads(Path(f"ral_v2/{oid}/straight_bank/endpoints.json").read_text())
bad=[e for e in eps if e.get("masks_attached") and not e.get("endpoint_valid")]
if bad:
    raise SystemExit(f"{oid}: {len(bad)} endpoint_invalid")
print(oid, "ok annotated", sum(1 for e in eps if e.get("masks_attached")))
PY
    round=$((round + 1))
  done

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
audit={}
for oid in ("bottle","bunny","big_screwer"):
    eps=json.loads(Path(f"ral_v2/{oid}/straight_bank/endpoints.json").read_text())
    done=[e for e in eps if e.get("masks_attached")]
    c=json.loads(Path(f"ral_v2/{oid}/cohorts.json").read_text())
    audit[oid]={
        "n": len(done),
        "endpoint_invalid": sum(1 for e in done if not e.get("endpoint_valid")),
        "buckets": dict(Counter(e.get("natural_cstar_bucket") for e in done)),
        "repair_pool": sum(1 for e in done if e.get("endpoint_valid") and not e.get("hard_pass")),
        "ref_pool": sum(1 for e in done if e.get("endpoint_valid") and 0<float(e.get("c_star",1e9))<float("inf")),
        "sizes_actual": c.get("sizes_actual"),
        "sizes_requested": c.get("sizes_requested"),
    }
Path("ral_v2/repair_expand_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True)+"\n")
print(json.dumps(audit, indent=2))
for oid,a in audit.items():
    req=a["sizes_requested"]
    act=a["sizes_actual"]
    ok = act["repair_calibration"]>=req["repair_calibration"] and act["repair_test"]>=req["repair_test"]
    print(oid, "repair_cohort_full", ok, act["repair_calibration"], act["repair_test"])
PY

echo "======== REPAIR EXPAND DONE $(date -Is) ========"
