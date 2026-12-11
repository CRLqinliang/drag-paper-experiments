#!/usr/bin/env bash
# Rebuild banks with start+goal feasible constraint, then full40 annotate + cohorts + E01.
set -euo pipefail
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project${PYTHONPATH:+:$PYTHONPATH}"
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
cd "$ROOT"
PY="$CONDA_PREFIX/bin/python"

# Target feasible endpoint counts (post-reject). Sized for cohort fill + headroom.
declare -A N_EP=([bottle]=600 [bunny]=300 [big_screwer]=300)

for oid in bottle bunny big_screwer; do
  n="${N_EP[$oid]}"
  old="$ROOT/ral_v2/$oid/straight_bank"
  arch="$ROOT/ral_v2/$oid/straight_bank_unconstrained"
  echo "======== feasible bank $oid n=$n $(date -Is) ========"
  if [[ -d "$old" && ! -d "$arch" ]]; then
    mv "$old" "$arch"
  elif [[ -d "$old" ]]; then
    rm -rf "$old"
  fi
  "$PY" -m new_experiment.ral_v2.feasible_endpoint_sample \
    --object-id "$oid" --n-endpoints "$n" --out-dir "$ROOT/ral_v2/$oid/straight_bank"
  "$PY" -m new_experiment.ral_v2.attach_full40_masks \
    --object-id "$oid" --bank-dir "$ROOT/ral_v2/$oid/straight_bank"
  # gate: zero endpoint_invalid
  "$PY" - <<PY
import json
from pathlib import Path
oid="$oid"
eps=json.loads(Path(f"ral_v2/{oid}/straight_bank/endpoints.json").read_text())
bad=[e for e in eps if e.get("masks_attached") and not e.get("endpoint_valid")]
print(oid, "annotated", sum(1 for e in eps if e.get("masks_attached")), "endpoint_invalid", len(bad))
if bad:
    raise SystemExit(f"{oid}: constraint violated, {len(bad)} endpoint_invalid remain")
PY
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
    cohorts=json.loads(Path(f"ral_v2/{oid}/cohorts.json").read_text())
    stats=json.loads(Path(f"ral_v2/{oid}/straight_bank/feasible_sample_stats.json").read_text())
    audit[oid]={
        "n": len(done),
        "endpoint_invalid": sum(1 for e in done if not e.get("endpoint_valid")),
        "buckets": dict(Counter(e.get("natural_cstar_bucket") for e in done)),
        "fs": dict(sorted(Counter(int(e.get("stable_idx",0)) for e in done).items())),
        "ref_pool": sum(1 for e in done if e.get("endpoint_valid") and 0<float(e.get("c_star",1e9))<float("inf")),
        "repair_pool": sum(1 for e in done if e.get("endpoint_valid") and not e.get("hard_pass")),
        "sizes_actual": cohorts.get("sizes_actual"),
        "sample_stats": stats,
    }
Path("ral_v2/feasible_bank_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True)+"\n")
print(json.dumps(audit, indent=2))
PY

echo "======== FEASIBLE BANKS DONE $(date -Is) ========"
