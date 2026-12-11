#!/usr/bin/env bash
# Wait for Stage C, audit cohorts, freeze default s_max, fill E02 manifests.
set -euo pipefail
LOG=/tmp/ral_v2_stage_c.log
echo "waiting for STAGE C ALL DONE..."
while ! grep -q 'STAGE C ALL DONE' "$LOG" 2>/dev/null; do
  sleep 60
done
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project${PYTHONPATH:+:$PYTHONPATH}"
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
cd "$ROOT"
PY="$CONDA_PREFIX/bin/python"

echo "======== after stage C $(date -Is) ========"
"$PY" - <<'PY'
import json
from pathlib import Path
root = Path("ral_v2")
audit = {"stage": "after_C", "objects": {}}
for oid in ("bottle", "bunny", "big_screwer"):
    bank = root / oid / "straight_bank"
    cohorts = json.loads((root / oid / "cohorts.json").read_text())
    dist = json.loads((bank / "natural_cstar_distribution.json").read_text())
    e01 = root / oid / "results" / "RAL_E01" / "e01_results.json"
    audit["objects"][oid] = {
        "natural": dist.get("counters"),
        "sizes_actual": cohorts.get("sizes_actual"),
        "sizes_requested": cohorts.get("sizes_requested"),
        "n_refinement_pool": cohorts.get("n_refinement_pool"),
        "n_repair_pool": cohorts.get("n_repair_pool"),
        "e01_status": json.loads(e01.read_text()).get("status") if e01.is_file() else None,
    }
    # provisional s_max freeze (protocol default until stretch-grid cal runs)
    smax = {"s_max": 1.5, "status": "provisional_default", "note": "replace after stretch-grid calibration on repair_calibration"}
    (root / oid / "s_max.json").write_text(json.dumps(smax, indent=2) + "\n")
Path("ral_v2/stage_c_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
print(json.dumps(audit, indent=2))
PY

for oid in bottle bunny big_screwer; do
  "$PY" -m new_experiment.ral_v2.run_e02_surrogate --object-id "$oid" \
    --out-dir "$ROOT/ral_v2/$oid/results/RAL_E02"
  # patch required_inputs with real paths
  "$PY" - <<PY
import json
from pathlib import Path
oid = "$oid"
root = Path("ral_v2") / oid
p = root / "results" / "RAL_E02" / "e02_results_manifest.json"
d = json.loads(p.read_text())
d["required_inputs"] = {
    "family_aware_checkpoint": str((root / "ebm_100k" / "checkpoints" / "best.pt").resolve()),
    "endpoint_bank": str((root / "straight_bank").resolve()),
    "cohort_manifest": str((root / "cohorts.json").resolve()),
    "s_max": str((root / "s_max.json").resolve()),
}
d["status"] = "inputs_ready_pending_runner"
p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
print("patched", p)
PY
done

echo "======== FOLLOWUP DONE $(date -Is) ========"
