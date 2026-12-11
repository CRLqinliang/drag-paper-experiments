"""Write the five-object ebm_100k_gate.json."""
from __future__ import annotations

import json

from new_experiment.ral_v2 import PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS


def main():
    report = {"protocol": PAIRED_PROTOCOL, "objects": {}}
    for oid in OBJECT_IDS:
        p = RAL_V2_ROOT / oid / "ebm_100k_paired_v1" / "ebm_100k_gate.json"
        report["objects"][oid] = json.loads(p.read_text()) if p.is_file() else {"ok": False}
    report["ok"] = all(v.get("fa") for v in report["objects"].values())
    write_json_atomic(RAL_V2_ROOT / "ebm_100k_gate.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
