"""Freeze J_sum σ_esdp/σ_pos from flat-campaign E02 calibration pools."""
from __future__ import annotations

import json

import numpy as np

from new_experiment.ral_v2 import GRASP_SUBSETS
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.campaign import CAMPAIGN, e02_dir, prior_spec, summary_path, with_prior
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS


def _sigma(object_id: str, subset: str, campaign: str = CAMPAIGN) -> dict | None:
    d = e02_dir(object_id, subset, campaign)
    rows_p = d / "e02_candidates.jsonl"
    coh_p = RAL_V2_ROOT / object_id / "e02_diagnostic_cohorts.json"
    if not rows_p.is_file() or not coh_p.is_file():
        return None
    cal = set(json.loads(coh_p.read_text())["diagnostic_calibration"])
    spec = prior_spec()
    esdp, pos = [], []
    for line in rows_p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("endpoint_id") not in cal:
            continue
        if r.get("campaign") != campaign or r.get("prior_spec") != spec:
            continue
        esdp.append(float(r["j_esdp"]))
        pos.append(float(r["j_pos"]))
    if len(esdp) < 5:
        return None
    return {
        "sigma_esdp": float(np.std(esdp)),
        "sigma_pos": float(np.std(pos)),
        "n": len(esdp),
        "subset": subset,
    }


def main(campaign: str = CAMPAIGN):
    out = with_prior({"protocol": campaign})
    for oid in OBJECT_IDS:
        block = _sigma(oid, "G20", campaign) or {}
        for sub in GRASP_SUBSETS:
            s = _sigma(oid, sub, campaign)
            if s:
                block[sub] = s
        if block:
            out[oid] = block
    dest = summary_path("e02_table_summary", campaign)
    write_json_atomic(dest, out)
    print(json.dumps(out, indent=2, sort_keys=True))
    return dest


if __name__ == "__main__":
    main()
