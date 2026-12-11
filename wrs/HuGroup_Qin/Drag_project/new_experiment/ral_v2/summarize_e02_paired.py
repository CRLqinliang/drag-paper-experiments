"""Summarize flat-campaign E02 diagnostic test cohorts."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from new_experiment.ral_v2 import GRASP_SUBSETS
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.campaign import CAMPAIGN, e02_dir, prior_spec, summary_path, with_prior
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS
from new_experiment.ral_v2.summarize_e02 import _aggregate, _task_values


def _one(object_id: str, subset: str, campaign: str = CAMPAIGN) -> dict | None:
    root = RAL_V2_ROOT / object_id
    coh_p = root / "e02_diagnostic_cohorts.json"
    rows_p = e02_dir(object_id, subset, campaign) / "e02_candidates.jsonl"
    if not coh_p.is_file() or not rows_p.is_file():
        return None
    cohorts = json.loads(coh_p.read_text())
    test_ids = list(cohorts.get("diagnostic_test") or [])
    cal_ids = set(cohorts.get("diagnostic_calibration") or [])
    spec = prior_spec()
    by_eid = defaultdict(list)
    for line in rows_p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("campaign") != campaign or r.get("prior_spec") != spec:
            continue
        by_eid[r.get("endpoint_id") or r.get("task_id")].append(r)
    test_ids = [t for t in test_ids if t in by_eid]
    if not test_ids:
        return None
    sample = by_eid[test_ids[0]]
    methods = [k for k in ("j_pos", "j_esdp_without_beta", "j_best", "j_esdp") if k in sample[0]]
    esdp = [float(r["j_esdp"]) for eid in cal_ids for r in by_eid.get(eid, []) if "j_esdp" in r]
    pos = [float(r["j_pos"]) for eid in cal_ids for r in by_eid.get(eid, []) if "j_pos" in r]
    sig_e = float(np.std(esdp)) if len(esdp) > 1 else 1.0
    sig_p = float(np.std(pos)) if len(pos) > 1 else 1.0
    rng = np.random.default_rng(20260901)
    out = {
        "object_id": object_id, "subset": subset, "n_test": len(test_ids),
        "sigma_esdp": sig_e, "sigma_pos": sig_p, "methods": {},
    }
    for method in methods:
        vals = []
        for eid in test_ids:
            rows = by_eid[eid]
            if method not in rows[0]:
                continue
            soft = np.asarray([float(r[method]) for r in rows])
            vals.append(_task_values(rows, soft))
        if vals:
            out["methods"][method] = _aggregate(vals, rng)
    return out


def main(campaign: str = CAMPAIGN):
    report = with_prior({"protocol": campaign, "objects": {}})
    for oid in OBJECT_IDS:
        report["objects"][oid] = {s: _one(oid, s, campaign) for s in GRASP_SUBSETS}
    dest = summary_path("e02_rank_summary", campaign)
    write_json_atomic(dest, report)
    print(json.dumps({
        "protocol": campaign,
        "n": sum(1 for oid in OBJECT_IDS for s in GRASP_SUBSETS if report["objects"][oid][s]),
        "path": str(dest),
    }, indent=2))
    return dest


if __name__ == "__main__":
    main()
