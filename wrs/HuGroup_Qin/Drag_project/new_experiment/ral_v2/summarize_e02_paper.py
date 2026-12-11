"""Paper tab:surrogate: first 40 g10gate_s2 test tasks, same per-task Spearman as the old table."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.campaign import CAMPAIGN, e02_paper_dir, prior_spec, summary_path, with_prior
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS
from new_experiment.ral_v2.summarize_e02 import _aggregate, _task_values

import json

TEST_N = 40


def _one(object_id: str, campaign: str = CAMPAIGN) -> dict | None:
    coh_p = RAL_V2_ROOT / object_id / "e02_g10gate_s2_cohorts.json"
    rows_p = e02_paper_dir(object_id, "G20", campaign) / "e02_candidates.jsonl"
    if not coh_p.is_file() or not rows_p.is_file():
        return None
    cohorts = json.loads(coh_p.read_text())
    test_ids = list(cohorts["diagnostic_test"])[:TEST_N]
    cal_ids = set(cohorts["diagnostic_calibration"])
    spec = prior_spec()
    by_eid = defaultdict(list)
    for line in rows_p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("campaign") != campaign or r.get("prior_spec") != spec:
            continue
        by_eid[r["endpoint_id"]].append(r)
    test_ids = [t for t in test_ids if t in by_eid]
    if not test_ids:
        return None
    methods = [k for k in ("j_pos", "j_esdp_without_beta", "j_best", "j_esdp") if k in by_eid[test_ids[0]][0]]
    esdp = [float(r["j_esdp"]) for eid in cal_ids for r in by_eid.get(eid, []) if "j_esdp" in r]
    pos = [float(r["j_pos"]) for eid in cal_ids for r in by_eid.get(eid, []) if "j_pos" in r]
    sig_e = float(np.std(esdp)) if len(esdp) > 1 else 1.0
    sig_p = float(np.std(pos)) if len(pos) > 1 else 1.0
    rng = np.random.default_rng(20260901)
    out = {
        "object_id": object_id, "subset": "G20", "n_test": len(test_ids),
        "pool": "g10gate_s2", "sigma_esdp": sig_e, "sigma_pos": sig_p, "methods": {},
    }
    for method in methods:
        vals = []
        for eid in test_ids:
            rows = by_eid[eid]
            soft = np.asarray([float(r[method]) for r in rows])
            vals.append(_task_values(rows, soft))
        if vals:
            out["methods"][method] = _aggregate(vals, rng)
    return out


def main(campaign: str = CAMPAIGN):
    report = with_prior({"protocol": campaign, "pool": "g10gate_s2", "objects": {}})
    for oid in OBJECT_IDS:
        one = _one(oid, campaign)
        report["objects"][oid] = {"G20": one} if one else {}
    dest = summary_path("e02_paper_rank_summary", campaign)
    write_json_atomic(dest, report)
    print("wrote", dest)
    return dest


if __name__ == "__main__":
    main()
