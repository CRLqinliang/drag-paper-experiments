"""Rescore the paper tab:surrogate pool (g10gate_s2, stretch_max=2.0)."""
from __future__ import annotations

import argparse

from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.campaign import CAMPAIGN, e02_paper_dir, log_dir
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.run_e02_surrogate import run_e02

STRETCH_MAX = 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--subset", default="G20")
    ap.add_argument("--campaign", default=CAMPAIGN)
    args = ap.parse_args()
    out = e02_paper_dir(args.object_id, args.subset, args.campaign)
    hb = log_dir(args.campaign) / f"e02_paper_{args.object_id}_{args.subset}.heartbeat.json"
    print("wrote", run_e02(
        args.object_id,
        config_path=NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{args.object_id}.yaml",
        out_dir=out,
        grasp_subset=args.subset,
        bank_dir=RAL_V2_ROOT / args.object_id / "g10gate_bank_v1",
        cohorts_path=RAL_V2_ROOT / args.object_id / "e02_g10gate_s2_cohorts.json",
        stretch_max=STRETCH_MAX,
        heartbeat_path=hb,
        campaign=args.campaign,
    ))


if __name__ == "__main__":
    main()
