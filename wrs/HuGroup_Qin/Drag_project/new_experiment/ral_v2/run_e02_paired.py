"""E02 on G10/G20/G40 using one independent diagnostic pool."""
from __future__ import annotations

import argparse

from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2 import GRASP_SUBSETS
from new_experiment.ral_v2.build_e02_diagnostic import build
from new_experiment.ral_v2.campaign import CAMPAIGN, e02_dir, log_dir
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.run_e02_surrogate import run_e02


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--subset", default="G20", choices=GRASP_SUBSETS)
    ap.add_argument("--max-tasks", type=int)
    ap.add_argument("--campaign", default=CAMPAIGN)
    args = ap.parse_args()
    bank = build(args.object_id)
    cfg = NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{args.object_id}.yaml"
    out = e02_dir(args.object_id, args.subset, args.campaign)
    hb = log_dir(args.campaign) / f"e02_{args.object_id}_{args.subset}.heartbeat.json"
    print("wrote", run_e02(
        args.object_id, config_path=cfg, out_dir=out,
        grasp_subset=args.subset, max_tasks=args.max_tasks,
        bank_dir=bank,
        cohorts_path=RAL_V2_ROOT / args.object_id / "e02_diagnostic_cohorts.json",
        heartbeat_path=hb,
        campaign=args.campaign,
    ))


if __name__ == "__main__":
    main()
