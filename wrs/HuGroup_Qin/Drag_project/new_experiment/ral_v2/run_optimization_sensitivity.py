"""End-to-end alpha_e/Lambda sensitivity on frozen paired test tasks."""
from __future__ import annotations

import argparse
from pathlib import Path

from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.refinement_run import run_object


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--parameter", choices=("alpha_e", "lambda"), required=True)
    ap.add_argument("--value", type=float, required=True)
    ap.add_argument(
        "--cohort-kind", choices=("refinement", "repair"), required=True
    )
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--max-new-trials", type=int, default=None)
    args = ap.parse_args()

    alpha_e = args.value if args.parameter == "alpha_e" else 32.0
    lambda_opt = args.value if args.parameter == "lambda" else 0.25
    root = RAL_V2_ROOT / args.object_id
    setting = f"{args.parameter}_{args.value:g}"
    out = (
        root
        / "results"
        / "optimization_sensitivity_paired_v1"
        / setting
        / args.cohort_kind
    )
    run_object(
        args.object_id,
        split="test",
        cohort_kind=args.cohort_kind,
        methods=["cma_j_esdp"],
        n_seeds=args.n_seeds,
        out_dir=out,
        max_new_trials=args.max_new_trials,
        shortlist_policy="global",
        lambda_opt=lambda_opt,
        alpha_e_opt=alpha_e,
        hard_cap=10,
        bank_dir=root / "paired_straight_bank_v1",
        cohorts_path=root / "paired_cohorts.json",
        grasp_subset="G20",
        task_cohort_key=f"optimization_sensitivity_{args.cohort_kind}",
    )
    print("wrote", Path(out))


if __name__ == "__main__":
    main()
