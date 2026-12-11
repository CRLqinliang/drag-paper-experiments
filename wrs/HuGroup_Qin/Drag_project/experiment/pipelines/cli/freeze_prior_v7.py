"""Freeze prior-v7 protocol manifest (task splits, prior, seeds, budgets)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.protocol_v2.prior_v7_protocol import (
    DEFAULT_OUT_ROOT,
    freeze_manifest,
    k_max_for_lambda,
)
from experiment.protocol_v2 import transition_prior
from experiment.protocol_v2.mode_index import ModeIndex


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Freeze prior-v7 experiment manifest")
    p.add_argument("--base_config", required=True)
    p.add_argument("--out_root", default=str(DEFAULT_OUT_ROOT))
    p.add_argument("--cache", default=None)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--grasp_only_checkpoint", default=None)
    p.add_argument(
        "--ic_calibration_json",
        default="experiment/results/paper/bo_ic/calibration.json",
        help="Existing IC calibration task list to keep disjoint from Exp1/2",
    )
    p.add_argument(
        "--ic_holdout_json",
        default="experiment/results/paper/bo_ic/ic_repair_compact_v2_raw/holdout_task_ids.json",
        help="Existing IC holdout task list",
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--perturb_scales", default="0.02,0.05")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    from experiment.lib.core.config import load_experiment_config

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    extra = getattr(cfg, "extra", None) or {}
    cache = args.cache or str(getattr(cfg, "exp1_precomputed_path", "") or "")
    fa = args.family_aware_checkpoint or str(
        getattr(cfg, "family_aware_checkpoint", None)
        or extra.get("family_aware_checkpoint")
        or ""
    )
    go = args.grasp_only_checkpoint or (
        str(Path(fa).resolve().parent.parent / "grasp_only_ebm" / "best.pt") if fa else ""
    )
    if not cache or not fa:
        raise SystemExit("cache and family_aware_checkpoint are required")

    ic_cal = json.loads(Path(args.ic_calibration_json).read_text(encoding="utf-8"))["task_ids"]
    hold_blob = json.loads(Path(args.ic_holdout_json).read_text(encoding="utf-8"))
    ic_hold = list(hold_blob.get("task_ids") or hold_blob)

    scales = tuple(float(x) for x in args.perturb_scales.split(",") if x.strip())
    manifest = freeze_manifest(
        Path(args.out_root),
        cache_path=cache,
        family_aware_checkpoint=fa,
        grasp_only_checkpoint=go,
        ic_calibration_task_ids=ic_cal,
        ic_holdout_task_ids=ic_hold,
        seed=int(args.seed),
        perturb_scales=scales,
    )

    # Smoke gate numbers (offline, no WRS).
    mi = ModeIndex(num_grasps=57, num_families=8)
    for m_layers in (10, 40, 80):
        prior = transition_prior.layer_probabilities(
            manifest.lambda_rg, manifest.lambda_sw, mi, m_layers,
        )
        p0 = transition_prior.release_count_zero_probability(prior)
        assert abs(p0 - math_exp_neg_lambda(manifest.lambda_rg + manifest.lambda_sw)) < 1e-12
        log_t = transition_prior.log_transition_matrix(mi, prior)
        assert transition_prior.check_row_normalized(log_t)

    k_max = k_max_for_lambda(manifest.lambda_rg, manifest.lambda_sw)
    gate = {
        "row_normalization": True,
        "p_stay_M_equals_e_neg_Lambda": True,
        "k_max_at_Lambda1": int(k_max),
        "n_scale_calib": len(manifest.scale_calibration_task_ids),
        "n_pilot": len(manifest.pilot_task_ids),
        "n_test": len(manifest.test_task_ids),
        "n_ic_cal": len(manifest.ic_calibration_task_ids),
        "n_ic_holdout": len(manifest.ic_holdout_task_ids),
        "disjoint_ok": _check_disjoint(manifest),
    }
    Path(args.out_root, "smoke_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({"manifest": str(Path(args.out_root) / "manifest.json"), **gate}, indent=2))


def math_exp_neg_lambda(lam: float) -> float:
    import math
    return math.exp(-float(lam))


def _check_disjoint(manifest) -> bool:
    sets = [
        set(manifest.scale_calibration_task_ids),
        set(manifest.pilot_task_ids),
        set(manifest.test_task_ids),
        set(manifest.ic_calibration_task_ids),
        set(manifest.ic_holdout_task_ids),
    ]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if sets[i] & sets[j]:
                return False
    return True


if __name__ == "__main__":
    main()
