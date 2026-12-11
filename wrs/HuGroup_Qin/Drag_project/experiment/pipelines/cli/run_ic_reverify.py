"""Re-verify the final IC operating point on all 30 calibration tasks.

If diagnostic adopted ``lambda_cmp>0``, run four-term Stage-2 on all tasks.
Otherwise mark the three-term knee as final.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _base_cfg, _build_tasks
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.protocol_v2.bo_ic import (
    CASE_IC,
    evaluate_trial_stage2_ic,
    selection_scales_from_fixed,
    stage2_metrics,
    weights_from_params_ic,
)
from experiment.protocol_v2.bo_objectives import FixedScales
from experiment.protocol_v2.ic_diagnostic import condition_weights
from experiment.protocol_v2.proposal import ComponentScales
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=bo_v2_cli._DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--bo_dir", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--S", type=int, default=10)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--opt_steps", type=int, default=10)
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    bo_dir = Path(args.bo_dir)
    knee = json.loads((bo_dir / "knee.json").read_text(encoding="utf-8"))
    cal = json.loads((bo_dir / "calibration.json").read_text(encoding="utf-8"))
    decision_path = bo_dir / "diagnostic" / "adoption_decision.json"
    if not decision_path.exists():
        raise SystemExit(f"missing {decision_path}; run run_ic_cmp_diagnostic first")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))

    if knee.get("protocol_version") != PROTOCOL_VERSION:
        raise SystemExit("protocol_version mismatch in knee.json")

    adopt = bool(decision.get("adopt"))
    lam_cmp = float(decision.get("lambda_cmp", 0.0))
    reverify_dir = bo_dir / "reverify"
    reverify_dir.mkdir(parents=True, exist_ok=True)

    final_params = dict(knee["best_params"])
    final_params["lambda_cmp"] = 0.0
    if adopt and lam_cmp > 0.0:
        final_params = condition_weights(
            knee["best_params"], condition="plus_cmp", lambda_cmp=lam_cmp,
        )
    else:
        # Three-term knee is final; still write a manifest without re-running.
        manifest = {
            "protocol_version": PROTOCOL_VERSION,
            "case": CASE_IC,
            "adopt_j_cmp": False,
            "lambda_cmp": 0.0,
            "final_params": final_params,
            "source": "three_term_knee",
            "knee_metrics": knee.get("knee_metrics"),
            "note": "J_cmp not adopted; three-term knee is the final operating point.",
        }
        (bo_dir / "final_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
        )
        (reverify_dir / "results.json").write_text(
            json.dumps({"skipped": True, "reason": "lambda_cmp_not_adopted"}, indent=2) + "\n",
            encoding="utf-8",
        )
        print("[ic_reverify] J_cmp not adopted; wrote final_manifest from knee", flush=True)
        return 0

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    extra = getattr(cfg, "extra", None) or {}
    fa_ckpt = (
        args.family_aware_checkpoint
        or str(getattr(cfg, "family_aware_checkpoint", "") or "")
        or str(extra.get("family_aware_checkpoint", "") or "")
    )
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=fa_ckpt)
    h_e, t_e = bo_v2_cli._load_calibration(fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt)

    args.r_theta = float(knee.get("r_theta", 1.0))
    args.grad_clip_norm = float(knee["grad_clip_norm"]) if knee.get("grad_clip_norm") is not None else 5.0
    args.noise_anneal_final_frac = float(knee.get("noise_anneal_final_frac", 0.3))
    args.opt_scale_xy = float(knee.get("opt_scale_xy", 0.05))
    args.opt_scale_theta = float(knee.get("opt_scale_theta", 0.3))
    args.init_perturb_std = float(knee.get("init_perturb_std", 0.1))
    base_cfg = _base_cfg(args, runner)
    base_cfg = replace(base_cfg, S=args.S, K=args.K, opt_steps=args.opt_steps)
    scales = ComponentScales(**knee["component_scales"])
    bo_scales = FixedScales(**(knee.get("bo_scales") or cal["bo_scales"]))
    tasks = _build_tasks(runner, list(cal["task_ids"]), h_e, t_e, replace(base_cfg, scales=scales))

    weights, noise_std, lr = weights_from_params_ic(final_params)
    if float(weights.lambda_cmp) > 0.0:
        weights = replace(weights, lambda_len=1.0, lambda_cur=1.0)
    cfg_r = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales_from_fixed(bo_scales, scales),
        verify_topk=True,
    )
    outcomes = evaluate_trial_stage2_ic(
        runner.robot, runner.obj_cmodel, runner.fa_rt, runner.gf_cpu,
        h_e, t_e, tasks, cfg_r, weights, noise_std, lr,
    )
    metrics = stage2_metrics(outcomes, bo_scales)
    # Paired comparison vs three-term knee metrics.
    knee_m = knee.get("knee_metrics") or {}
    paired = {
        "R_5_knee": knee_m.get("R_5"),
        "R_5_final": metrics["R_5"],
        "mean_j_n_knee": knee_m.get("mean_j_shgdp_rec_n"),
        "mean_j_n_final": metrics["mean_j_shgdp_rec_n"],
        "mean_d_n_knee": knee_m.get("mean_j_dev_rec_n"),
        "mean_d_n_final": metrics["mean_j_dev_rec_n"],
        "mean_cmp_knee": knee_m.get("mean_j_cmp_rec"),
        "mean_cmp_final": metrics["mean_j_cmp_rec"],
    }
    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "adopt_j_cmp": True,
        "lambda_cmp": lam_cmp,
        "final_params": final_params,
        "metrics": metrics,
        "paired_vs_knee": paired,
    }
    (reverify_dir / "results.json").write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "case": CASE_IC,
        "adopt_j_cmp": True,
        "lambda_cmp": lam_cmp,
        "final_params": final_params,
        "source": "four_term_reverify",
        "metrics": metrics,
        "paired_vs_knee": paired,
        "calibration_task_ids": list(cal["task_ids"]),
        "n_cal": len(cal["task_ids"]),
        "K": args.K,
    }
    (bo_dir / "final_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ic_reverify] adopted lambda_cmp={lam_cmp}; R5={metrics['R_5']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
