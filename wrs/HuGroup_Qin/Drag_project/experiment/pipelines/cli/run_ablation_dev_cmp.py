"""Paired FP/FC ablation of J_dev and J_cmp after frozen v5 BO winners.

Conditions:
  FP-full / FP-no-dev
  FC-full / FC-no-cmp

Each held-out task is evaluated with ``--n_seeds`` paired optimizer seeds.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.cli.run_bo_v2 import _DEFAULT_CACHE, _load_calibration, _select_tasks
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.bo_weights import load_all_case_presets
from experiment.protocol_v2.bspline import path_self_intersects_xy, xy_length_turn_numpy
from experiment.protocol_v2.exp2_metrics import TaskCaseOutcome
from experiment.protocol_v2.proposal import ComponentScales, ProposalWeights
from experiment.protocol_v2.repair_v2 import RepairConfig, repair_trajectory_v2


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=_DEFAULT_CACHE)
    p.add_argument("--bo_dir", required=True, help="Directory with FP/FC *_best.json")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_test", type=int, default=5)
    p.add_argument("--n_seeds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--S", type=int, default=10)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--device", default=None)
    return p


def _ablation_weights(case: str, weights: ProposalWeights, ablation_id: str) -> ProposalWeights:
    d = {
        "lambda_sdp": weights.lambda_sdp,
        "lambda_pos": weights.lambda_pos,
        "lambda_btl": weights.lambda_btl,
        "lambda_dev": weights.lambda_dev,
        "lambda_cmp": weights.lambda_cmp,
        "lambda_ctl": weights.lambda_ctl,
        "lambda_len": weights.lambda_len,
        "lambda_cur": weights.lambda_cur,
        "lambda_box": weights.lambda_box,
        "t_s": weights.t_s,
        "t_p": weights.t_p,
        "t_b": weights.t_b,
    }
    if ablation_id == "fp_no_dev":
        d["lambda_dev"] = 0.0
    elif ablation_id == "fc_no_cmp":
        d["lambda_cmp"] = 0.0
        d["lambda_len"] = 0.0
        d["lambda_cur"] = 0.0
    elif ablation_id in ("fp_full", "fc_full"):
        pass
    else:
        raise ValueError(ablation_id)
    return ProposalWeights(**d)


def _condition_list(presets: dict) -> list[tuple[str, str, ProposalWeights, dict]]:
    """Return (ablation_id, case, weights, preset_entry)."""
    out = []
    fp = presets["feasible_preserve"]
    fc = presets["feasible_connectivity"]
    out.append(("fp_full", "feasible_preserve", fp["weights"], fp))
    out.append(("fp_no_dev", "feasible_preserve", _ablation_weights("feasible_preserve", fp["weights"], "fp_no_dev"), fp))
    out.append(("fc_full", "feasible_connectivity", fc["weights"], fc))
    out.append(("fc_no_cmp", "feasible_connectivity", _ablation_weights("feasible_connectivity", fc["weights"], "fc_no_cmp"), fc))
    return out


def _scales_from_preset(entry: dict) -> ComponentScales | None:
    blob = entry.get("component_scales")
    if not blob:
        return None
    if hasattr(blob, "scale_sdp"):
        return blob
    return ComponentScales(**{
        ("scale_cmp" if k == "scale_geo" else k): float(v) for k, v in blob.items()
    })


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        config.device = args.device
    extra = getattr(config, "extra", None) or {}
    fa_ckpt = str(extra.get("family_aware_checkpoint", "") or "")
    runner = BORunner(config, args.cache, family_aware_checkpoint=fa_ckpt or None)
    h_e, t_e = _load_calibration(fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt)
    presets = load_all_case_presets(Path(args.bo_dir), cases=("feasible_preserve", "feasible_connectivity"))

    # Held-out feasible IDs: exclude FP calibration IDs.
    cal_ids = set(presets["feasible_preserve"].get("calibration_task_ids") or [])
    cal_ids |= set(presets["feasible_connectivity"].get("calibration_task_ids") or [])
    pool = _select_tasks(runner, "feasible_preserve", max(args.n_test + len(cal_ids), args.n_test), args.seed)
    test_ids = [tid for tid in pool if tid not in cal_ids][: args.n_test]
    if len(test_ids) < args.n_test:
        # Fall back to any remaining feasible-looking IDs.
        extras = [tid for tid in runner.trs_by_id if tid not in cal_ids and tid not in test_ids]
        test_ids.extend(extras[: args.n_test - len(test_ids)])

    records: list[dict] = []
    traj_dir = out_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    for ablation_id, case, weights, entry in _condition_list(presets):
        preference = "preserve" if case.endswith("preserve") else "connectivity"
        scales = _scales_from_preset(entry)
        for tid in test_ids:
            tr = runner.trs_by_id[tid]
            tau0 = trajectory_row_to_trajectory(tr)
            grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
            grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
            pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
            rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
            l0, t0 = xy_length_turn_numpy(tau0.se2)
            for seed_i in range(args.n_seeds):
                cfg = RepairConfig(
                    weights=weights,
                    S=args.S, K=args.K, opt_steps=args.opt_steps,
                    lr=float(entry["lr"]), noise_std=float(entry["noise_std"]),
                    n_ctrl=8, degree=3, mu_rg=1.0, mu_sw=1.0, t_h=0.5,
                    tau_joint=runner.tau_joint, family_joints=runner.family_joints,
                    b_pre=0.05, optimizer="langevin",
                    scales=scales,
                    r_theta=float(entry.get("r_theta", 1.0)),
                    grad_clip_norm=entry.get("grad_clip_norm"),
                    noise_anneal_final_frac=float(entry.get("noise_anneal_final_frac", 1.0)),
                    opt_scale_xy=float(entry.get("opt_scale_xy", 0.05)),
                    opt_scale_theta=float(entry.get("opt_scale_theta", 0.3)),
                    init_perturb_std=float(entry.get("init_perturb_std", 0.1)),
                    init_corr_length=float(entry.get("init_corr_length", 3.0)),
                    verify_topk=True,
                    gamma_cmp=0.1,
                    seed_offset=1000 * seed_i,
                )
                out = repair_trajectory_v2(
                    runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2,
                    pos0, rot0, runner.fa_rt, runner.gf_cpu, h_e, t_e, preference, cfg,
                )
                sel = out.selection
                se2 = out.selected_se2 if out.selected_se2 is not None else out.initial_se2
                ly, ty = xy_length_turn_numpy(se2)
                j_cmp_val = float("nan")
                if sel.ok and sel.selected is not None:
                    j_cmp_val = float(sel.selected.j_cmp)
                outcome = TaskCaseOutcome(
                    task_id=tid,
                    initial_hard_pass=bool(out.initial_hard_pass),
                    initial_j_shgdp=float(out.initial_result.j_shgdp),
                    selection_ok=bool(sel.ok),
                    selected_hard_pass=bool(sel.ok and sel.selected is not None and sel.selected.hard_pass),
                    selected_j_shgdp=(
                        float(sel.selected.j_shgdp) if sel.ok and sel.selected is not None else float("inf")
                    ),
                    dev=float(sel.selected.dev) if sel.ok and sel.selected is not None else float("inf"),
                    j_cmp=j_cmp_val,
                    xy_length=ly,
                    xy_turn=ty,
                    xy_length0=l0,
                    xy_turn0=t0,
                    self_intersects=bool(path_self_intersects_xy(se2)),
                    seed=seed_i,
                    ablation_id=ablation_id,
                )
                records.append(asdict(outcome))
                # Seed-0 trajectories for the 2x2 qualitative figure.
                if seed_i == 0:
                    np.savez_compressed(
                        traj_dir / f"{ablation_id}__{tid}.npz",
                        initial_se2=np.asarray(out.initial_se2, dtype=np.float64),
                        selected_se2=np.asarray(se2, dtype=np.float64),
                        initial_j_shgdp=float(out.initial_result.j_shgdp),
                        selected_j_shgdp=float(outcome.selected_j_shgdp),
                        dev=float(outcome.dev),
                        j_cmp=float(j_cmp_val) if np.isfinite(j_cmp_val) else np.nan,
                    )
                print(
                    f"[ablation] {ablation_id} task={tid} seed={seed_i} "
                    f"J={outcome.selected_j_shgdp:.3g} D={outcome.dev:.3g} "
                    f"cmp={outcome.j_cmp} turn={ty:.3g}",
                    flush=True,
                )

    summary_path = out_dir / "ablation_dev_cmp_raw.json"
    summary_path.write_text(json.dumps({"records": records}, indent=2) + "\n", encoding="utf-8")

    # Aggregate: mean over seeds within task, then mean over tasks.
    by_cond: dict[str, list[dict]] = {}
    for row in records:
        by_cond.setdefault(row["ablation_id"], []).append(row)

    agg = {}
    for abl, rows in by_cond.items():
        tasks = sorted({r["task_id"] for r in rows})
        task_means = []
        for tid in tasks:
            sub = [r for r in rows if r["task_id"] == tid]
            task_means.append({
                "j_shgdp": float(np.nanmean([r["selected_j_shgdp"] for r in sub])),
                "dev": float(np.nanmean([r["dev"] for r in sub])),
                "j_cmp": float(np.nanmean([r["j_cmp"] for r in sub if np.isfinite(r["j_cmp"] or np.nan)])),
                "xy_turn_ratio": float(np.nanmean([
                    (r["xy_turn"] / max(r["xy_turn0"], 1e-6)) for r in sub
                ])),
                "xy_length_ratio": float(np.nanmean([
                    (r["xy_length"] / max(r["xy_length0"], 1e-6)) for r in sub
                ])),
                "self_x_rate": float(np.mean([1.0 if r["self_intersects"] else 0.0 for r in sub])),
                "improve_rate": float(np.mean([
                    1.0 if (
                        r["selection_ok"] and r["selected_hard_pass"]
                        and r["selected_j_shgdp"] < r["initial_j_shgdp"]
                    ) else 0.0
                    for r in sub
                ])),
                "hard_pass_rate": float(np.mean([
                    1.0 if r["selection_ok"] and r["selected_hard_pass"] else 0.0 for r in sub
                ])),
            })
        agg[abl] = {
            key: float(np.nanmean([tm[key] for tm in task_means]))
            for key in task_means[0]
        }
        agg[abl]["n_tasks"] = len(tasks)
        agg[abl]["n_seeds"] = args.n_seeds

    (out_dir / "ablation_dev_cmp_summary.json").write_text(
        json.dumps(agg, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(agg, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
