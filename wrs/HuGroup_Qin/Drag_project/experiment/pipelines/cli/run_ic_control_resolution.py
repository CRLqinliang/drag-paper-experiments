"""Paired n_ctrl=8 vs 13 Round-3 diagnostic for IC Recovery >85%.

Runs cut-guided multiscale Round-3 only (frozen R1/R2 protocol elsewhere),
with curve-preserving knot insertion and waypoint-RMS-matched noise.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.cli.run_ic_budget_diagnostic import _json_float, _load_common
from experiment.protocol_v2.bspline import path_self_intersects_xy
from experiment.protocol_v2.cut_window import free_mask_for_cut
from experiment.protocol_v2.progressive_repair import anatomy_to_hgdp
from experiment.protocol_v2.recovery85 import (
    DEV_SEED_BASES,
    K_VERIFY,
    OPT_STEPS,
    POSITIVE_CONTROLS,
    ROUND3_SCALES,
    anatomy_dict_for_se2,
    build_refined_task_context,
    gate_control_resolution,
    generate_proposals_multiscale,
    override_task_context,
    panel_ids,
    resume_compatible,
    select_ic_union,
    verify_proposals,
)
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION


PROTOCOL_TAG = "recovery85_control_resolution_v1"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=bo_v2_cli._DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--bo_dir", required=True)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument(
        "--condition",
        required=True,
        choices=("run", "summarize", "controls"),
    )
    p.add_argument("--seed_rep", type=int, default=None)
    p.add_argument(
        "--n_ctrl",
        type=int,
        choices=(8, 13),
        default=None,
        help="Required for --condition run",
    )
    p.add_argument(
        "--panel",
        default="primary",
        choices=("primary", "never", "sensitive", "controls", "primary_plus_controls"),
    )
    p.add_argument("--task_ids", nargs="*", default=None)
    p.add_argument("--cut_window", type=int, default=1)
    p.add_argument("--refinement_mode", default="knot_insertion",
                   choices=("knot_insertion", "uniform_refit"))
    p.add_argument("--rms_match", action=argparse.BooleanOptionalAction, default=True)
    return p


def build_runtime(
    *,
    seed_rep: int,
    seed_base: int,
    n_ctrl: int,
    cut_window: int,
    refinement_mode: str,
    rms_match: bool,
    noise_std: float,
    lr: float,
    panel: str,
) -> dict[str, Any]:
    return {
        "protocol_tag": PROTOCOL_TAG,
        "seed_rep": int(seed_rep),
        "seed_base": int(seed_base),
        "n_ctrl": int(n_ctrl),
        "cut_window": int(cut_window),
        "refinement_mode": str(refinement_mode),
        "rms_match": bool(rms_match),
        "S": 10,
        "K": int(K_VERIFY),
        "opt_steps": int(OPT_STEPS),
        "scales": [list(x) for x in ROUND3_SCALES],
        "noise_std": float(noise_std),
        "lr": float(lr),
        "panel": str(panel),
        "lambda_btl": 0.0,
    }


def _knee_noise_lr(bo_dir: Path) -> tuple[float, float]:
    knee = json.loads((bo_dir / "knee.json").read_text(encoding="utf-8"))
    params = dict(knee.get("best_params") or {})
    noise = float(params.get("noise_std", knee.get("init_perturb_std", 0.1)))
    lr = float(params.get(
        "lr",
        (knee.get("search_space") or {}).get("fixed_runtime", {}).get("lr", 0.02),
    ))
    return noise, lr


def _run_one_task(
    task, cfg_base, *,
    n_ctrl: int, refinement_mode: str, rms_match: bool,
    cut_window: int, seed_base: int, noise_std: float, lr: float,
    runner, h_e, t_e, weights,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = replace(cfg_base, n_ctrl=int(n_ctrl), weights=weights, noise_std=noise_std, lr=lr)
    ctx, refine_diag = build_refined_task_context(
        task, cfg,
        robot=runner.robot, obj_cmodel=runner.obj_cmodel,
        fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
        refinement_mode=refinement_mode if n_ctrl != 8 else "uniform_refit",
        source_n_ctrl=8,
    )
    work = override_task_context(task, ctx)
    probe_se2 = np.asarray(ctx.resampled0.se2, dtype=np.float64)
    anat = anatomy_dict_for_se2(work, probe_se2, cfg, runner.robot, runner.obj_cmodel)
    anat_obj = anatomy_to_hgdp(anat, n_waypoints=int(probe_se2.shape[0]))
    s_values = np.asarray(ctx.resampled0.s_values, dtype=np.float64)
    free_mask = free_mask_for_cut(
        anat_obj, s_values, n_ctrl=int(n_ctrl), degree=int(cfg.degree),
        window=int(cut_window),
    )
    if not bool(free_mask.any()):
        free_mask = ctx.interior_mask.copy()

    props, meta, rms_scale = generate_proposals_multiscale(
        task=work, cfg_base=cfg, scales_plan=list(ROUND3_SCALES),
        opt_steps=OPT_STEPS, noise_std=noise_std, lr=lr,
        seed_base=int(seed_base) + 30_000, weights=weights,
        free_ctrl_mask=free_mask,
        robot=runner.robot, obj_cmodel=runner.obj_cmodel,
        fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
        rms_match=rms_match, reference_n_ctrl=8,
    )
    cfg_verify = replace(cfg, verify_topk=True)
    topk_p, topk_v, topk_m, rows = verify_proposals(
        work, props, meta, k=K_VERIFY, cfg=cfg_verify,
        robot=runner.robot, obj_cmodel=runner.obj_cmodel, record_anatomy=True,
        check_mode="full_diagnostic",
    )
    info = select_ic_union(
        proposals=topk_p, verified=topk_v, meta=topk_m,
        initial_hard_pass=bool(ctx.initial_hard_pass),
        initial_j_shgdp=float(ctx.initial_result.j_shgdp),
        cfg=cfg,
    )
    self_x = False
    if info.get("selected_se2") is not None:
        self_x = bool(path_self_intersects_xy(np.asarray(info["selected_se2"])))
    # Endpoint check vs original task endpoints.
    se2_init = np.asarray(task.initial_se2, dtype=np.float64)
    end_err = {
        "start_xy": float(np.linalg.norm(probe_se2[0, :2] - se2_init[0, :2])),
        "end_xy": float(np.linalg.norm(probe_se2[-1, :2] - se2_init[-1, :2])),
    }
    return {
        "task_id": str(task.task_id),
        "n_ctrl": int(n_ctrl),
        "refinement": refine_diag,
        "rms_scale": float(rms_scale),
        "recovered": bool(info["recovered"]),
        "selected_j_shgdp": _json_float(info["selected_j_shgdp"])
        if info["selected_j_shgdp"] is not None else None,
        "selected_j_dev": _json_float(info["selected_j_dev"])
        if info["selected_j_dev"] is not None else None,
        "selected_init_perturb_std": info.get("selected_init_perturb_std"),
        "n_hard_pass_verified": int(info["n_hard_pass_verified"]),
        "n_chains": len(props),
        "n_verifies": len(topk_v),
        "initial_anatomy": anat,
        "endpoint_error": end_err,
        "self_intersects": bool(self_x),
        "candidates": rows,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def _run(args: argparse.Namespace, out_dir: Path) -> int:
    if args.seed_rep is None or args.n_ctrl is None:
        raise SystemExit("--seed_rep and --n_ctrl required for --condition run")
    if int(args.seed_rep) < 0 or int(args.seed_rep) >= len(DEV_SEED_BASES):
        raise SystemExit(f"--seed_rep must be in 0..{len(DEV_SEED_BASES)-1}")
    seed_base = int(DEV_SEED_BASES[int(args.seed_rep)])
    bo_dir = Path(args.bo_dir)
    noise_std, lr = _knee_noise_lr(bo_dir)
    task_ids = list(args.task_ids) if args.task_ids else list(panel_ids(args.panel))
    args.task_ids = task_ids
    runtime = build_runtime(
        seed_rep=int(args.seed_rep), seed_base=seed_base,
        n_ctrl=int(args.n_ctrl), cut_window=int(args.cut_window),
        refinement_mode=str(args.refinement_mode), rms_match=bool(args.rms_match),
        noise_std=noise_std, lr=lr, panel=str(args.panel),
    )
    cell = f"nctrl{int(args.n_ctrl)}_r{int(args.seed_rep)}"
    output_path = out_dir / f"{cell}.json"
    existing: dict[str, Any] = {}
    if output_path.exists():
        blob = json.loads(output_path.read_text(encoding="utf-8"))
        if resume_compatible(
            blob, protocol_version=PROTOCOL_VERSION, runtime=runtime, task_ids=task_ids,
        ):
            existing = {row["task_id"]: row for row in blob.get("tasks", [])}

    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, _knee_noise, _knee_lr,
    ) = _load_common(args)
    # Force λ_btl=0 for Round-3 paired diagnostic.
    weights = replace(weights, lambda_btl=0.0)
    cfg = replace(
        base_cfg, scales=scales, selection_scales=selection_scales,
        weights=weights, noise_std=noise_std, lr=lr, verify_topk=False,
    )
    # Build at n_ctrl=8 first (cache structure), then refine per arm.
    cfg8 = replace(cfg, n_ctrl=8)
    tasks = _build_tasks(runner, task_ids, h_e, t_e, cfg8)

    rows = []
    for task in tasks:
        if task.task_id in existing:
            rows.append(existing[task.task_id])
            print(f"[ctrl_res] resume {cell} {task.task_id}", flush=True)
            continue
        print(f"[ctrl_res] START {cell} {task.task_id}", flush=True)
        row = _run_one_task(
            task, cfg,
            n_ctrl=int(args.n_ctrl), refinement_mode=str(args.refinement_mode),
            rms_match=bool(args.rms_match), cut_window=int(args.cut_window),
            seed_base=seed_base, noise_std=noise_std, lr=lr,
            runner=runner, h_e=h_e, t_e=t_e, weights=weights,
        )
        rows.append(row)
        blob = {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_tag": PROTOCOL_TAG,
            "runtime": runtime,
            "task_ids": task_ids,
            "tasks": rows,
            "complete": len(rows) == len(task_ids),
            "n_recovered": sum(1 for r in rows if r.get("recovered")),
            "recovered_task_ids": sorted(
                r["task_id"] for r in rows if r.get("recovered")
            ),
        }
        output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
        print(
            f"[ctrl_res] DONE {cell} {task.task_id} recovered={row['recovered']} "
            f"t={row['elapsed_sec']:.1f}s",
            flush=True,
        )
    print(f"[ctrl_res] wrote {output_path}", flush=True)
    return 0


def _run_controls(args: argparse.Namespace, out_dir: Path) -> int:
    """Positive-control curve-equivalence / endpoint checks (no proposal search)."""
    args.task_ids = list(POSITIVE_CONTROLS)
    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, noise_std, lr,
    ) = _load_common(args)
    cfg8 = replace(base_cfg, n_ctrl=8, scales=scales, selection_scales=selection_scales)
    tasks = _build_tasks(runner, args.task_ids, h_e, t_e, cfg8)
    rows = []
    for task in tasks:
        cfg13 = replace(cfg8, n_ctrl=13)
        ctx13, diag = build_refined_task_context(
            task, cfg13,
            robot=runner.robot, obj_cmodel=runner.obj_cmodel,
            fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
            refinement_mode="knot_insertion", source_n_ctrl=8,
        )
        se2_8 = np.asarray(task.context.resampled0.se2, dtype=np.float64)
        se2_13 = np.asarray(ctx13.resampled0.se2, dtype=np.float64)
        rows.append({
            "task_id": task.task_id,
            "curve_error": diag["curve_error"],
            "endpoint_start_xy": float(np.linalg.norm(se2_13[0, :2] - se2_8[0, :2])),
            "endpoint_end_xy": float(np.linalg.norm(se2_13[-1, :2] - se2_8[-1, :2])),
            "initial_hard_pass_8": bool(task.context.initial_hard_pass),
            "initial_hard_pass_13": bool(ctx13.initial_hard_pass),
            "anatomy_unchanged": (
                bool(task.context.initial_hard_pass) == bool(ctx13.initial_hard_pass)
            ),
        })
    out = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "controls": rows,
        "all_curve_ok": all(
            float(r["curve_error"]["max_se2"]) < 1e-10 for r in rows
        ),
        "all_endpoints_ok": all(
            r["endpoint_start_xy"] < 1e-10 and r["endpoint_end_xy"] < 1e-10 for r in rows
        ),
    }
    path = out_dir / "positive_controls.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[ctrl_res] wrote {path} curve_ok={out['all_curve_ok']}", flush=True)
    return 0


def _summarize(args: argparse.Namespace, out_dir: Path) -> int:
    cells_8 = []
    cells_13 = []
    for r in range(3):
        for n_ctrl, bucket in ((8, cells_8), (13, cells_13)):
            path = out_dir / f"nctrl{n_ctrl}_r{r}.json"
            if not path.exists():
                continue
            blob = json.loads(path.read_text(encoding="utf-8"))
            if blob.get("complete"):
                bucket.append(blob)
    if len(cells_8) < 3 or len(cells_13) < 3:
        print(
            f"[ctrl_res] incomplete: n8={len(cells_8)} n13={len(cells_13)} (need 3 each)",
            flush=True,
        )

    per_seed_delta: dict[int, int] = {}
    new_by_seed: dict[int, set[str]] = {}
    j_dev_ratios: list[float] = []
    any_self = False
    for r in range(3):
        c8 = next((c for c in cells_8 if c["runtime"]["seed_rep"] == r), None)
        c13 = next((c for c in cells_13 if c["runtime"]["seed_rep"] == r), None)
        if c8 is None or c13 is None:
            continue
        ids8 = set(c8.get("recovered_task_ids") or [])
        ids13 = set(c13.get("recovered_task_ids") or [])
        new = sorted(ids13 - ids8)
        lost = sorted(ids8 - ids13)
        per_seed_delta[r] = len(new) - len(lost)
        new_by_seed[r] = set(new)
        # Quality: j_dev of new recoveries vs paired 8-arm failures' median.
        map8 = {t["task_id"]: t for t in c8.get("tasks") or []}
        map13 = {t["task_id"]: t for t in c13.get("tasks") or []}
        base_devs = [
            float(t["selected_j_dev"])
            for t in (c8.get("tasks") or [])
            if t.get("recovered") and t.get("selected_j_dev") is not None
        ]
        base_med = float(np.median(base_devs)) if base_devs else None
        for tid in new:
            jd = map13[tid].get("selected_j_dev")
            if jd is not None and base_med and base_med > 0:
                j_dev_ratios.append(float(jd) / base_med)
            if map13[tid].get("self_intersects"):
                any_self = True

    # Tasks newly recovered on >=2 seeds.
    counts: dict[str, int] = {}
    for s in new_by_seed.values():
        for tid in s:
            counts[tid] = counts.get(tid, 0) + 1
    repeated = sorted(tid for tid, n in counts.items() if n >= 2)
    med_ratio = float(np.median(j_dev_ratios)) if j_dev_ratios else None
    gate = gate_control_resolution(
        per_seed_delta, repeated,
        median_j_dev_ratio=med_ratio, any_self_intersect=any_self,
    )

    # Per-arm rates on panel.
    rates = {
        "n_ctrl_8": {
            str(c["runtime"]["seed_rep"]): c["n_recovered"] / max(1, len(c["task_ids"]))
            for c in cells_8
        },
        "n_ctrl_13": {
            str(c["runtime"]["seed_rep"]): c["n_recovered"] / max(1, len(c["task_ids"]))
            for c in cells_13
        },
    }
    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "n_complete_pairs": min(len(cells_8), len(cells_13)),
        "rates": rates,
        "per_seed_delta_13_minus_8": {str(k): int(v) for k, v in per_seed_delta.items()},
        "repeated_new_tasks": repeated,
        "median_j_dev_ratio": med_ratio,
        "gate": gate.to_dict(),
        "recommendation": (
            "promote_hybrid_r3_nctrl13" if gate.passed else "keep_nctrl8_stop_resolution"
        ),
    }
    path = out_dir / "summary_control_resolution.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(args.out_dir or (Path(args.bo_dir) / "recovery85" / "control_resolution"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition == "run":
        return _run(args, out_dir)
    if args.condition == "controls":
        return _run_controls(args, out_dir)
    return _summarize(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
