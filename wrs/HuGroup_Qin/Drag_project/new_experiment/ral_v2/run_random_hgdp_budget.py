"""Random fixed-endpoint B-splines checked by HG-DP under the ESDP-CMA wall-clock.

Each task and seed draws i.i.d. interior controls from the CMA initial Gaussian
and hard-checks them until the recorded ESDP-CMA time at H=10 is spent.
There is no learned score and no CMA update. Every finished check is eligible.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.results_io import append_jsonl
from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    assert_se2_in_ebm_domain,
    project_control_xy,
)
from new_experiment.core.bspline import fit_initial_spline, resample_once
from new_experiment.core.mode_index import ModeIndex
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME
from new_experiment.ral_v2.refinement_run import _load_s_max, _select_j_shgdp, _verify_dual_lambda

CAMPAIGN = "paired_flat_v1"
KINDS = ("refinement", "repair")


def _esdp_rows(object_id: str, kind: str, campaign: str = CAMPAIGN) -> list[dict]:
    path = (
        RAL_V2_ROOT / object_id / "results"
        / f"RAL_paired_{campaign}_G20_{kind}" / "trials.jsonl"
    )
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("method") == "cma_j_esdp":
            rows.append(row)
    return rows


def _done(path: Path) -> set[tuple]:
    if not path.is_file():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        keys.add((row["kind"], row["task_id"], int(row["seed"])))
    return keys


def _budget(row: dict) -> float:
    return (
        float(row["proposal_runtime_s"])
        + float(row["shortlist_runtime_s"])
        + float(row["hard_runtime_s"])
    )


def _one_trial(env, rcfg_base, bank: Path, src: dict) -> dict:
    eid = src["task_id"]
    seed = int(src["seed"])
    npz = dict(np.load(bank / f"{eid}.npz", allow_pickle=False))
    se2_line = np.asarray(npz["se2"], dtype=np.float64)
    pos0 = torch.as_tensor(npz["pos0"], dtype=torch.float32)
    rot0 = torch.as_tensor(npz["rot0"], dtype=torch.float32)
    rcfg = replace(
        rcfg_base,
        se2_line=se2_line,
        lambda_rg=0.125,
        lambda_sw=0.125,
    )
    c0 = fit_initial_spline(se2_line, rcfg.n_ctrl, degree=rcfg.degree)
    ctrl0 = np.asarray(c0, dtype=np.float64)
    interior = np.zeros(rcfg.n_ctrl, dtype=bool)
    interior[1:-1] = True
    mode_index = env["mode_index"]
    tau0 = resample_once(ctrl0, **rcfg.resample_kwargs, degree=rcfg.degree)
    assert_se2_in_ebm_domain(tau0.se2, name="tau0")
    h0, _j025, _ = _verify_dual_lambda(
        env["robot"], env["obj"], env["grasp_by_id"], env["grasp_ids"],
        tau0.se2, pos0, rot0, mode_index, rcfg,
    )
    pool = [{
        "candidate_id": "tau0",
        "c_star": float(h0.c_star),
        "j_shgdp": float(h0.j_shgdp),
        "hard_pass": bool(h0.hard_pass),
    }]
    budget = _budget(src)
    n_hard = 0
    hard_s = 0.0
    if not (bool(h0.hard_pass) and float(h0.c_star) == 0.0):
        rng = np.random.default_rng(seed)
        n_int = int(interior.sum())
        scale = np.array([rcfg.opt_scale_xy, rcfg.opt_scale_xy, rcfg.opt_scale_theta])
        while hard_s < budget:
            u = rng.normal(0.0, float(rcfg.init_perturb_std), size=(n_int, 3))
            ctrl = ctrl0.copy()
            ctrl[interior] = ctrl0[interior] + u * scale
            ctrl = project_control_xy(ctrl, free_mask=interior, bounds=EBM_HARD_BOUNDS)
            se2 = resample_once(ctrl, **rcfg.resample_kwargs, degree=rcfg.degree).se2
            assert_se2_in_ebm_domain(se2, name="random_hgdp_se2")
            t1 = time.perf_counter()
            h, _j, _ = _verify_dual_lambda(
                env["robot"], env["obj"], env["grasp_by_id"], env["grasp_ids"],
                se2, pos0, rot0, mode_index, rcfg,
            )
            hard_s += time.perf_counter() - t1
            n_hard += 1
            pool.append({
                "candidate_id": f"r{n_hard}",
                "c_star": float(h.c_star),
                "j_shgdp": float(h.j_shgdp),
                "hard_pass": bool(h.hard_pass),
            })
    sel = _select_j_shgdp(pool)
    if sel is None:
        final_c, final_j, final_pass, selected = float("inf"), float("inf"), False, None
    else:
        final_c = float(sel["c_star"])
        final_j = float(sel["j_shgdp"])
        final_pass = bool(sel["hard_pass"])
        selected = sel["candidate_id"]
    c0_star = float(h0.c_star)
    return {
        "object_id": env["object_id"],
        "kind": src["kind"],
        "split": src["split"],
        "task_id": eid,
        "method": "random_hgdp",
        "seed": seed,
        "budget_s": budget,
        "hard_runtime_s": hard_s,
        "n_hard": n_hard,
        "initial_c_star": c0_star,
        "initial_hard_pass": bool(h0.hard_pass),
        "final_c_star": final_c,
        "final_j_shgdp": final_j,
        "final_hard_pass": final_pass,
        "selected_id": selected,
        "zero_release": bool(final_pass and final_c == 0.0),
        "reduced": bool(
            np.isfinite(c0_star) and np.isfinite(final_c) and final_c < c0_star
        ),
    }


def _result_dir(object_id: str, campaign: str, n_hard: int | None) -> Path:
    name = f"RAL_random_hgdp_{campaign}" if n_hard is None else f"RAL_random_hgdp_{campaign}_n{n_hard}"
    return RAL_V2_ROOT / object_id / "results" / name


def _sample_se2(ctrl0, interior, rcfg, rng):
    n_int = int(interior.sum())
    scale = np.array([rcfg.opt_scale_xy, rcfg.opt_scale_xy, rcfg.opt_scale_theta])
    u = rng.normal(0.0, float(rcfg.init_perturb_std), size=(n_int, 3))
    ctrl = ctrl0.copy()
    ctrl[interior] = ctrl0[interior] + u * scale
    ctrl = project_control_xy(ctrl, free_mask=interior, bounds=EBM_HARD_BOUNDS)
    se2 = resample_once(ctrl, **rcfg.resample_kwargs, degree=rcfg.degree).se2
    assert_se2_in_ebm_domain(se2, name="random_hgdp_se2")
    return se2


def _finish(object_id, src, seed, c0_star, h0_pass, checked, hard_s, n_hard) -> dict:
    sel = _select_j_shgdp(checked)
    if sel is None:
        final_c, final_j, final_pass, selected = float("inf"), float("inf"), False, None
    else:
        final_c = float(sel["c_star"])
        final_j = float(sel["j_shgdp"])
        final_pass = bool(sel["hard_pass"])
        selected = sel["candidate_id"]
    return {
        "object_id": object_id,
        "kind": src["kind"],
        "split": src["split"],
        "task_id": src["task_id"],
        "method": "random_hgdp",
        "seed": seed,
        "budget_s": n_hard,
        "hard_runtime_s": hard_s,
        "n_hard": n_hard,
        "initial_c_star": c0_star,
        "initial_hard_pass": h0_pass,
        "final_c_star": final_c,
        "final_j_shgdp": final_j,
        "final_hard_pass": final_pass,
        "selected_id": selected,
        "zero_release": bool(final_pass and final_c == 0.0),
        "reduced": bool(
            np.isfinite(c0_star) and np.isfinite(final_c) and final_c < c0_star
        ),
    }


def _check_row(row: dict) -> dict:
    return {
        "candidate_id": row["candidate_id"],
        "c_star": float(row["c_star"]),
        "j_shgdp": float(row["j_shgdp"]),
        "hard_pass": bool(row["hard_pass"]),
    }


def _one_trial_n(object_id, rcfg_base, bank: Path, src: dict, pool, n_fixed: int) -> dict:
    eid = src["task_id"]
    seed = int(src["seed"])
    npz = dict(np.load(bank / f"{eid}.npz", allow_pickle=False))
    se2_line = np.asarray(npz["se2"], dtype=np.float64)
    pos0 = np.asarray(npz["pos0"], dtype=np.float32)
    rot0 = np.asarray(npz["rot0"], dtype=np.float32)
    rcfg = replace(
        rcfg_base,
        se2_line=se2_line,
        lambda_rg=0.125,
        lambda_sw=0.125,
    )
    c0 = fit_initial_spline(se2_line, rcfg.n_ctrl, degree=rcfg.degree)
    ctrl0 = np.asarray(c0, dtype=np.float64)
    interior = np.zeros(rcfg.n_ctrl, dtype=bool)
    interior[1:-1] = True
    tau0 = resample_once(ctrl0, **rcfg.resample_kwargs, degree=rcfg.degree)
    assert_se2_in_ebm_domain(tau0.se2, name="tau0")
    h0 = _check_row(pool.map([("tau0", tau0.se2)], pos0, rot0, rcfg)[0])
    checked = [h0]
    n_hard = 0
    t0 = time.perf_counter()
    if not (h0["hard_pass"] and float(h0["c_star"]) == 0.0):
        rng = np.random.default_rng(seed)
        items = [(f"r{i + 1}", _sample_se2(ctrl0, interior, rcfg, rng)) for i in range(n_fixed)]
        checked.extend(_check_row(row) for row in pool.map(items, pos0, rot0, rcfg))
        n_hard = n_fixed
    return _finish(
        object_id, src, seed, float(h0["c_star"]), bool(h0["hard_pass"]),
        checked, time.perf_counter() - t0, n_hard,
    )


def _pending(object_id: str, campaign: str = CAMPAIGN, n_hard: int | None = None) -> list[dict]:
    dest = _result_dir(object_id, campaign, n_hard) / "trials.jsonl"
    done = _done(dest)
    jobs = []
    for kind in KINDS:
        for row in _esdp_rows(object_id, kind, campaign):
            row = dict(row)
            row["kind"] = kind
            key = (kind, row["task_id"], int(row["seed"]))
            if key not in done:
                jobs.append(row)
    return jobs


def run_object(
    object_id: str, *, max_tasks: int | None, only: tuple[str, str, int] | None = None,
    campaign: str = CAMPAIGN, n_hard: int | None = None, pool_workers: int = 8,
) -> int:
    ensure_pythonpath()
    out = _result_dir(object_id, campaign, n_hard)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "trials.jsonl"
    jobs = _pending(object_id, campaign, n_hard)
    if only is not None:
        kind, task_id, seed = only
        jobs = [
            r for r in jobs
            if r["kind"] == kind and r["task_id"] == task_id and int(r["seed"]) == seed
        ]
    if not jobs:
        print(f"{object_id} done", flush=True)
        return 0
    if max_tasks is not None:
        jobs = jobs[: int(max_tasks)]
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    cfg = load_config(str(cfg_path), data_mode="full")
    if abs(float(cfg.proposal.init_scale) - 0.5) > 1e-12:
        raise RuntimeError(f"init_scale must be 0.5, got {cfg.proposal.init_scale}")
    rcfg_base = make_repair_config(cfg)
    rcfg_base = replace(
        rcfg_base,
        stretch_max=_load_s_max(object_id, None),
        object_radius=float(get_object(object_id).object_radius),
        reject_self_intersection=False,
        init_perturb_std=float(cfg.proposal.init_scale),
    )
    bank = RAL_V2_ROOT / object_id / STRAIGHT_BANK_DIRNAME
    print(f"{object_id} pending {len(jobs)} n_hard={n_hard}", flush=True)
    if n_hard is not None:
        from new_experiment.ral_v2.anytime_pool import AnytimePool
        # Each graph verification retains about 20MB in the worker.
        # Recycle the pool before that becomes several GB.
        recycle_every = 4
        pool = AnytimePool(object_id, "G20", pool_workers)
        for i, src in enumerate(jobs):
            if i > 0 and i % recycle_every == 0:
                pool.close()
                pool = AnytimePool(object_id, "G20", pool_workers)
            row = _one_trial_n(object_id, rcfg_base, bank, src, pool, n_hard)
            append_jsonl(dest, [row])
            print(
                f"[{i + 1}/{len(jobs)}] {row['kind']} {row['task_id'][:8]} "
                f"seed={row['seed']} n={row['n_hard']} "
                f"C* {row['initial_c_star']}->{row['final_c_star']} "
                f"t={row['hard_runtime_s']:.1f}s",
                flush=True,
            )
        pool.close()
        return 2 if max_tasks is not None else 0
    gman = load_grasp_manifest(object_id)
    subset = list(gman["G20_indices"])
    robot, obj, grasp_all, _, _, _ = _load_robot_and_object(object_id)
    env = {
        "object_id": object_id,
        "robot": robot,
        "obj": obj,
        "grasp_by_id": {i: grasp_all[g] for i, g in enumerate(subset)},
        "grasp_ids": list(range(len(subset))),
        "mode_index": ModeIndex(num_grasps=len(subset), num_families=8),
    }
    for i, src in enumerate(jobs):
        row = _one_trial(env, rcfg_base, bank, src)
        append_jsonl(dest, [row])
        print(
            f"[{i + 1}/{len(jobs)}] {row['kind']} {row['task_id'][:8]} "
            f"seed={row['seed']} n={row['n_hard']} "
            f"C* {row['initial_c_star']}->{row['final_c_star']} "
            f"t={row['hard_runtime_s']:.1f}/{row['budget_s']:.1f}s",
            flush=True,
        )
    return 2 if max_tasks is not None else 0


def _esdp_ready(object_id: str, campaign: str = CAMPAIGN) -> bool:
    cohorts = json.loads((RAL_V2_ROOT / object_id / "paired_cohorts.json").read_text())
    need = {
        (kind, eid, int(seed))
        for kind in KINDS
        for eid in cohorts[f"{kind}_test"]
        for seed in cohorts["optimizer_seeds"]
    }
    have = {
        (kind, row["task_id"], int(row["seed"]))
        for kind in KINDS
        for row in _esdp_rows(object_id, kind, campaign)
    }
    return need <= have


def _run_workers(object_id: str, n: int, campaign: str = CAMPAIGN) -> int:
    pending = _pending(object_id, campaign)
    if not pending:
        if _esdp_ready(object_id, campaign):
            print(f"{object_id} done", flush=True)
            return 0
        print(f"{object_id} waiting for cma_j_esdp", flush=True)
        return 75
    batch = pending[:n]
    procs = [
        subprocess.Popen([
            sys.executable, "-m", "new_experiment.ral_v2.run_random_hgdp_budget",
            "--object-id", object_id,
            "--campaign", campaign,
            "--only", row["kind"], row["task_id"], str(int(row["seed"])),
        ])
        for row in batch
    ]
    rc = 0
    for proc in procs:
        got = proc.wait()
        if got not in (0, 2):
            rc = got
    if rc:
        return rc
    if _pending(object_id, campaign):
        return 2
    if _esdp_ready(object_id, campaign):
        print(f"{object_id} done", flush=True)
        return 0
    print(f"{object_id} waiting for cma_j_esdp", flush=True)
    return 75


def _campaign_for(object_id: str, campaign: str) -> str:
    if object_id == "big_box" and campaign == CAMPAIGN:
        return "paired_flat_v1_famgap"
    return campaign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default=None)
    ap.add_argument("--objects", nargs="*", default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pool-workers", type=int, default=8)
    ap.add_argument("--n-hard", type=int, default=None)
    ap.add_argument("--campaign", default=CAMPAIGN)
    ap.add_argument("--only", nargs=3, default=None)
    args = ap.parse_args()
    only = None if args.only is None else (args.only[0], args.only[1], int(args.only[2]))
    objects = args.objects or ([args.object_id] if args.object_id else [])
    if not objects:
        raise SystemExit("need --object-id or --objects")
    if len(objects) == 1 and args.n_hard is None and args.workers > 1 and only is None:
        raise SystemExit(_run_workers(objects[0], args.workers, _campaign_for(objects[0], args.campaign)))
    rc = 0
    for object_id in objects:
        got = run_object(
            object_id, max_tasks=args.max_tasks, only=only,
            campaign=_campaign_for(object_id, args.campaign),
            n_hard=args.n_hard, pool_workers=args.pool_workers,
        )
        if got not in (0, 2):
            rc = got
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
