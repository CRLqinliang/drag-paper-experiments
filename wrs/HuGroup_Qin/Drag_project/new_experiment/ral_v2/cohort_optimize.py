"""Shared straight-bank cohort runner for RAL E03/E04 / s_max calibration."""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.bspline import (
    fit_initial_spline,
    path_self_intersects_xy,
    xy_length_turn_numpy,
)
from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features
from new_experiment.core.repair_v2 import repair_trajectory_v2
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.stretch import stretch_ratio


def _load_s_max(object_id: str, override: float | None) -> float:
    if override is not None:
        return float(override)
    p = RAL_V2_ROOT / object_id / "s_max.json"
    return float(json.loads(p.read_text())["s_max"])


def _row_from_output(out, *, se2_line, object_radius, method: str, seed: int, eid: str, s_max: float):
    init = out.initial_result
    sel = out.selection.selected
    final_se2 = out.selected_se2 if out.selected_se2 is not None else out.initial_se2
    stretch = float(stretch_ratio(np.asarray(final_se2, dtype=np.float64), se2_line, object_radius))
    xy_length, cumulative_turn = xy_length_turn_numpy(final_se2)
    recovery = bool(sel is not None and sel.hard_pass and not out.initial_hard_pass)
    retention = bool(sel is not None and sel.hard_pass and out.initial_hard_pass)
    hard_ok = bool(sel is not None and sel.hard_pass)
    zero_release = bool(sel is not None and sel.is_zero_release)
    c0 = float(init.c_star) if init.c_star is not None else float("inf")
    c1 = float(sel.c_star) if sel is not None else float("inf")
    j0 = float(init.j_shgdp) if init.j_shgdp is not None else float("inf")
    j1 = float(sel.j_shgdp) if sel is not None else float("inf")
    return {
        "endpoint_id": eid,
        "method": method,
        "seed": int(seed),
        "s_max": float(s_max),
        "initial_hard_pass": bool(out.initial_hard_pass),
        "hard_pass": hard_ok,
        "recovery": recovery,
        "retention": retention,
        "zero_release": zero_release,
        "stretch": stretch,
        "xy_length": float(xy_length),
        "cumulative_turn": float(cumulative_turn),
        "self_intersects_xy": bool(path_self_intersects_xy(final_se2)),
        "c_star_init": c0,
        "c_star_final": c1,
        "j_shgdp_init": j0,
        "j_shgdp_final": j1,
        "failure_reason": out.selection.failure_reason,
        "n_proposals_kept": len(out.proposal_results),
        "n_topk": len(out.topk_results),
    }


def run_cohort(
    object_id: str,
    *,
    cohort_keys: tuple[str, ...],
    preference: str,
    methods: tuple[str, ...] = ("proposed",),
    config_path: Path | None = None,
    out_dir: Path,
    s_max: float | None = None,
    max_tasks: int | None = None,
    n_seeds: int | None = None,
    n_ctrl: int | None = None,
    data_mode: str = "full",
) -> Path:
    cfg_path = config_path or (
        Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    )
    cfg = load_config(str(cfg_path), data_mode=data_mode)
    s_max_v = _load_s_max(object_id, s_max)
    seeds = list(cfg.proposal.seeds)
    if n_seeds is not None:
        seeds = seeds[: int(n_seeds)]

    cohorts = json.loads((RAL_V2_ROOT / object_id / "cohorts.json").read_text())
    task_ids = []
    for k in cohort_keys:
        task_ids.extend(cohorts.get(k) or [])
    if max_tasks is not None:
        task_ids = task_ids[: int(max_tasks)]

    spec = get_object(object_id)
    manifest = load_grasp_manifest(object_id)
    subset = list(manifest[f"{cfg.grasp_subset}_indices"])
    K = len(subset)
    bank = RAL_V2_ROOT / object_id / "straight_bank"

    robot, obj_cmodel, grasp_by_id_all, _, _, _ = _load_robot_and_object(object_id)
    grasp_by_id = {i: grasp_by_id_all[g] for i, g in enumerate(subset)}
    grasp_ids = list(range(K))
    fa_rt, h_e, t_e = load_calibrated_runtime(cfg.paths.family_aware_checkpoint, torch.device(cfg.device))
    grasp_feat = torch.as_tensor(load_grasp_features(str(spec.grasp_fps40_path)), dtype=torch.float32)
    grasp_feat_sub = grasp_feat[subset]

    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    done = set()
    if rows_path.is_file():
        for line in rows_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["endpoint_id"], r["method"], int(r["seed"]), float(r["s_max"])))

    base = make_repair_config(cfg)
    if n_ctrl is not None:
        base = replace(base, n_ctrl=int(n_ctrl))
    n_ctrl_req = int(base.n_ctrl)
    for ti, eid in enumerate(task_ids):
        npz = dict(np.load(bank / f"{eid}.npz", allow_pickle=False))
        se2 = np.asarray(npz["se2"], dtype=np.float64)
        c0 = fit_initial_spline(se2, n_ctrl_req, degree=int(base.degree))
        n_ctrl_eff = int(c0.shape[0])
        if n_ctrl_eff != n_ctrl_req:
            raise ValueError(
                f"{eid}: requested n_ctrl={n_ctrl_req} but fitted {n_ctrl_eff} "
                f"(waypoints={se2.shape[0]})"
            )
        pos0 = torch.as_tensor(npz["pos0"], dtype=torch.float32)
        rot0 = torch.as_tensor(npz["rot0"], dtype=torch.float32)
        for method in methods:
            for seed in seeds:
                key = (eid, method, int(seed), float(s_max_v))
                if key in done:
                    continue
                t0 = time.perf_counter()
                if method == "initial":
                    rcfg = replace(
                        base,
                        S=1, K=1, opt_steps=0, init_perturb_std=0.0, noise_std=0.0,
                        stretch_max=float(s_max_v), se2_line=se2, seed_offset=int(seed) * 1000,
                    )
                elif method == "random":
                    rcfg = replace(
                        base,
                        S=int(cfg.proposal.cma_budget),
                        opt_steps=0, lr=0.0, noise_std=0.0,
                        stretch_max=float(s_max_v), se2_line=se2, seed_offset=int(seed) * 1000,
                    )
                elif method == "proposed":
                    rcfg = replace(
                        base,
                        stretch_max=float(s_max_v), se2_line=se2, seed_offset=int(seed) * 1000,
                    )
                else:
                    raise ValueError(f"unknown method {method}")
                out = repair_trajectory_v2(
                    robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0,
                    fa_rt, grasp_feat_sub, h_e, t_e, preference, rcfg,
                )
                row = _row_from_output(
                    out, se2_line=se2, object_radius=float(spec.object_radius),
                    method=method, seed=seed, eid=eid, s_max=s_max_v,
                )
                row["runtime_s"] = float(time.perf_counter() - t0)
                row["preference"] = preference
                row["K"] = K
                row["n_ctrl"] = n_ctrl_req
                row["n_ctrl_eff"] = n_ctrl_eff
                row["n_waypoints_init"] = int(se2.shape[0])
                with rows_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
                print(
                    f"[{ti+1}/{len(task_ids)}] {eid[:8]} n_ctrl={n_ctrl_req} {method} "
                    f"seed={seed} ok={row['hard_pass']} zr={row['zero_release']} "
                    f"s={row['stretch']:.3f}",
                    flush=True,
                )
    return rows_path


def summarize_rows(rows_path: Path) -> dict:
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
    by_m: dict[str, list] = {}
    for r in rows:
        by_m.setdefault(r["method"], []).append(r)

    def _agg(rs):
        n = len(rs)
        if n == 0:
            return {}
        return {
            "n": n,
            "hard_pass_rate": float(sum(bool(r["hard_pass"]) for r in rs) / n),
            "recovery_rate": float(sum(bool(r["recovery"]) for r in rs) / n),
            "retention_rate": float(sum(bool(r["retention"]) for r in rs) / n),
            "zero_release_rate": float(sum(bool(r["zero_release"]) for r in rs) / n),
            "mean_stretch_success": float(np.mean([
                r["stretch"] for r in rs if r["hard_pass"]
            ])) if any(r["hard_pass"] for r in rs) else float("nan"),
            "mean_runtime_s": float(np.mean([r["runtime_s"] for r in rs])),
        }

    return {"n_rows": len(rows), "by_method": {m: _agg(rs) for m, rs in by_m.items()}}
