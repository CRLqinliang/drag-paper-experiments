"""Broad multi-scale control-space coverage diagnostic for failed E03 tasks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.results_io import write_json
from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    project_control_xy,
    se2_in_bounds,
)
from new_experiment.core.bspline import path_self_intersects_xy, resample_once
from new_experiment.core.mode_index import action_matrix
from new_experiment.core.repair_v2 import _verify_se2
from new_experiment.experiments.cal_joint.e04_pareto_lib import ctrl_fingerprint
from new_experiment.ral_v2.diagnose_soft_cma_search import _env, _task_env
from new_experiment.ral_v2.refinement_run import (
    _prepare_task,
    _score_m0_ctrl,
)
from new_experiment.ral_v2.stretch import stretch_ratio


SIGMAS = (0.5, 1.0, 1.5, 2.0, 3.0)


def run_task(
    object_id: str,
    task_id: str,
    *,
    n_per_shell: int = 200,
    hard_per_shell: int = 8,
    seed: int = 0,
) -> Path:
    base = _env(object_id)
    env = _task_env(base, object_id, task_id)
    prepared = _prepare_task(
        env, base["cfg"], "cma_j_esdp", env["se2_line"],
        base["s_max"], base["scales_sum"],
    )
    rcfg = prepared["rcfg"]
    ctrl0 = prepared["ctrl0"]
    ctrl0_np = ctrl0.numpy()
    interior_mask = prepared["interior_mask"]
    mode_index = prepared["mode_index"]
    cost_fn = prepared["cost_fn"]
    weights = prepared["weights"]
    n_int = int(interior_mask.sum())
    dim = 3 * n_int
    scale = np.array(
        [rcfg.opt_scale_xy, rcfg.opt_scale_xy, rcfg.opt_scale_theta],
        dtype=np.float64,
    )
    A = action_matrix(mode_index, rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
    sobol = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed)
    rng = np.random.default_rng(seed)
    shells = []

    for sigma in SIGMAS:
        raw = 2.0 * sobol.draw(n_per_shell).double().numpy() - 1.0
        raw /= np.sqrt(np.mean(raw * raw, axis=1, keepdims=True))
        candidates = []
        seen = set()
        with torch.no_grad():
            for index, direction in enumerate(raw):
                delta_scaled = float(sigma) * direction.reshape(n_int, 3)
                ctrl = ctrl0_np.copy()
                ctrl[interior_mask] += delta_scaled * scale
                ctrl = project_control_xy(
                    ctrl, free_mask=interior_mask, bounds=EBM_HARD_BOUNDS,
                )
                fingerprint = ctrl_fingerprint(ctrl)
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                resampled = resample_once(
                    ctrl, **rcfg.resample_kwargs, degree=rcfg.degree,
                )
                se2 = np.asarray(resampled.se2, dtype=np.float64)
                stretch = float(
                    stretch_ratio(se2, env["se2_line"], float(rcfg.object_radius))
                )
                eligible = (
                    se2_in_bounds(se2)
                    and stretch <= float(rcfg.stretch_max) + 1e-12
                    and not path_self_intersects_xy(se2)
                )
                if not eligible:
                    continue
                m0, _, terms, scored = _score_m0_ctrl(
                    ctrl, ctrl0, cost_fn, A, weights, rcfg,
                    interior_mask, mode_index,
                )
                actual = (
                    (ctrl[interior_mask] - ctrl0_np[interior_mask]) / scale
                )
                candidates.append({
                    "index": index,
                    "fingerprint": fingerprint,
                    "ctrl": ctrl,
                    "se2": np.asarray(scored.se2, dtype=np.float64),
                    "sigma": float(sigma),
                    "rms_radius": float(np.sqrt(np.mean(actual * actual))),
                    "m0": float(m0),
                    "j_esdp": float(terms.j_pr),
                    "stretch": stretch,
                    "sources": set(),
                })

        selected: dict[str, dict] = {}

        def add(items, source):
            for candidate in items:
                selected[candidate["fingerprint"]] = candidate
                candidate["sources"].add(source)

        add(sorted(candidates, key=lambda x: (x["m0"], x["index"]))[:4], "m0")
        add(
            sorted(candidates, key=lambda x: (x["j_esdp"], x["index"]))[:2],
            "j_esdp",
        )
        remaining = [
            candidate for candidate in candidates
            if candidate["fingerprint"] not in selected
        ]
        rng.shuffle(remaining)
        add(remaining[: max(0, hard_per_shell - len(selected))], "random")
        chosen = list(selected.values())[:hard_per_shell]

        verified = []
        for candidate in chosen:
            hard = _verify_se2(
                env["robot"], env["obj_cmodel"], env["grasp_by_id"],
                env["grasp_ids"], candidate["se2"], env["pos0"], env["rot0"],
                mode_index, rcfg, check_mode="full_diagnostic",
            )
            verified.append({
                "index": candidate["index"],
                "sources": sorted(candidate["sources"]),
                "sigma": candidate["sigma"],
                "rms_radius": candidate["rms_radius"],
                "m0": candidate["m0"],
                "j_esdp": candidate["j_esdp"],
                "stretch": candidate["stretch"],
                "c_star": float(hard.c_star),
                "j_shgdp": float(hard.j_shgdp),
                "hard_pass": bool(hard.hard_pass),
                "ctrl": candidate["ctrl"].tolist(),
            })
        shells.append({
            "sigma": float(sigma),
            "n_drawn": int(n_per_shell),
            "n_eligible": len(candidates),
            "n_verified": len(verified),
            "n_c0": sum(
                v["hard_pass"] and v["c_star"] == 0.0 for v in verified
            ),
            "verified": verified,
        })
        print(
            f"{task_id[:8]} sigma={sigma:g} eligible={len(candidates)} "
            f"verified={len(verified)} C0={shells[-1]['n_c0']}",
            flush=True,
        )

    result = {
        "object_id": object_id,
        "task_id": task_id,
        "seed": seed,
        "sigmas": list(SIGMAS),
        "n_per_shell": n_per_shell,
        "hard_per_shell": hard_per_shell,
        "initial_c_star": float(prepared["h0"].c_star),
        "total_c0": sum(shell["n_c0"] for shell in shells),
        "shells": shells,
    }
    out = (
        Path("ral_v2") / object_id / "results/RAL_E03_matched_v3"
        / "analysis/broad_coverage_m0"
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{task_id}.json"
    write_json(path, result)
    print("wrote", path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--object-id", default="bottle")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--n-per-shell", type=int, default=200)
    parser.add_argument("--hard-per-shell", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_task(
        args.object_id, args.task_id,
        n_per_shell=args.n_per_shell,
        hard_per_shell=args.hard_per_shell,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
