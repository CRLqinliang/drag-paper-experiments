"""Verify WRS per-waypoint IK is deterministic and neighbor-independent.

If both checks pass, recomputing IK for only the changed waypoints (and reusing
ql0 elsewhere) is result-preserving.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from experiment.lib.core.config import load_experiment_config
from experiment.lib.io.exp1_precomputed import load_any_cache
from experiment.pipelines.core.shared import (
    recompute_qlists_wrs_timed,
    trajectory_row_to_trajectory,
)
from experiment.pipelines.experiments.repair_common import _mesh_and_env, _resolve_pool
from experiment.hard_check.wrs_exp1 import init_wrs


def _eq_qlist(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
    if len(a) != len(b):
        return False
    for qa, qb in zip(a, b):
        if qa.shape != qb.shape:
            return False
        if qa.size and not np.array_equal(qa, qb):
            return False
    return True


def main() -> None:
    cfg_fp = "experiment/pipelines/pipeline_configs/core_exp.example.json"
    cache_fp = "experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl"
    n_traj = 3
    subset_idx = [3, 10, 20]

    cfg = load_experiment_config(cfg_fp)
    blob = load_any_cache(Path(cache_fp).expanduser().resolve())
    meta = dict(blob.get("meta") or {})
    trs = list(blob.get("trajectories") or [])[:n_traj]

    mesh, env = _mesh_and_env(cfg, meta)
    robot, obj_cmodel, grasp_collect, _r, _fs = init_wrs(mesh, str(cfg.grasp_pickle), env=env)
    num_grasps = len(grasp_collect._grasp_list)

    all_ok = True
    for tr in trs:
        tid = str(tr.get("trajectory_id"))
        tau = trajectory_row_to_trajectory(tr)
        pool = sorted(_resolve_pool(num_grasps, tr, None))
        gids = pool[:5]  # a few grasps is enough to check
        n = int(tau.pos.shape[0])
        wp = [i for i in subset_idx if i < n]

        full1, _ = recompute_qlists_wrs_timed(robot, obj_cmodel, grasp_collect, tau.pos, tau.rotmat, gids)
        full2, _ = recompute_qlists_wrs_timed(robot, obj_cmodel, grasp_collect, tau.pos, tau.rotmat, gids)
        sub, _ = recompute_qlists_wrs_timed(
            robot, obj_cmodel, grasp_collect, tau.pos[wp], tau.rotmat[wp], gids
        )

        det_ok = all(_eq_qlist(full1[g], full2[g]) for g in gids)
        indep_ok = all(
            _eq_qlist([full1[g][i] for i in wp], sub[g]) for g in gids
        )
        print(f"[{tid}] n_pos={n} grasps={gids} determinism={det_ok} neighbor_independent={indep_ok}")
        all_ok = all_ok and det_ok and indep_ok

    print("\nRESULT:", "PASS -> subset IK recompute is safe" if all_ok else "FAIL -> do NOT use subset IK")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
