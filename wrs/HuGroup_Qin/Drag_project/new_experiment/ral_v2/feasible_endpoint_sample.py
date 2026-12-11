"""Sample straight endpoints with feasible start AND goal under a frozen FS face."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import WORKSPACE_LHS, get_object
from new_experiment.ral_v2.straight_bank import build_straight_trajectory

ensure_pythonpath()


def _load_env(object_id: str):
    import wrs.basis.robot_math as rm
    import wrs.modeling.collision_model as mcm
    from new_experiment.ral_v2.objects import EXTRA_OBJECT_SPECS
    from wrs.manipulation.placement.flatsurface import FSReferencePoses
    if object_id in EXTRA_OBJECT_SPECS:
        from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_drag_env_with_wall import nova2_gripper_v3
    else:
        from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env_without_wall import nova2_gripper_v3
    from new_experiment.core.mode_index import ModeIndex
    from new_experiment.core.proposal import ProposalWeights
    from new_experiment.core.repair_v2 import RepairConfig, _build_hgdp_inputs_for_se2
    from new_experiment.core.transition_prior import prior_lambdas

    spec = get_object(object_id)
    robot = nova2_gripper_v3(enable_cc=True)
    if object_id in EXTRA_OBJECT_SPECS:
        robot.home_conf = np.array([-85.4140 + 180, 23.6925, -98.4057, -15.7708, 92.7166, 13.5423]) * np.pi / 180
        robot.goto_home_conf()
    else:
        init_jnv = np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043]) * np.pi / 180
        robot.goto_given_conf(jnt_values=init_jnv)
    obj = mcm.CollisionModel(initor=str(spec.mesh_path))
    obj.alpha = 0.3
    fs = FSReferencePoses(obj_cmodel=obj, gravity_ray_mode=spec.gravity_ray_mode)
    fs_poses = [(np.asarray(p, float), np.asarray(r, float)) for p, r in fs._poses]
    with open(spec.grasp_fps40_path, "rb") as f:
        grasps = list(pickle.load(f)._grasp_list)
    grasp_by_id = {i: grasps[i] for i in range(len(grasps))}
    grasp_ids = list(range(len(grasps)))
    mode = ModeIndex(len(grasp_ids), 8)
    lam_rg, lam_sw = prior_lambdas(0.25)
    cfg = RepairConfig(
        weights=ProposalWeights(1.0, 0.0, 0.0, 0.0),
        mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        tau_joint=float(np.deg2rad(17.2)), family_joints=(0, 2, 4),
    )
    return robot, obj, grasp_by_id, grasp_ids, fs_poses, rm, mode, cfg, _build_hgdp_inputs_for_se2, spec


def _pose_pair_feasible(
    robot, obj, grasp_by_id, grasp_ids, fs_poses, rm, mode, cfg, build_inputs,
    start, goal, stable_idx: int,
) -> bool:
    """True iff start and goal each have ≥1 valid grasp-family mode under FS face."""
    sp, sr = fs_poses[stable_idx]
    s = np.asarray(start, dtype=np.float64).reshape(3)
    g = np.asarray(goal, dtype=np.float64).reshape(3)
    pos0 = np.asarray(sp, dtype=np.float64).copy()
    pos0[0], pos0[1] = s[0], s[1]
    rot0 = rm.rotmat_from_euler(0, 0, float(s[2])) @ np.asarray(sr, dtype=np.float64)
    se2 = np.stack([s, g], axis=0)
    inputs = build_inputs(
        robot, obj, grasp_by_id, grasp_ids, se2,
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
        mode, cfg,
    )
    v = inputs.valid.detach().cpu().numpy()
    return bool(np.any(v[0]) and np.any(v[-1]))


def sample_feasible_endpoints(
    object_id: str,
    n: int,
    *,
    seed: int | None = None,
    lhs: dict | None = None,
    max_trials: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    robot, obj, grasp_by_id, grasp_ids, fs_poses, rm, mode, cfg, build_inputs, spec = _load_env(object_id)
    rng = np.random.default_rng(int(spec.seed if seed is None else seed))
    box = lhs or WORKSPACE_LHS
    xlo, xhi = box["x"]
    ylo, yhi = box["y"]
    tlo, thi = box["theta"]
    n_fs = len(fs_poses)
    trials_cap = int(max_trials) if max_trials is not None else max(50 * int(n), 5000)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    trials = 0
    while len(out) < int(n) and trials < trials_cap:
        trials += 1
        start = np.array([rng.uniform(xlo, xhi), rng.uniform(ylo, yhi), rng.uniform(tlo, thi)], dtype=np.float64)
        goal = np.array([rng.uniform(xlo, xhi), rng.uniform(ylo, yhi), rng.uniform(tlo, thi)], dtype=np.float64)
        stable_idx = int(rng.integers(0, n_fs))
        eid = stable_hash({
            "object_id": object_id,
            "stable_idx": stable_idx,
            "start": np.round(start, 6).tolist(),
            "goal": np.round(goal, 6).tolist(),
            "feasible_endpoints": True,
        })
        if eid in seen:
            continue
        ok = _pose_pair_feasible(
            robot, obj, grasp_by_id, grasp_ids, fs_poses, rm, mode, cfg, build_inputs,
            start, goal, stable_idx,
        )
        if not ok:
            continue
        seen.add(eid)
        out.append({
            "endpoint_id": eid,
            "object_id": object_id,
            "stable_idx": stable_idx,
            "start": start.tolist(),
            "goal": goal.tolist(),
            "index": len(out),
            "start_goal_feasible": True,
        })
        if len(out) % 20 == 0:
            print(f"{object_id}: accepted {len(out)}/{n} trials={trials}", flush=True)
    stats = {
        "object_id": object_id,
        "requested": int(n),
        "accepted": len(out),
        "trials": trials,
        "accept_rate": float(len(out) / trials) if trials else 0.0,
        "constraint": "start_and_goal_have_ge1_valid_mode_under_stable_idx",
    }
    if len(out) < int(n):
        raise RuntimeError(f"{object_id}: only accepted {len(out)}/{n} after {trials} trials")
    return out, stats


def write_feasible_bank(object_id: str, n: int, out_dir: Path, *, seed: int | None = None) -> Path:
    spec = get_object(object_id)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    endpoints, stats = sample_feasible_endpoints(object_id, n, seed=seed)
    records = []
    for ep in endpoints:
        traj = build_straight_trajectory(ep["start"], ep["goal"], object_radius=spec.object_radius)
        eid = ep["endpoint_id"]
        np.savez(
            out_dir / f"{eid}.npz",
            se2=traj["se2"],
            start=np.asarray(ep["start"], dtype=np.float64),
            goal=np.asarray(ep["goal"], dtype=np.float64),
            endpoint_id=eid,
            stable_idx=np.asarray(int(ep["stable_idx"]), dtype=np.int32),
            straight_length=traj["straight_length"],
            n_waypoints=traj["n_waypoints"],
            start_goal_feasible=np.asarray(True),
        )
        records.append({
            **ep,
            "straight_length": traj["straight_length"],
            "n_waypoints": traj["n_waypoints"],
            "se2_hash": traj["se2_hash"],
            "npz": f"{eid}.npz",
            "masks_attached": False,
            "start_goal_feasible": True,
        })
    (out_dir / "endpoints.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    (out_dir / "feasible_sample_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    meta = {
        "object_id": object_id,
        "n_endpoints": len(records),
        "seed": int(spec.seed if seed is None else seed),
        "constraint": "start_and_goal_feasible",
        "masks_status": "pending",
        "sample_stats": stats,
    }
    (out_dir / "bank_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print("wrote", out_dir, "n=", len(records), "accept_rate=", stats["accept_rate"])
    return out_dir / "bank_meta.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--n-endpoints", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    write_feasible_bank(args.object_id, args.n_endpoints, Path(args.out_dir), seed=args.seed)


if __name__ == "__main__":
    main()
