"""Attach full40 HG-DP valid/drag masks to a straight endpoint bank."""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY

from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.repair_v2 import RepairConfig, verify_se2_with_inputs
from new_experiment.core.transition_prior import prior_lambdas
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.straight_bank import natural_cstar_bucket, slice_mode_masks

ensure_pythonpath()


def _load_robot_and_object(object_id: str):
    import wrs.basis.robot_math as rm
    import wrs.modeling.collision_model as mcm
    from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_drag_env_with_wall import nova2_gripper_v3
    from wrs.manipulation.placement.flatsurface import FSReferencePoses

    spec = get_object(object_id)
    robot = nova2_gripper_v3(enable_cc=True)
    robot.home_conf = np.array([0.32, 40.21, -82.64, -50.25, 89.32, -80.69]) * np.pi / 180
    robot.goto_home_conf()
    obj_cmodel = mcm.CollisionModel(initor=str(spec.mesh_path))
    obj_cmodel.alpha = 0.3
    fs = FSReferencePoses(obj_cmodel=obj_cmodel, gravity_ray_mode=spec.gravity_ray_mode)
    fs_poses = [
        (np.asarray(p, dtype=np.float64), np.asarray(r, dtype=np.float64))
        for p, r in fs._poses
    ]
    from new_experiment.ral_v2.grasp_io import grasp_by_id as _by_id, load_master_grasps
    grasps = load_master_grasps(object_id, 40)
    grasp_by_id = _by_id(grasps)
    grasp_ids = list(range(len(grasps)))
    return robot, obj_cmodel, grasp_by_id, grasp_ids, fs_poses, rm


def _pos0_rot0_for_start(start_se2, stable_pos, stable_rot, rm):
    """Real 3D pose at trajectory start: xy/yaw from SE2, z/base rot from chosen FS face."""
    s = np.asarray(start_se2, dtype=np.float64).reshape(3)
    pos0 = np.asarray(stable_pos, dtype=np.float64).copy()
    pos0[0], pos0[1] = s[0], s[1]
    rot0 = rm.rotmat_from_euler(0, 0, float(s[2])) @ np.asarray(stable_rot, dtype=np.float64)
    return pos0, rot0


def annotate_bank(bank_dir: Path, object_id: str, *, max_endpoints: int | None = None) -> Path:
    bank_dir = Path(bank_dir)
    manifest = load_grasp_manifest(object_id)
    endpoints = json.loads((bank_dir / "endpoints.json").read_text(encoding="utf-8"))
    if max_endpoints is not None:
        endpoints = endpoints[: int(max_endpoints)]

    robot, obj_cmodel, grasp_by_id, grasp_ids, fs_poses, rm = _load_robot_and_object(object_id)
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    lam_rg, lam_sw = prior_lambdas(0.25)
    cfg = RepairConfig(
        weights=__import__("new_experiment.core.proposal", fromlist=["ProposalWeights"]).ProposalWeights(
            lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0,
        ),
        mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        tau_joint=float(np.deg2rad(17.2)), family_joints=(0, 2, 4),
    )
    A_fn = lambda mu_rg, mu_sw: action_matrix(mode_index, mu_rg, mu_sw, dtype=torch.float64)

    counters = {"endpoint_invalid": 0, "cstar_0": 0, "cstar_finite_pos": 0, "cstar_inf": 0}
    rows = []
    for ep in endpoints:
        eid = ep["endpoint_id"]
        npz_path = bank_dir / f"{eid}.npz"
        blob = dict(np.load(npz_path, allow_pickle=False))
        def _subset_scores(valid_arr, drag_arr):
            out = {}
            for subset, idxs in (
                ("G10", manifest["G10_indices"]),
                ("G20", manifest["G20_indices"]),
                ("G40", manifest["G40_indices"]),
            ):
                v_s, d_s = slice_mode_masks(valid_arr, drag_arr, manifest["master_indices"], idxs)
                mi = ModeIndex(num_grasps=len(idxs), num_families=8)
                hs = hgdp_verify(
                    torch.as_tensor(v_s), torch.as_tensor(d_s), mi,
                    lambda mu_rg, mu_sw: action_matrix(mi, mu_rg, mu_sw, dtype=torch.float64),
                    mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
                )
                out[subset] = {
                    "c_star": float(hs.c_star) if hs.c_star is not None else float("inf"),
                    "j_shgdp": float(hs.j_shgdp) if hs.j_shgdp is not None else float("inf"),
                    "hard_pass": bool(hs.hard_pass),
                    "n_rg_star": None if hs.n_rg_star is None else int(hs.n_rg_star),
                    "n_sw_star": None if hs.n_sw_star is None else int(hs.n_sw_star),
                }
            return out

        if ("valid" in blob and "drag_valid" in blob
                and str(np.asarray(blob.get("branch_convention", "")).item()) == BRANCH_CONVENTION):
            valid = np.asarray(blob["valid"], dtype=bool)
            drag = np.asarray(blob["drag_valid"], dtype=bool)
            c_star = float(np.asarray(blob["c_star"])) if "c_star" in blob else float(ep.get("c_star", "inf"))
            endpoint_valid = bool(np.asarray(blob["endpoint_valid"])) if "endpoint_valid" in blob else bool(ep.get("endpoint_valid", False))
            hard_pass = bool(np.asarray(blob["hard_pass"])) if "hard_pass" in blob else bool(ep.get("hard_pass", False))
            j_shgdp = float(np.asarray(blob["j_shgdp"])) if "j_shgdp" in blob else float(ep.get("j_shgdp", "inf"))
            bucket = ep.get("natural_cstar_bucket") or natural_cstar_bucket(c_star, endpoint_valid)
            subset_scores = ep.get("subset_scores") or _subset_scores(valid, drag)
            ep.update({
                "masks_attached": True, "endpoint_valid": endpoint_valid, "c_star": c_star,
                "j_shgdp": j_shgdp, "hard_pass": hard_pass, "natural_cstar_bucket": bucket,
                "subset_scores": subset_scores,
                "runtime_s": float(np.asarray(blob["runtime_s"])) if "runtime_s" in blob else ep.get("runtime_s"),
            })
            counters[bucket] = counters.get(bucket, 0) + 1
            rows.append(ep)
            continue
        se2 = np.asarray(blob["se2"], dtype=np.float64)
        start = np.asarray(blob["start"], dtype=np.float64)
        stable_idx = int(ep.get("stable_idx", 0))
        if stable_idx < 0 or stable_idx >= len(fs_poses):
            raise IndexError(f"{eid}: stable_idx={stable_idx} not in [0,{len(fs_poses)})")
        stable_pos, stable_rot = fs_poses[stable_idx]
        pos0_np, rot0_np = _pos0_rot0_for_start(start, stable_pos, stable_rot, rm)
        pos0 = torch.as_tensor(pos0_np, dtype=torch.float32)
        rot0 = torch.as_tensor(rot0_np, dtype=torch.float32)
        t0 = time.perf_counter()
        hres, inputs = verify_se2_with_inputs(
            robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0, mode_index, cfg,
        )
        runtime = time.perf_counter() - t0
        valid = inputs.valid.detach().cpu().numpy().astype(bool)
        drag = inputs.drag_valid.detach().cpu().numpy().astype(bool)
        c_star = float(hres.c_star) if hres.c_star is not None else float("inf")
        endpoint_valid = bool(np.any(valid[0]) and np.any(valid[-1]))
        bucket = natural_cstar_bucket(c_star, endpoint_valid)
        counters[bucket] = counters.get(bucket, 0) + 1
        subset_scores = _subset_scores(valid, drag)

        np.savez(
            npz_path,
            branch_convention=np.array(BRANCH_CONVENTION),
            branch_policy=np.array(BRANCH_POLICY),
            se2=se2,
            start=start,
            goal=np.asarray(blob["goal"], dtype=np.float64),
            endpoint_id=eid,
            straight_length=float(blob["straight_length"]) if "straight_length" in blob else float("nan"),
            n_waypoints=int(blob["n_waypoints"]) if "n_waypoints" in blob else int(se2.shape[0]),
            valid=valid,
            drag_valid=drag,
            pos0=pos0_np,
            rot0=rot0_np,
            c_star=np.asarray(c_star, dtype=np.float64),
            j_shgdp=np.asarray(float(hres.j_shgdp) if hres.j_shgdp is not None else np.inf),
            hard_pass=np.asarray(bool(hres.hard_pass)),
            endpoint_valid=np.asarray(endpoint_valid),
            stable_idx=np.asarray(stable_idx, dtype=np.int32),
            runtime_s=np.asarray(runtime, dtype=np.float64),
        )
        ep["masks_attached"] = True
        ep["stable_idx"] = stable_idx
        ep["endpoint_valid"] = endpoint_valid
        ep["c_star"] = c_star
        ep["j_shgdp"] = float(hres.j_shgdp) if hres.j_shgdp is not None else float("inf")
        ep["hard_pass"] = bool(hres.hard_pass)
        ep["natural_cstar_bucket"] = bucket
        ep["subset_scores"] = subset_scores
        ep["runtime_s"] = runtime
        rows.append(ep)
        print(
            f"[{len(rows)}/{len(endpoints)}] {eid} fs={stable_idx} bucket={bucket} C*={c_star} t={runtime:.2f}s",
            flush=True,
        )
        if len(rows) % 10 == 0:
            (bank_dir / "endpoints.json").write_text(json.dumps(endpoints, indent=2, sort_keys=True) + "\n")

    (bank_dir / "endpoints.json").write_text(json.dumps(endpoints, indent=2, sort_keys=True) + "\n")
    dist = {
        "object_id": object_id,
        "status": "computed",
        "n_endpoints": len(endpoints),
        "counters": counters,
        "hard_config_hash": stable_hash({
            "tau_joint_deg": 17.2, "lambda_eval": 0.25, "num_grasps": 40, "num_families": 8,
        }),
    }
    (bank_dir / "natural_cstar_distribution.json").write_text(json.dumps(dist, indent=2, sort_keys=True) + "\n")
    meta_path = bank_dir / "bank_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta.update({"masks_status": "attached_full40", "natural_distribution": dist})
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n")
    return meta_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--bank-dir", required=True)
    ap.add_argument("--max-endpoints", type=int, default=None)
    args = ap.parse_args()
    print("wrote", annotate_bank(Path(args.bank_dir), args.object_id, max_endpoints=args.max_endpoints))


if __name__ == "__main__":
    main()
