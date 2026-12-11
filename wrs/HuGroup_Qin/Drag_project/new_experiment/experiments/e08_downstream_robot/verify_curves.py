"""Live-verify E08 curve candidates and attach G10/G20/G40 scores + skeletons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.results_io import write_json_atomic
from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
from new_experiment.core.cstar2_skeletons import enumerate_cstar2_skeletons
from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.repair_v2 import RepairConfig, verify_se2_with_inputs
from new_experiment.core.transition_prior import prior_lambdas
from new_experiment.paths import DRAG_PROJECT_ROOT, ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest, subset_indices
from new_experiment.ral_v2.straight_bank import slice_mode_masks


def main():
    ensure_pythonpath()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--object-id", default="bottle")
    ap.add_argument("--max-curves", type=int, default=2)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--split", default=None, help="optional e08_calibration|e08_test")
    ap.add_argument("--max-new-tasks", type=int, default=0)
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(DRAG_PROJECT_ROOT.parents[2]))
    sys.path.insert(0, str(DRAG_PROJECT_ROOT / "data_collection"))

    from new_experiment.experiments.e08_downstream_robot.run import _load_robot_env
    from new_experiment.ral_v2.attach_full40_masks import _pos0_rot0_for_start
    import wrs.basis.robot_math as rm
    import wrs.modeling.collision_model as mcm
    from wrs.manipulation.placement.flatsurface import FSReferencePoses
    from new_experiment.ral_v2.objects import get_object

    pool_dir = Path(args.pool)
    tasks_blob = json.loads((pool_dir / "tasks.json").read_text(encoding="utf-8"))
    tasks = tasks_blob["tasks"]
    for i, task in enumerate(tasks):
        checkpoint = pool_dir / "candidates" / f"{task['task_id']}.json"
        if checkpoint.is_file():
            tasks[i] = json.loads(checkpoint.read_text(encoding="utf-8"))
    if args.split:
        tasks = [t for t in tasks if t.get("split") == args.split]
    if args.max_tasks is not None:
        tasks = tasks[: int(args.max_tasks)]

    manifest = load_grasp_manifest(args.object_id)
    master = list(manifest["master_indices"])
    subsets = {n: subset_indices(manifest, n) for n in ("G10", "G20", "G40")}
    lam_rg, lam_sw = prior_lambdas(0.25)
    robot, planner, obj_cmodel, grasp_by_id, rm = _load_robot_env(args.object_id)
    grasp_ids = list(range(len(grasp_by_id)))
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    cfg = RepairConfig(
        weights=__import__("new_experiment.core.proposal", fromlist=["ProposalWeights"]).ProposalWeights(
            lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0,
        ),
        mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        tau_joint=float(np.deg2rad(17.2)), family_joints=(0, 2, 4),
    )

    n_done = 0
    n_new_tasks = 0
    for task in tasks:
        updated = False
        n_curve = 0
        pos0 = torch.as_tensor(task["pos0"], dtype=torch.float32)
        rot0 = torch.as_tensor(task["rot0"], dtype=torch.float32)
        for cand in task["candidates"]:
            if cand.get("traj_type") != "curve":
                continue
            if cand.get("live_verified"):
                n_curve += 1
                continue
            if n_curve >= int(args.max_curves):
                break
            se2 = np.asarray(cand["se2"], dtype=np.float64)
            print(f"[verify] {task['task_id']} {cand['candidate_id']} L={len(se2)}", flush=True)
            hres, inputs = verify_se2_with_inputs(
                robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0, mode_index, cfg,
            )
            valid40 = inputs.valid.detach().cpu().numpy().astype(bool)
            drag40 = inputs.drag_valid.detach().cpu().numpy().astype(bool)
            scores = {}
            skel = {}
            for name, idxs in subsets.items():
                v, d = slice_mode_masks(valid40, drag40, master, idxs)
                mi = ModeIndex(num_grasps=len(idxs), num_families=8)
                hs = hgdp_verify(
                    torch.as_tensor(v), torch.as_tensor(d), mi,
                    lambda a, b, _mi=mi: action_matrix(_mi, a, b, dtype=torch.float64),
                    mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
                )
                scores[name] = {
                    "c_star": float(hs.c_star) if hs.c_star is not None else float("inf"),
                    "j_shgdp": float(hs.j_shgdp) if hs.j_shgdp is not None else float("inf"),
                    "hard_pass": bool(hs.hard_pass),
                    "n_rg_star": None if hs.n_rg_star is None else int(hs.n_rg_star),
                    "n_sw_star": None if hs.n_sw_star is None else int(hs.n_sw_star),
                }
                cstar = scores[name]["c_star"]
                if cstar == 2.0:
                    sks = enumerate_cstar2_skeletons(v, d, mi, kinds=("regrasp", "ik_switch"))
                else:
                    sks = enumerate_cstar1_skeletons(v, d, mi)
                skel[name] = {
                    "n_skel_regrasp": sum(1 for s in sks if s.kind == "regrasp"),
                    "n_skel_ik_switch": sum(1 for s in sks if s.kind == "ik_switch"),
                    "n_skel_total": len(sks),
                }
                if name == "G20":
                    skel[name]["skeletons"] = [s.to_dict() for s in sks]
            # persist masks for this curve
            mask_path = pool_dir / "curve_masks" / f"{cand['candidate_id']}.npz"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                mask_path,
                se2=se2,
                valid=valid40,
                drag_valid=drag40,
                c_star=np.asarray(float(hres.c_star) if hres.c_star is not None else np.inf),
                j_shgdp=np.asarray(float(hres.j_shgdp) if hres.j_shgdp is not None else np.inf),
            )
            cand["subset_scores"] = scores
            cand["skeleton_stats"] = skel
            cand["live_verified"] = True
            cand["mask_npz"] = str(mask_path)
            write_json_atomic(
                pool_dir / "candidates" / f"{task['task_id']}.json",
                task,
            )
            n_curve += 1
            n_done += 1
            updated = True
            print(
                f"  -> hard_pass={hres.hard_pass} C*={scores['G20']['c_star']} "
                f"J={scores['G20']['j_shgdp']:.3f} skel={skel['G20']['n_skel_total']}",
                flush=True,
            )
        if updated:
            write_json_atomic(pool_dir / "candidates" / f"{task['task_id']}.json", task)
            by_id = {t["task_id"]: t for t in tasks_blob["tasks"]}
            by_id[task["task_id"]] = task
            write_json_atomic(
                pool_dir / "tasks.json",
                {"tasks": [by_id[t["task_id"]] for t in tasks_blob["tasks"]]},
            )
            tasks_blob["tasks"] = [by_id[t["task_id"]] for t in tasks_blob["tasks"]]
            n_new_tasks += 1
            if args.max_new_tasks and n_new_tasks >= int(args.max_new_tasks):
                raise SystemExit(75)

    # rewrite tasks.json from per-task files to stay consistent
    all_tasks = json.loads((pool_dir / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    by_id = {t["task_id"]: t for t in all_tasks}
    for task in tasks:
        by_id[task["task_id"]] = task
    ordered = [by_id[t["task_id"]] for t in all_tasks]
    write_json_atomic(pool_dir / "tasks.json", {"tasks": ordered})
    print(f"[e08/verify_curves] verified {n_done} curves")


if __name__ == "__main__":
    main()
