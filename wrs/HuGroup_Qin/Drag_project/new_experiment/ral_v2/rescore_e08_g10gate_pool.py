"""Copy e08_g10gate_pool_v1 and rescore J_shgdp with the flat prior. Same tasks/se2/masks."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.transition_prior import prior_lambdas
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.campaign import CAMPAIGN, e08_paper_pool, prior_spec, with_prior
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.straight_bank import slice_mode_masks


def _mask_path(task: dict, cand: dict, src: Path) -> Path:
    if cand.get("traj_type") == "straight" and task.get("mask_npz"):
        return Path(task["mask_npz"])
    if cand.get("mask_npz"):
        return Path(cand["mask_npz"])
    return src / "curve_masks" / f"{cand['candidate_id']}.npz"


def _score_masks(valid40: np.ndarray, drag40: np.ndarray, master, subsets, lam_rg, lam_sw) -> dict:
    scores = {}
    for name, idxs in subsets.items():
        v, d = slice_mode_masks(valid40, drag40, master, idxs)
        mi = ModeIndex(num_grasps=len(idxs), num_families=8)
        hs = hgdp_verify(
            torch.as_tensor(v), torch.as_tensor(d), mi,
            lambda a, b, _mi=mi: action_matrix(_mi, a, b, dtype=torch.float64),
            mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
            compute_path_width=False,
        )
        scores[name] = {
            "c_star": float(hs.c_star) if hs.c_star is not None else float("inf"),
            "j_shgdp": float(hs.j_shgdp) if hs.j_shgdp is not None else float("inf"),
            "hard_pass": bool(hs.hard_pass),
            "n_rg_star": None if hs.n_rg_star is None else int(hs.n_rg_star),
            "n_sw_star": None if hs.n_sw_star is None else int(hs.n_sw_star),
            "log_s_h_by_k": None if hs.log_s_h_by_k is None else list(hs.log_s_h_by_k),
        }
    return scores


def rescore(object_id: str, campaign: str = CAMPAIGN) -> Path:
    src = RAL_V2_ROOT / object_id / "e08_g10gate_pool_v1"
    dst = e08_paper_pool(object_id, campaign)
    if not src.is_dir():
        raise FileNotFoundError(src)
    if not (dst / "tasks.json").is_file():
        shutil.copytree(src, dst)
    blob = json.loads((dst / "tasks.json").read_text())
    if blob.get("prior_spec") == prior_spec() and blob.get("campaign") == campaign:
        return dst
    manifest = load_grasp_manifest(object_id)
    master = list(manifest["master_indices"])
    subsets = {n: subset_indices(manifest, n) for n in ("G10", "G20", "G40")}
    lam_rg, lam_sw = prior_lambdas(0.25)
    tasks = blob["tasks"]
    for i, task in enumerate(tasks):
        ck = dst / "candidates" / f"{task['task_id']}.json"
        if ck.is_file():
            task = json.loads(ck.read_text())
            tasks[i] = task
        for cand in task["candidates"]:
            z = np.load(_mask_path(task, cand, src), allow_pickle=False)
            cand["subset_scores"] = _score_masks(
                np.asarray(z["valid"]), np.asarray(z["drag_valid"]),
                master, subsets, lam_rg, lam_sw,
            )
        write_json_atomic(ck, task)
        print(object_id, task["task_id"], flush=True)
    out = with_prior({"tasks": tasks, "source_pool": str(src)})
    write_json_atomic(dst / "tasks.json", out)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--campaign", default=CAMPAIGN)
    args = ap.parse_args()
    print("wrote", rescore(args.object_id, args.campaign))


if __name__ == "__main__":
    main()
