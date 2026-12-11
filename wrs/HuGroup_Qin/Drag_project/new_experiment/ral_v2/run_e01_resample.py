"""Resample unconditional E01 endpoints and score G10..G160."""
from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.repair_v2 import RepairConfig, verify_se2_with_inputs
from new_experiment.core.transition_prior import prior_lambdas
from new_experiment.paths import DRAG_PROJECT_ROOT, ensure_pythonpath
from new_experiment.ral_v2 import CONNECTIVITY_SUBSETS, PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object, _pos0_rot0_for_start
from new_experiment.ral_v2.grasp_io import grasp_by_id, load_master_grasps
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import AUDIT_DIRNAME
from new_experiment.ral_v2.straight_bank import (
    build_straight_trajectory,
    natural_cstar_bucket,
    pair_key,
    sample_disjoint_endpoints,
    slice_mode_masks,
)

ensure_pythonpath()
RAL_V2 = DRAG_PROJECT_ROOT / "ral_v2"
N_GRASPS = 160


def _paired_keys(object_id: str) -> set:
    path = RAL_V2 / object_id / AUDIT_DIRNAME / "tasks.jsonl"
    if not path.is_file():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        keys.add(pair_key(row["start"], row["goal"], row["stable_idx"]))
    return keys


def _score_subsets(valid, drag, lam_rg, lam_sw):
    master = list(range(N_GRASPS))
    out = {}
    for name in CONNECTIVITY_SUBSETS:
        k = int(name[1:])
        idxs = master[:k]
        v_s, d_s = slice_mode_masks(valid, drag, master, idxs, num_families=8)
        mi = ModeIndex(num_grasps=k, num_families=8)
        hs = hgdp_verify(
            torch.as_tensor(v_s), torch.as_tensor(d_s), mi,
            lambda mu_rg, mu_sw, _mi=mi: action_matrix(_mi, mu_rg, mu_sw, dtype=torch.float64),
            mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        )
        out[name] = {
            "c_star": float(hs.c_star) if hs.c_star is not None else float("inf"),
            "j_shgdp": float(hs.j_shgdp) if hs.j_shgdp is not None else float("inf"),
            "hard_pass": bool(hs.hard_pass),
        }
    return out


def run(object_id: str, n: int, *, max_new: int, seed: int | None) -> Path:
    spec = get_object(object_id)
    bank = RAL_V2 / object_id / f"e01_paired_v1_n{n}"
    bank.mkdir(parents=True, exist_ok=True)
    hb = bank / "heartbeat.json"
    write_json_atomic(hb, {"n": n, "stage": "start"})
    ep_path = bank / "endpoints.json"
    if ep_path.is_file():
        endpoints = json.loads(ep_path.read_text())
    else:
        endpoints = sample_disjoint_endpoints(
            object_id, n,
            seed=spec.seed + 17000 if seed is None else seed,
            forbidden=_paired_keys(object_id),
        )
        for ep in endpoints:
            traj = build_straight_trajectory(
                ep["start"], ep["goal"], object_radius=spec.object_radius,
            )
            ep.update({k: traj[k] if k != "se2" else None for k in ("straight_length", "n_waypoints")})
            np.savez(
                bank / f"{ep['endpoint_id']}.npz",
                se2=traj["se2"],
                start=np.asarray(ep["start"]),
                goal=np.asarray(ep["goal"]),
                stable_idx=np.asarray(ep["stable_idx"]),
                straight_length=traj["straight_length"],
                n_waypoints=traj["n_waypoints"],
            )
        write_json_atomic(ep_path, endpoints)

    scored = all(ep.get("subset_scores") for ep in endpoints)
    if not scored:
        robot, obj, _, _, fs, rm = _load_robot_and_object(object_id)
        grasps = grasp_by_id(load_master_grasps(object_id, 160))
        ids = list(range(160))
        mi = ModeIndex(160, 8)
        lam_rg, lam_sw = prior_lambdas(0.25)
        cfg = RepairConfig(
            weights=__import__("new_experiment.core.proposal", fromlist=["ProposalWeights"]).ProposalWeights(
                lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0,
            ),
            mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
            tau_joint=float(np.deg2rad(17.2)), family_joints=(0, 2, 4),
        )
        n_new = 0
        hb = bank / "heartbeat.json"
        for i, ep in enumerate(endpoints, 1):
            write_json_atomic(hb, {"i": i, "n": len(endpoints), "scored": sum(1 for e in endpoints if e.get("subset_scores"))})
            if ep.get("subset_scores"):
                continue
            blob = dict(np.load(bank / f"{ep['endpoint_id']}.npz"))
            se2 = np.asarray(blob["se2"])
            start = np.asarray(blob["start"])
            pos0, rot0 = _pos0_rot0_for_start(start, fs[int(ep["stable_idx"])][0], fs[int(ep["stable_idx"])][1], rm)
            t0 = time.perf_counter()
            hres, inputs = verify_se2_with_inputs(
                robot, obj, grasps, ids, se2,
                torch.as_tensor(pos0, dtype=torch.float32),
                torch.as_tensor(rot0, dtype=torch.float32),
                mi, cfg,
            )
            valid = inputs.valid.detach().cpu().numpy().astype(bool)
            drag = inputs.drag_valid.detach().cpu().numpy().astype(bool)
            scores = _score_subsets(valid, drag, lam_rg, lam_sw)
            ev = bool(np.any(valid[0]) and np.any(valid[-1]))
            ep.update({
                "protocol": PAIRED_PROTOCOL,
                "endpoint_valid": ev,
                "subset_scores": scores,
                "runtime_s": time.perf_counter() - t0,
                "natural_cstar_bucket": natural_cstar_bucket(float(scores["G160"]["c_star"]), ev),
            })
            n_new += 1
            write_json_atomic(ep_path, endpoints)
            write_json_atomic(hb, {"i": i, "n": len(endpoints), "scored": sum(1 for e in endpoints if e.get("subset_scores"))})
            print(f"{object_id} {i}/{len(endpoints)} G20={scores['G20']['c_star']}", flush=True)
            del hres, inputs
            gc.collect()
            if max_new > 0 and n_new >= max_new and any(not e.get("subset_scores") for e in endpoints):
                raise SystemExit(75)

    by = {}
    for name in CONNECTIVITY_SUBSETS:
        c = Counter()
        for ep in endpoints:
            sc = (ep.get("subset_scores") or {}).get(name)
            if sc is None:
                continue
            v = float(sc["c_star"])
            if not np.isfinite(v) and not ep.get("endpoint_valid", True):
                c["endpoint_invalid"] += 1
            elif not np.isfinite(v):
                c["fail"] += 1
            elif v == 0.0:
                c["zero"] += 1
            else:
                c["mid"] += 1
        by[name] = dict(c)
    out = RAL_V2 / object_id / "results" / "RAL_E01_paired_v1"
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "e01_summary.json", {
        "protocol": PAIRED_PROTOCOL, "object_id": object_id, "n": len(endpoints), "by_subset": by,
    })
    write_json_atomic(out / "e01_endpoints.json", endpoints)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=15)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    print("wrote", run(args.object_id, args.n, max_new=args.max_new, seed=args.seed))


if __name__ == "__main__":
    main()
