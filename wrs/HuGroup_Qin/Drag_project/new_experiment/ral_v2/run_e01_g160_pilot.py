"""E01 G160 pilot: nested FPS160 on same 100 endpoints; score G10..G160."""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import shutil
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
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object, _pos0_rot0_for_start
from new_experiment.ral_v2.build_nested_fps160 import SOURCES
from new_experiment.ral_v2.straight_bank import natural_cstar_bucket, slice_mode_masks

ensure_pythonpath()

RAL_V2 = DRAG_PROJECT_ROOT / "ral_v2"
SUBSETS = ("G10", "G20", "G40", "G80", "G120", "G160")
NUM_FAMILIES = 8
RECYCLE_EXIT = 75
N_GRASPS = 160


def _load_g160(object_id: str):
    path = Path(SOURCES[object_id]["out"])
    with path.open("rb") as f:
        gc_ = pickle.load(f)
    grasps = list(gc_._grasp_list)
    if len(grasps) != N_GRASPS:
        raise ValueError(f"{object_id}: expected {N_GRASPS} grasps, got {len(grasps)}")
    return {i: grasps[i] for i in range(N_GRASPS)}, list(range(N_GRASPS))


def _subset_map() -> dict[str, list[int]]:
    master = list(range(N_GRASPS))
    return {f"G{k}": master[:k] for k in (10, 20, 40, 80, 120, 160)}


def _score_subsets(valid, drag, subsets, master, lam_rg, lam_sw):
    out = {}
    for name, idxs in subsets.items():
        v_s, d_s = slice_mode_masks(valid, drag, master, idxs, num_families=NUM_FAMILIES)
        mi = ModeIndex(num_grasps=len(idxs), num_families=NUM_FAMILIES)
        hs = hgdp_verify(
            torch.as_tensor(v_s), torch.as_tensor(d_s), mi,
            lambda mu_rg, mu_sw, _mi=mi: action_matrix(_mi, mu_rg, mu_sw, dtype=torch.float64),
            mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        )
        out[name] = {
            "c_star": float(hs.c_star) if hs.c_star is not None else float("inf"),
            "j_shgdp": float(hs.j_shgdp) if hs.j_shgdp is not None else float("inf"),
            "hard_pass": bool(hs.hard_pass),
            "n_rg_star": None if hs.n_rg_star is None else int(hs.n_rg_star),
            "n_sw_star": None if hs.n_sw_star is None else int(hs.n_sw_star),
        }
    return out


def _check_ref(ep, subset_scores, match, key="G120"):
    ref = (ep.get("g120_ref") or {}).get("subset_scores") or {}
    ref_sc = ref.get(key)
    if ref_sc is None:
        match["missing_ref"] += 1
        return
    a = float(subset_scores[key]["c_star"])
    b = float(ref_sc["c_star"])
    if (np.isinf(a) and np.isinf(b)) or abs(a - b) < 1e-9:
        match["ok"] += 1
    else:
        match["mismatch"] += 1
        print(f"  [WARN] {key} mismatch {ep['endpoint_id']}: new={a} old={b}", flush=True)


def prepare_pilot_bank(object_id: str, n: int) -> Path:
    src = RAL_V2 / object_id / f"straight_bank_g120_pilot_n{n}"
    if not src.is_dir():
        src = RAL_V2 / object_id / "straight_bank"
    dst = RAL_V2 / object_id / f"straight_bank_g160_pilot_n{n}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    src_endpoints = json.loads((src / "endpoints.json").read_text(encoding="utf-8"))[:n]
    g120_eps = {}
    g120_path = RAL_V2 / object_id / "results" / "RAL_E01_g120_pilot" / "e01_endpoints.json"
    if g120_path.is_file():
        g120_eps = {e["endpoint_id"]: e for e in json.loads(g120_path.read_text())}

    endpoints = []
    for src_ep in src_endpoints:
        eid = src_ep["endpoint_id"]
        blob = dict(np.load(src / f"{eid}.npz", allow_pickle=False))
        keep = {
            "se2": np.asarray(blob["se2"], dtype=np.float64),
            "start": np.asarray(blob["start"], dtype=np.float64),
            "goal": np.asarray(blob["goal"], dtype=np.float64),
            "endpoint_id": eid,
            "straight_length": float(blob["straight_length"]),
            "n_waypoints": int(blob["n_waypoints"]),
        }
        if "stable_idx" in blob:
            keep["stable_idx"] = np.asarray(blob["stable_idx"])
        np.savez(dst / f"{eid}.npz", **keep)
        ref_scores = src_ep.get("subset_scores") or (g120_eps.get(eid) or {}).get("subset_scores")
        endpoints.append({
            "endpoint_id": eid,
            "object_id": object_id,
            "stable_idx": int(src_ep.get("stable_idx", int(blob["stable_idx"]) if "stable_idx" in blob else 0)),
            "start": src_ep.get("start"),
            "goal": src_ep.get("goal"),
            "straight_length": src_ep.get("straight_length"),
            "n_waypoints": src_ep.get("n_waypoints"),
            "g120_ref": {"subset_scores": ref_scores},
        })
    (dst / "endpoints.json").write_text(json.dumps(endpoints, indent=2, sort_keys=True) + "\n")
    return dst


def _flush(bank_dir: Path, endpoints: list) -> None:
    (bank_dir / "endpoints.json").write_text(json.dumps(endpoints, indent=2, sort_keys=True) + "\n")


def _write_summary(object_id: str, endpoints: list, g120_match: dict, *, recycled: bool, n_new: int) -> dict:
    by_subset = {}
    complete = all(ep.get("subset_scores") for ep in endpoints)
    for name in SUBSETS:
        buckets = Counter()
        n_ok = 0
        for ep in endpoints:
            sc = (ep.get("subset_scores") or {}).get(name)
            if sc is None:
                continue
            n_ok += 1
            c = float(sc["c_star"])
            if not np.isfinite(c) and not ep.get("endpoint_valid", True):
                bucket = "endpoint_invalid"
            elif not np.isfinite(c):
                bucket = "cstar_inf"
            elif c == 0.0:
                bucket = "cstar_0"
            else:
                bucket = "cstar_finite_pos"
            buckets[bucket] += 1
        by_subset[name] = {
            "n": n_ok,
            "buckets": dict(buckets),
            "bucket_rate": {k: buckets[k] / n_ok for k in buckets} if n_ok else {},
        }
    summary = {
        "object_id": object_id,
        "n": len(endpoints),
        "n_complete": sum(1 for ep in endpoints if ep.get("subset_scores")),
        "complete": complete,
        "recycled": recycled,
        "n_new_this_process": n_new,
        "by_subset": by_subset,
        "g120_prefix_match": g120_match,
        "grasp_pickle": str(SOURCES[object_id]["out"]),
    }
    out = RAL_V2 / object_id / "results" / "RAL_E01_g160_pilot"
    out.mkdir(parents=True, exist_ok=True)
    (out / "e01_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out / "e01_endpoints.json").write_text(json.dumps(endpoints, indent=2, sort_keys=True) + "\n")
    print("wrote", out / "e01_summary.json", flush=True)
    print("G120 prefix match:", g120_match, flush=True)
    return summary


def annotate_pilot(object_id: str, bank_dir: Path, *, max_new_endpoints: int | None = 15) -> dict:
    endpoints = json.loads((bank_dir / "endpoints.json").read_text(encoding="utf-8"))
    robot, obj_cmodel, _o, _i, fs_poses, rm = _load_robot_and_object(object_id)
    grasp_by_id, grasp_ids = _load_g160(object_id)
    subsets = _subset_map()
    mode_index = ModeIndex(num_grasps=N_GRASPS, num_families=NUM_FAMILIES)
    lam_rg, lam_sw = prior_lambdas(0.25)
    cfg = RepairConfig(
        weights=__import__("new_experiment.core.proposal", fromlist=["ProposalWeights"]).ProposalWeights(
            lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0,
        ),
        mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        tau_joint=float(np.deg2rad(17.2)), family_joints=(0, 2, 4),
    )
    master = list(range(N_GRASPS))
    g120_match = {"ok": 0, "mismatch": 0, "missing_ref": 0}
    n_new = 0
    recycle = False

    for i, ep in enumerate(endpoints, 1):
        eid = ep["endpoint_id"]
        npz_path = bank_dir / f"{eid}.npz"
        blob = dict(np.load(npz_path, allow_pickle=False))
        if (
            ep.get("subset_scores")
            and "valid" in blob
            and np.asarray(blob["valid"]).shape[1] == N_GRASPS * NUM_FAMILIES
        ):
            _check_ref(ep, ep["subset_scores"], g120_match)
            print(f"[{i}/{len(endpoints)}] {object_id} {eid[:8]} resume-skip", flush=True)
            continue
        if "valid" in blob and np.asarray(blob["valid"]).shape[1] == N_GRASPS * NUM_FAMILIES:
            valid = np.asarray(blob["valid"], dtype=bool)
            drag = np.asarray(blob["drag_valid"], dtype=bool)
            subset_scores = _score_subsets(valid, drag, subsets, master, lam_rg, lam_sw)
            c_star = float(blob["c_star"]) if "c_star" in blob else float(subset_scores["G160"]["c_star"])
            endpoint_valid = bool(blob["endpoint_valid"]) if "endpoint_valid" in blob else bool(
                np.any(valid[0]) and np.any(valid[-1])
            )
            ep.update({
                "masks_attached": True,
                "endpoint_valid": endpoint_valid,
                "c_star": c_star,
                "j_shgdp": float(blob["j_shgdp"]) if "j_shgdp" in blob else float(subset_scores["G160"]["j_shgdp"]),
                "hard_pass": bool(blob["hard_pass"]) if "hard_pass" in blob else bool(subset_scores["G160"]["hard_pass"]),
                "natural_cstar_bucket": natural_cstar_bucket(c_star, endpoint_valid),
                "subset_scores": subset_scores,
                "runtime_s": float(blob["runtime_s"]) if "runtime_s" in blob else None,
                "stable_idx": int(ep.get("stable_idx", 0)),
            })
            _check_ref(ep, subset_scores, g120_match)
            _flush(bank_dir, endpoints)
            print(
                f"[{i}/{len(endpoints)}] {object_id} {eid[:8]} resume-score "
                f"G120={subset_scores['G120']['c_star']} G160={subset_scores['G160']['c_star']}",
                flush=True,
            )
            continue

        se2 = np.asarray(blob["se2"], dtype=np.float64)
        start = np.asarray(blob["start"], dtype=np.float64)
        stable_idx = int(ep.get("stable_idx", 0))
        stable_pos, stable_rot = fs_poses[stable_idx]
        pos0_np, rot0_np = _pos0_rot0_for_start(start, stable_pos, stable_rot, rm)
        t0 = time.perf_counter()
        hres, inputs = verify_se2_with_inputs(
            robot, obj_cmodel, grasp_by_id, grasp_ids, se2,
            torch.as_tensor(pos0_np, dtype=torch.float32),
            torch.as_tensor(rot0_np, dtype=torch.float32),
            mode_index, cfg,
        )
        runtime = time.perf_counter() - t0
        valid = inputs.valid.detach().cpu().numpy().astype(bool)
        drag = inputs.drag_valid.detach().cpu().numpy().astype(bool)
        c_star = float(hres.c_star) if hres.c_star is not None else float("inf")
        endpoint_valid = bool(np.any(valid[0]) and np.any(valid[-1]))
        bucket = natural_cstar_bucket(c_star, endpoint_valid)
        subset_scores = _score_subsets(valid, drag, subsets, master, lam_rg, lam_sw)
        _check_ref(ep, subset_scores, g120_match)
        np.savez(
            npz_path,
            se2=se2, start=start, goal=np.asarray(blob["goal"], dtype=np.float64),
            endpoint_id=eid,
            straight_length=float(blob["straight_length"]),
            n_waypoints=int(blob["n_waypoints"]),
            valid=valid, drag_valid=drag,
            pos0=pos0_np, rot0=rot0_np,
            c_star=np.asarray(c_star, dtype=np.float64),
            j_shgdp=np.asarray(float(hres.j_shgdp) if hres.j_shgdp is not None else np.inf),
            hard_pass=np.asarray(bool(hres.hard_pass)),
            endpoint_valid=np.asarray(endpoint_valid),
            stable_idx=np.asarray(stable_idx, dtype=np.int32),
            runtime_s=np.asarray(runtime, dtype=np.float64),
            num_grasps=np.asarray(N_GRASPS, dtype=np.int32),
        )
        ep.update({
            "masks_attached": True,
            "endpoint_valid": endpoint_valid,
            "c_star": c_star,
            "j_shgdp": float(hres.j_shgdp) if hres.j_shgdp is not None else float("inf"),
            "hard_pass": bool(hres.hard_pass),
            "natural_cstar_bucket": bucket,
            "subset_scores": subset_scores,
            "runtime_s": runtime,
            "stable_idx": stable_idx,
        })
        n_new += 1
        _flush(bank_dir, endpoints)
        print(
            f"[{i}/{len(endpoints)}] {object_id} {eid[:8]} "
            f"G120={subset_scores['G120']['c_star']} G160={subset_scores['G160']['c_star']} "
            f"t={runtime:.1f}s new={n_new}",
            flush=True,
        )
        del hres, inputs, valid, drag, blob
        gc.collect()
        if max_new_endpoints is not None and n_new >= int(max_new_endpoints):
            recycle = True
            print(f"[recycle] reached max_new_endpoints={max_new_endpoints}", flush=True)
            break

    _flush(bank_dir, endpoints)
    summary = _write_summary(object_id, endpoints, g120_match, recycled=recycle, n_new=n_new)
    if recycle:
        raise SystemExit(RECYCLE_EXIT)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True, choices=list(SOURCES))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-new-endpoints", type=int, default=15)
    args = ap.parse_args()
    bank = RAL_V2 / args.object_id / f"straight_bank_g160_pilot_n{args.n}"
    if args.resume and bank.is_dir() and (bank / "endpoints.json").is_file():
        print("resume", bank)
    else:
        bank = prepare_pilot_bank(args.object_id, args.n)
        print("prepared", bank)
    max_new = None if int(args.max_new_endpoints) <= 0 else int(args.max_new_endpoints)
    summary = annotate_pilot(args.object_id, bank, max_new_endpoints=max_new)
    print(json.dumps(summary["by_subset"], indent=2))


if __name__ == "__main__":
    main()
