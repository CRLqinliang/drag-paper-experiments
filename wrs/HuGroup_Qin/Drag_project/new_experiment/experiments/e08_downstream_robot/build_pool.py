"""Build E08 held-out random trajectory pool from unassigned straight_bank endpoints.

Straight candidates reuse G40 masks + subset scores. Curve candidates are
generated with ``generate_multiscale_candidates``; live HG-DP is optional
(``--live-curves``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import generate_multiscale_candidates
from new_experiment.common.results_io import write_json
from new_experiment.core.bspline import path_self_intersects_xy
from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
from new_experiment.core.cstar2_skeletons import enumerate_cstar2_skeletons
from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.transition_prior import prior_lambdas
from new_experiment.paths import DRAG_PROJECT_ROOT, NEW_EXPERIMENT_ROOT, ensure_pythonpath
from new_experiment.ral_v2.cohorts import COHORT_NAMES
from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest, subset_indices
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.straight_bank import slice_mode_masks
from new_experiment.ral_v2.stretch import stretch_ratio


def _assigned_endpoints(cohorts: dict) -> set[str]:
    out = set()
    for name in COHORT_NAMES:
        out.update(cohorts.get(name) or [])
    return out


def _load_bank(object_id: str, bank_dir: Path | None = None, cohorts_path: Path | None = None):
    root = DRAG_PROJECT_ROOT / "ral_v2" / object_id
    bank = Path(bank_dir) if bank_dir else (root / "straight_bank")
    endpoints = json.loads((bank / "endpoints.json").read_text(encoding="utf-8"))
    cp = Path(cohorts_path) if cohorts_path else (root / "cohorts.json")
    cohorts = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    return bank, endpoints, cohorts


def _subset_score_from_masks(valid, drag, idxs, lam_rg, lam_sw):
    mi = ModeIndex(num_grasps=len(idxs), num_families=8)
    hs = hgdp_verify(
        torch.as_tensor(valid),
        torch.as_tensor(drag),
        mi,
        lambda mu_rg, mu_sw: action_matrix(mi, mu_rg, mu_sw, dtype=torch.float64),
        mu_rg=1.0,
        mu_sw=1.0,
        lambda_rg=lam_rg,
        lambda_sw=lam_sw,
    )
    return {
        "c_star": float(hs.c_star) if hs.c_star is not None else float("inf"),
        "j_shgdp": float(hs.j_shgdp) if hs.j_shgdp is not None else float("inf"),
        "hard_pass": bool(hs.hard_pass),
        "n_rg_star": None if hs.n_rg_star is None else int(hs.n_rg_star),
        "n_sw_star": None if hs.n_sw_star is None else int(hs.n_sw_star),
        "log_s_h_by_k": None if hs.log_s_h_by_k is None else [float(x) for x in hs.log_s_h_by_k],
    }


def _skeleton_counts(valid, drag, idxs, c_star=None):
    mi = ModeIndex(num_grasps=len(idxs), num_families=8)
    if c_star == 2.0:
        sk = enumerate_cstar2_skeletons(valid, drag, mi, kinds=("regrasp", "ik_switch"))
    else:
        sk = enumerate_cstar1_skeletons(valid, drag, mi)
    n_rg = sum(1 for s in sk if s.kind == "regrasp")
    n_sw = sum(1 for s in sk if s.kind == "ik_switch")
    return {
        "n_skel_regrasp": n_rg,
        "n_skel_ik_switch": n_sw,
        "n_skel_total": len(sk),
        "skeletons": [s.to_dict() for s in sk[:80]],
    }


def select_endpoints(
    endpoints: list[dict],
    assigned: set[str],
    *,
    n_cal: int,
    n_test: int,
    seed: int,
    grasp_subset: str = "G20",
    c_star_target: float | None = 1.0,
) -> dict[str, list[str]]:
    """Pick unassigned positive-cost endpoints, preferring ``c_star_target``."""
    rng = np.random.default_rng(seed)
    prefer, other = [], []
    target = None if c_star_target is None else float(c_star_target)
    for ep in endpoints:
        eid = ep["endpoint_id"]
        if eid in assigned or not ep.get("masks_attached", False):
            continue
        ss_all = ep.get("subset_scores") or {}
        c_vals = []
        for s in ("G10", "G20", "G40"):
            v = (ss_all.get(s) or {}).get("c_star")
            if v is None:
                continue
            v = float(v)
            if 0.0 < v < float("inf"):
                c_vals.append(v)
        c_req = float((ss_all.get(grasp_subset) or {}).get("c_star", ep.get("c_star", "inf")))
        if target is not None and any(c == target for c in c_vals):
            prefer.append(eid)
        elif 0.0 < c_req < float("inf"):
            other.append(eid)
    rng.shuffle(prefer)
    rng.shuffle(other)
    need = n_cal + n_test
    pool = prefer if target not in (None, 1.0) else (prefer + other)
    if len(pool) < need:
        if target not in (None, 1.0) and len(prefer) >= 8:
            need = len(prefer)
            n_cal = max(2, need // 3)
            n_test = need - n_cal
            pool = prefer
        else:
            raise RuntimeError(f"need {need} unassigned endpoints, have {len(pool)}")
    chosen = pool[:need]
    return {
        "e08_calibration": chosen[:n_cal],
        "e08_test": chosen[n_cal:need],
        "n_prefer_available": len(prefer),
        "n_other_available": len(other),
        "c_star_target": target,
    }


def build_pool(
    object_id: str,
    *,
    config_path: Path,
    out_dir: Path,
    n_cal: int = 8,
    n_test: int = 12,
    n_curves: int = 4,
    seed: int = 101,
    live_curves: bool = False,
    max_live: int = 0,
    c_star_target: float | None = 1.0,
    extra_exclude: set[str] | None = None,
    source_pool: Path | None = None,
    bank_dir: Path | None = None,
    cohorts_path: Path | None = None,
    only_ids: list[str] | None = None,
) -> Path:
    ensure_pythonpath()
    cfg = load_config(str(config_path))
    manifest = load_grasp_manifest(object_id)
    bank, endpoints, cohorts = _load_bank(object_id, bank_dir, cohorts_path)
    by_id = {e["endpoint_id"]: e for e in endpoints}
    assigned = _assigned_endpoints(cohorts)
    if extra_exclude:
        assigned = set(assigned) | set(extra_exclude)
    if only_ids is not None:
        split = {
            "e08_calibration": [],
            "e08_test": list(only_ids),
            "n_prefer_available": len(only_ids),
            "n_other_available": 0,
            "c_star_target": c_star_target,
        }
    elif source_pool is None:
        split = select_endpoints(
            endpoints, assigned, n_cal=n_cal, n_test=n_test, seed=seed,
            grasp_subset="G20", c_star_target=c_star_target,
        )
    else:
        source_tasks = json.loads(
            (Path(source_pool) / "tasks.json").read_text(encoding="utf-8")
        )["tasks"]
        split = {
            "e08_calibration": [
                t["endpoint_id"] for t in source_tasks
                if t.get("split") == "e08_calibration"
            ],
            "e08_test": [
                t["endpoint_id"] for t in source_tasks
                if t.get("split") == "e08_test"
            ],
            "n_prefer_available": None,
            "c_star_target": c_star_target,
        }
    lam_rg, lam_sw = prior_lambdas(float(cfg.graph.lambda_eval))
    master = list(manifest["master_indices"])
    subsets = {name: subset_indices(manifest, name) for name in ("G10", "G20", "G40")}
    obj = get_object(object_id)
    stretch_max = float(getattr(cfg, "stretch_max", 1.3))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(exist_ok=True)

    tasks = []
    live_left = int(max_live) if live_curves else 0
    for split_name in ("e08_calibration", "e08_test"):
        for eid in split[split_name]:
            ep = by_id[eid]
            npz = dict(np.load(bank / f"{eid}.npz", allow_pickle=False))
            se2_straight = np.asarray(npz["se2"], dtype=np.float64)
            valid40 = np.asarray(npz["valid"], dtype=bool)
            drag40 = np.asarray(npz["drag_valid"], dtype=bool)
            pos0 = np.asarray(npz["pos0"], dtype=np.float64)
            rot0 = np.asarray(npz["rot0"], dtype=np.float64)

            candidates = []
            # straight
            straight_scores = {}
            straight_skels = {}
            for name, idxs in subsets.items():
                v, d = slice_mode_masks(valid40, drag40, master, idxs)
                score = _subset_score_from_masks(v, d, idxs, lam_rg, lam_sw)
                sk = _skeleton_counts(v, d, idxs, c_star=score.get("c_star"))
                straight_scores[name] = score
                straight_skels[name] = {
                    "n_skel_regrasp": sk["n_skel_regrasp"],
                    "n_skel_ik_switch": sk["n_skel_ik_switch"],
                    "n_skel_total": sk["n_skel_total"],
                }
                # keep skeleton list only for G20 to limit JSON size
                if name == "G20":
                    straight_skels[name]["skeletons"] = sk["skeletons"]
            cand0 = {
                "candidate_id": f"{eid}_straight",
                "traj_type": "straight",
                "se2": se2_straight.tolist(),
                "subset_scores": straight_scores,
                "skeleton_stats": straight_skels,
                "stretch": 1.0,
            }
            candidates.append(cand0)

            # curves
            bundle = generate_multiscale_candidates(
                se2_straight,
                cfg,
                seed=seed + int(stable_hash(eid, n=8), 16) % 10_000,
            )
            added = 0
            for i, (se2, delta, meta) in enumerate(
                zip(bundle.se2_list[1:], bundle.deltas[1:], bundle.meta[1:])
            ):
                if added >= n_curves:
                    break
                if path_self_intersects_xy(se2):
                    continue
                stretch = float(stretch_ratio(se2, se2_straight, obj.object_radius))
                if stretch > stretch_max + 1e-12:
                    continue
                cid = f"{eid}_c{i+1}"
                entry = {
                    "candidate_id": cid,
                    "traj_type": "curve",
                    "se2": np.asarray(se2, dtype=np.float64).tolist(),
                    "ctrl0": bundle.ctrl0.detach().cpu().numpy().tolist(),
                    "delta": np.asarray(delta.detach().cpu().numpy(), dtype=np.float64).tolist(),
                    "meta": dict(meta),
                    "stretch": stretch,
                    "subset_scores": None,
                    "skeleton_stats": None,
                    "live_verified": False,
                }
                if live_curves and live_left > 0:
                    # Live verification deferred to run_live_curves helper; mark slot.
                    entry["needs_live"] = True
                    live_left -= 1
                candidates.append(entry)
                added += 1

            task = {
                "task_id": eid,
                "endpoint_id": eid,
                "object_id": object_id,
                "split": split_name,
                "stable_idx": int(ep.get("stable_idx", npz.get("stable_idx", 0))),
                "start": np.asarray(npz["start"], dtype=np.float64).tolist(),
                "goal": np.asarray(npz["goal"], dtype=np.float64).tolist(),
                "pos0": pos0.tolist(),
                "rot0": rot0.tolist(),
                "mask_npz": str(bank / f"{eid}.npz"),
                "candidates": candidates,
            }
            tasks.append(task)
            write_json(cand_dir / f"{eid}.json", task)

    manifest_out = {
        "object_id": object_id,
        "protocol": "e08_downstream_pool_v1",
        "seed": seed,
        "n_cal": n_cal,
        "n_test": n_test,
        "n_curves": n_curves,
        "split": {k: split[k] for k in ("e08_calibration", "e08_test")},
        "n_c1_available": split.get("n_c1_available", split.get("n_prefer_available")),
        "n_prefer_available": split.get("n_prefer_available"),
        "c_star_target": split.get("c_star_target"),
        "excluded_cohorts": sorted(assigned),
        "task_ids": [t["task_id"] for t in tasks],
        "config_hash": cfg.config_hash,
        "pool_hash": stable_hash({
            "object_id": object_id,
            "cal": split["e08_calibration"],
            "test": split["e08_test"],
            "n_curves": n_curves,
            "seed": seed,
        }),
    }
    write_json(out_dir / "pool_manifest.json", manifest_out)
    write_json(out_dir / "tasks.json", {"tasks": tasks})
    print(f"[e08/pool] wrote {len(tasks)} tasks -> {out_dir}")
    return out_dir


def main():
    ensure_pythonpath()
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="bottle")
    ap.add_argument(
        "--config",
        default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_ral_v2_bottle.yaml"),
    )
    ap.add_argument(
        "--output",
        default=str(DRAG_PROJECT_ROOT / "ral_v2" / "bottle" / "e08_pool"),
    )
    ap.add_argument("--n-cal", type=int, default=8)
    ap.add_argument("--n-test", type=int, default=12)
    ap.add_argument("--n-curves", type=int, default=4)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--live-curves", action="store_true")
    ap.add_argument("--max-live", type=int, default=0)
    ap.add_argument("--c-star", type=float, default=1.0)
    ap.add_argument("--exclude-pool", default=None, help="existing pool tasks.json to exclude")
    ap.add_argument("--source-pool", default=None, help="reuse endpoint IDs and splits from this pool")
    ap.add_argument("--bank-dir", default=None)
    ap.add_argument("--cohorts-path", default=None)
    ap.add_argument("--only-ids", default=None, help="text file of endpoint ids to pool")
    args = ap.parse_args()
    only_ids = None
    if args.only_ids:
        only_ids = [ln.strip() for ln in Path(args.only_ids).read_text().splitlines() if ln.strip()]
    extra = set()
    if args.exclude_pool:
        blob = json.loads(Path(args.exclude_pool).read_text(encoding="utf-8"))
        extra = {t["endpoint_id"] for t in blob.get("tasks") or []}
    build_pool(
        args.object_id,
        config_path=Path(args.config),
        out_dir=Path(args.output),
        n_cal=args.n_cal,
        n_test=args.n_test,
        n_curves=args.n_curves,
        seed=args.seed,
        live_curves=args.live_curves,
        max_live=args.max_live,
        c_star_target=args.c_star,
        extra_exclude=extra,
        source_pool=Path(args.source_pool) if args.source_pool else None,
        bank_dir=Path(args.bank_dir) if args.bank_dir else None,
        cohorts_path=Path(args.cohorts_path) if args.cohorts_path else None,
        only_ids=only_ids,
    )


if __name__ == "__main__":
    main()
