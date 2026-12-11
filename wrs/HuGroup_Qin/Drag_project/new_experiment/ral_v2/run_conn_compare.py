"""Compare connectivity definitions. Stages: collect, grasp, robust, resolution, perturb, summarize."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.resume import JsonlResume
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.proposal import ProposalWeights
from new_experiment.core.repair_v2 import RepairConfig, verify_se2_with_inputs
from new_experiment.core.transition_prior import prior_lambdas
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object, _pos0_rot0_for_start
from new_experiment.ral_v2.conn_defs import (
    LAM, cstar_only, drop_edges, drop_nodes, dup_catalog, n_disjoint,
    perturb_se2, resample_se2, scores_from_masks,
)
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.straight_bank import slice_mode_masks

ensure_pythonpath()

RECYCLE = 75
HASH = "conn_compare_v1"
BANKS = ("straight_bank", "e08_g10gate_bank_v1", "paired_straight_bank_v1")
M_GRID = (20, 40, 80)
DROP = (0.05, 0.10, 0.20)
N_DROP = 200
SIG_XY = (0.005, 0.01, 0.02)
N_PERT = 3


def _out(oid: str) -> Path:
    return RAL_V2_ROOT / oid / "results" / "conn_compare_v1"


def _hb(oid: str, stage: str, **kw) -> None:
    write_json_atomic(_out(oid) / "heartbeat.json", {"ts": time.time(), "stage": stage, **kw})


def _seed(*parts) -> int:
    h = hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def _finite(x) -> bool:
    return x is not None and math.isfinite(float(x))


def _slice_k(valid, drag, k: int):
    stored_k = int(valid.shape[1]) // 8
    if k > stored_k:
        return None
    return slice_mode_masks(valid, drag, list(range(stored_k)), list(range(k)))


def _load_npz(path: Path):
    z = np.load(path, allow_pickle=False)
    need = ("valid", "drag_valid")
    if any(k not in z.files for k in need):
        return None
    return {k: z[k] for k in z.files}


def collect(oid: str, n_per: int) -> None:
    out = _out(oid)
    out.mkdir(parents=True, exist_ok=True)
    buckets = {0: [], 1: [], 2: []}
    for bank in BANKS:
        bdir = RAL_V2_ROOT / oid / bank
        if not bdir.is_dir():
            continue
        for path in sorted(bdir.glob("*.npz")):
            _hb(oid, "collect", file=path.name)
            blob = _load_npz(path)
            if blob is None or "se2" not in blob:
                continue
            if blob["valid"].shape[1] < 160:
                continue
            sl = _slice_k(blob["valid"], blob["drag_valid"], 20)
            if sl is None:
                continue
            v, d = sl
            c = cstar_only(v, d, 20)
            if c not in buckets:
                continue
            buckets[int(c)].append({
                "traj_id": path.stem,
                "npz": str(path),
                "bank": bank,
                "n_waypoints": int(np.asarray(blob["se2"]).shape[0]),
                "c_star_g20": int(c),
            })
    trajs = []
    for c, rows in buckets.items():
        rows = sorted(rows, key=lambda r: (r["n_waypoints"], r["traj_id"]))
        if not rows:
            continue
        if len(rows) <= n_per:
            pick = rows
        else:
            idx = np.linspace(0, len(rows) - 1, n_per, dtype=int)
            pick = [rows[i] for i in idx]
        trajs.extend(pick)
    write_json_atomic(out / "cohort.json", {
        "object_id": oid, "hash": HASH, "n_per_cstar": n_per,
        "available": {str(k): len(v) for k, v in buckets.items()},
        "trajs": trajs,
    })
    write_json_atomic(out / "collect.done.json", {"n": len(trajs)})


def _cohort(oid: str) -> list[dict]:
    return json.loads((_out(oid) / "cohort.json").read_text())["trajs"]


def _masks(oid: str, row: dict, k: int):
    blob = _load_npz(Path(row["npz"]))
    return _slice_k(blob["valid"], blob["drag_valid"], k)


def _verify_cfg():
    lam_rg, lam_sw = prior_lambdas(LAM)
    return RepairConfig(
        weights=ProposalWeights(lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0),
        mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        tau_joint=float(np.deg2rad(17.2)), family_joints=(0, 2, 4),
    )


def _live_pack(oid: str):
    robot, obj, gmap_all, _, fs, rm = _load_robot_and_object(oid)
    man = load_grasp_manifest(oid)
    idxs = list(man["G20_indices"])
    gmap = {i: gmap_all[g] for i, g in enumerate(idxs)}
    gids = list(range(len(idxs)))
    mi = ModeIndex(num_grasps=len(gids), num_families=8)
    return robot, obj, gmap, gids, fs, rm, mi, _verify_cfg()


def _row_pose(row, pack):
    blob = _load_npz(Path(row["npz"]))
    se2 = np.asarray(blob["se2"], dtype=np.float64)
    if "pos0" in blob and "rot0" in blob:
        pos = np.asarray(blob["pos0"])
        rot = np.asarray(blob["rot0"])
    else:
        sid = int(blob["stable_idx"]) if "stable_idx" in blob else 0
        pos, rot = _pos0_rot0_for_start(blob["start"], pack[4][sid][0], pack[4][sid][1], pack[5])
    return se2, pos, rot


def grasp(oid: str) -> None:
    out = _out(oid)
    ckpt = JsonlResume(out / "grasp.jsonl", ("traj_id", "catalog"), config_hash=HASH, resume=True)
    for row in _cohort(oid):
        for name, k, dup in (("G10", 10, False), ("G20", 20, False), ("G40", 40, False), ("G20_dup", 20, True)):
            if ckpt.has(row["traj_id"], name):
                continue
            _hb(oid, "grasp", traj=row["traj_id"], catalog=name)
            sl = _masks(oid, row, k)
            if sl is None:
                continue
            v, d = sl
            if dup:
                v, d = dup_catalog(v, d)
                k = 40
            sc = scores_from_masks(v, d, k)
            rec = {"traj_id": row["traj_id"], "catalog": name, "c_star_ref": row["c_star_g20"],
                   "n_disjoint": n_disjoint(v, d, k), **sc, "config_hash": HASH}
            ckpt.commit(rec)
    write_json_atomic(out / "grasp.done.json", {"n": len(ckpt.rows)})


def robust(oid: str) -> None:
    out = _out(oid)
    ckpt = JsonlResume(out / "robust.jsonl", ("traj_id",), config_hash=HASH, resume=True)
    for row in _cohort(oid):
        if ckpt.has(row["traj_id"]):
            continue
        _hb(oid, "robust", traj=row["traj_id"])
        v, d = _masks(oid, row, 20)
        sc = scores_from_masks(v, d, 20)
        rec = {"traj_id": row["traj_id"], "c_star_ref": row["c_star_g20"],
               "n_disjoint": n_disjoint(v, d, 20), **sc, "config_hash": HASH}
        rng0 = np.random.default_rng(_seed(oid, row["traj_id"]))
        for kind, drop_fn in (("node", drop_nodes), ("edge", drop_edges)):
            for frac in DROP:
                keep_c, keep_any = 0, 0
                for i in range(N_DROP):
                    rng = np.random.default_rng(_seed(oid, row["traj_id"], kind, frac, i))
                    if kind == "node":
                        vv, dd = drop_fn(v, frac, rng), d
                    else:
                        vv, dd = v, drop_fn(d, frac, rng)
                    c = cstar_only(vv, dd, 20)
                    if _finite(c):
                        keep_any += 1
                        if int(c) == int(row["c_star_g20"]):
                            keep_c += 1
                rec[f"R_conn_{kind}_{frac:g}"] = keep_any / N_DROP
                rec[f"R_cstar_{kind}_{frac:g}"] = keep_c / N_DROP
        rec["rng_probe"] = int(rng0.integers(0, 1_000_000))
        ckpt.commit(rec)
    write_json_atomic(out / "robust.done.json", {"n": len(ckpt.rows)})


def _live_one(pack, se2, pos, rot):
    robot, obj, gmap, gids, _, _, mi, cfg = pack
    hres, inputs = verify_se2_with_inputs(
        robot, obj, gmap, gids, se2,
        torch.as_tensor(pos, dtype=torch.float32),
        torch.as_tensor(rot, dtype=torch.float32),
        mi, cfg,
    )
    v = inputs.valid.detach().cpu().numpy().astype(bool)
    d = inputs.drag_valid.detach().cpu().numpy().astype(bool)
    sc = scores_from_masks(v, d, 20)
    sc["hgdp_c_star"] = None if hres.c_star is None else float(hres.c_star)
    sc["hgdp_j"] = None if hres.j_shgdp is None else float(hres.j_shgdp)
    return sc, v, d


def resolution(oid: str, recycle_after: int) -> int:
    out = _out(oid)
    mask_dir = out / "res_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    ckpt = JsonlResume(out / "resolution.jsonl", ("traj_id", "M"), config_hash=HASH, resume=True)
    need = [(r, m) for r in _cohort(oid) for m in M_GRID if not ckpt.has(r["traj_id"], m)]
    if not need:
        write_json_atomic(out / "resolution.done.json", {"n": len(ckpt.rows)})
        return 0
    pack = _live_pack(oid)
    n_new = 0
    for row, m in need:
        _hb(oid, "resolution", traj=row["traj_id"], M=m)
        se2, pos, rot = _row_pose(row, pack)
        se2_m = resample_se2(se2, m)
        cache = mask_dir / f"{row['traj_id']}_M{m}.npz"
        if cache.is_file():
            z = np.load(cache)
            sc = scores_from_masks(z["valid"], z["drag_valid"], 20)
        else:
            sc, v, d = _live_one(pack, se2_m, pos, rot)
            np.savez_compressed(cache, valid=v, drag_valid=d, se2=se2_m)
            n_new += 1
        ckpt.commit({
            "traj_id": row["traj_id"], "M": int(m), "c_star_ref": row["c_star_g20"],
            "n_src": row["n_waypoints"], **sc, "config_hash": HASH,
        })
        if n_new >= recycle_after:
            return RECYCLE
    write_json_atomic(out / "resolution.done.json", {"n": len(ckpt.rows)})
    return 0


def perturb(oid: str, recycle_after: int) -> int:
    out = _out(oid)
    mask_dir = out / "pert_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    ckpt = JsonlResume(out / "perturb.jsonl", ("traj_id", "sig_xy", "rep"), config_hash=HASH, resume=True)
    need = [
        (r, s, i) for r in _cohort(oid) for s in SIG_XY for i in range(N_PERT)
        if not ckpt.has(r["traj_id"], s, i)
    ]
    if not need:
        write_json_atomic(out / "perturb.done.json", {"n": len(ckpt.rows)})
        return 0
    pack = _live_pack(oid)
    n_new = 0
    for row, sig, i in need:
        _hb(oid, "perturb", traj=row["traj_id"], sig=sig, rep=i)
        cache = mask_dir / f"{row['traj_id']}_s{sig:g}_r{i}.npz"
        if cache.is_file():
            z = np.load(cache)
            sc = scores_from_masks(z["valid"], z["drag_valid"], 20)
            c = sc["c_star"]
        else:
            se2, pos, rot = _row_pose(row, pack)
            rng = np.random.default_rng(_seed(oid, row["traj_id"], sig, i))
            se2_p = perturb_se2(se2, sig, 10.0 * sig, rng)
            sc, v, d = _live_one(pack, se2_p, pos, rot)
            np.savez_compressed(cache, valid=v, drag_valid=d, se2=se2_p)
            c = sc["c_star"]
            n_new += 1
        ckpt.commit({
            "traj_id": row["traj_id"], "sig_xy": float(sig), "rep": int(i),
            "c_star_ref": row["c_star_g20"],
            "kept_conn": bool(_finite(c)),
            "kept_cstar": bool(_finite(c) and int(c) == int(row["c_star_g20"])),
            **sc, "config_hash": HASH,
        })
        if n_new >= recycle_after:
            return RECYCLE
    write_json_atomic(out / "perturb.done.json", {"n": len(ckpt.rows)})
    return 0


def _mean(xs):
    xs = [float(x) for x in xs if _finite(x)]
    return None if not xs else float(np.mean(xs))


def _rho(xs, ys):
    from scipy.stats import spearmanr
    a, b = [], []
    for x, y in zip(xs, ys):
        if _finite(x) and _finite(y):
            a.append(float(x))
            b.append(float(y))
    if len(a) < 3:
        return None
    return float(spearmanr(a, b).correlation)


def summarize(oid: str) -> None:
    out = _out(oid)
    grasp_rows = [json.loads(l) for l in (out / "grasp.jsonl").read_text().splitlines() if l.strip()]
    rob_rows = [json.loads(l) for l in (out / "robust.jsonl").read_text().splitlines() if l.strip()]
    res_rows = [json.loads(l) for l in (out / "resolution.jsonl").read_text().splitlines() if l.strip()] if (out / "resolution.jsonl").is_file() else []
    pert_rows = [json.loads(l) for l in (out / "perturb.jsonl").read_text().splitlines() if l.strip()] if (out / "perturb.jsonl").is_file() else []
    qs = ("Q_all", "Q_min", "Q_avg", "Q_loc", "Q_prior")
    by_cat = {}
    for r in grasp_rows:
        by_cat.setdefault(r["catalog"], []).append(r)
    grasp_sum = {c: {q: _mean(r[q] for r in rs) for q in qs} for c, rs in by_cat.items()}
    res_sum = {}
    for m in M_GRID:
        rs = [r for r in res_rows if int(r["M"]) == m]
        res_sum[str(m)] = {q: _mean(r[q] for r in rs) for q in qs}
    robust_rho = {}
    for q in qs:
        robust_rho[q] = {
            f"{kind}_{frac:g}": _rho([r[q] for r in rob_rows], [r[f"R_conn_{kind}_{frac:g}"] for r in rob_rows])
            for kind in ("node", "edge") for frac in DROP
        }
    pert_sum = {}
    for s in SIG_XY:
        rs = [r for r in pert_rows if float(r["sig_xy"]) == float(s)]
        pert_sum[str(s)] = {
            "R_conn": _mean(float(r["kept_conn"]) for r in rs),
            "R_cstar": _mean(float(r["kept_cstar"]) for r in rs),
        }
        for q in qs:
            pert_sum[str(s)][f"rho_{q}"] = _rho(
                [r[q] for r in rob_rows],
                [
                    _mean(float(p["kept_conn"]) for p in rs if p["traj_id"] == r["traj_id"])
                    for r in rob_rows
                ],
            )
    write_json_atomic(out / "summary.json", {
        "object_id": oid, "hash": HASH,
        "n_grasp": len(grasp_rows), "n_robust": len(rob_rows),
        "n_resolution": len(res_rows), "n_perturb": len(pert_rows),
        "grasp": grasp_sum, "resolution": res_sum,
        "robust_rho_vs_R_conn": robust_rho, "perturb": pert_sum,
    })
    write_json_atomic(out / "summarize.done.json", {"ok": True})


def run(oid: str, stage: str, n_per: int, recycle_after: int) -> int:
    _out(oid).mkdir(parents=True, exist_ok=True)
    _hb(oid, stage, start=True)
    if stage == "collect":
        collect(oid, n_per)
    elif stage == "grasp":
        grasp(oid)
    elif stage == "robust":
        robust(oid)
    elif stage == "resolution":
        return resolution(oid, recycle_after)
    elif stage == "perturb":
        return perturb(oid, recycle_after)
    elif stage == "summarize":
        summarize(oid)
    elif stage == "all":
        collect(oid, n_per)
        grasp(oid)
        robust(oid)
        rc = resolution(oid, recycle_after)
        if rc == RECYCLE:
            return rc
        rc = perturb(oid, recycle_after)
        if rc == RECYCLE:
            return rc
        summarize(oid)
    else:
        raise ValueError(stage)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--stage", default="all",
                    choices=("collect", "grasp", "robust", "resolution", "perturb", "summarize", "all"))
    ap.add_argument("--n-per-cstar", type=int, default=10)
    ap.add_argument("--recycle-after", type=int, default=6)
    args = ap.parse_args()
    rc = run(args.object_id, args.stage, args.n_per_cstar, args.recycle_after)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
