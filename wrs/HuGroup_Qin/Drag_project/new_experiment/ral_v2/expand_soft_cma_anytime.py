"""Offline Soft-CMA anytime: verify J_esdp-ranked eligible up to H=110 HG-DP."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.results_io import write_json
from new_experiment.core.bspline import resample_once
from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features
from new_experiment.core.repair_v2 import _verify_se2
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.refinement_run import (
    HARD_H,
    _atomic_write_json,
    _curve_vs_h,
    _load_s_max,
    _prepare_task,
    load_e02_sum_scales,
)

ensure_pythonpath()

DEFAULT_METHOD = "cma_j_esdp"
ANYTIME_H = 110


def _ranked_eligible(soft: list[dict]) -> list[dict]:
    kept = [s for s in soft if s.get("eligible")]
    kept.sort(key=lambda x: (float(x["j_pr"]), str(x["candidate_id"])))
    return kept


def _expand_one(
    env_pack, cfg, scales_sum, s_max, results: Path, row: dict,
    max_h: int, method: str,
) -> dict:
    split, task_id, seed = row["split"], row["task_id"], int(row["seed"])
    rel_json = Path(row["candidate_json"])
    rel_npz = Path(row["candidate_npz"])
    blob = json.loads((results / rel_json).read_text())
    soft = list(blob["soft"])
    ranked_all = _ranked_eligible(soft)
    target_h = min(int(max_h), len(ranked_all))
    if int(blob.get("anytime_H") or 0) >= target_h and blob.get("verified_anytime"):
        return {"status": "skip", "task_id": task_id, "seed": seed, "anytime_H": int(blob["anytime_H"])}
    ranked = ranked_all[: target_h]
    arrays = dict(np.load(results / rel_npz, allow_pickle=False))
    soft_ctrl = np.asarray(arrays["soft_ctrl"], dtype=np.float64)
    id_to_i = {s["candidate_id"]: i for i, s in enumerate(soft)}
    verified0 = {v["candidate_id"]: v for v in blob.get("verified") or []}
    verified_any = {v["candidate_id"]: v for v in blob.get("verified_anytime") or []}

    bank = RAL_V2_ROOT / row["object_id"] / "straight_bank"
    npz = dict(np.load(bank / f"{task_id}.npz", allow_pickle=False))
    se2_line = np.asarray(npz["se2"], dtype=np.float64)
    env_pack = {
        **env_pack,
        "pos0": torch.as_tensor(npz["pos0"], dtype=torch.float32),
        "rot0": torch.as_tensor(npz["rot0"], dtype=torch.float32),
    }
    prepared = _prepare_task(env_pack, cfg, method, se2_line, s_max, scales_sum)
    rcfg = prepared["rcfg"]
    mode_index = prepared["mode_index"]
    c0, j0 = prepared["c_star0"], prepared["j0"]
    h0 = prepared["h0"]

    def verify(se2):
        return _verify_se2(
            env_pack["robot"], env_pack["obj_cmodel"], env_pack["grasp_by_id"], env_pack["grasp_ids"],
            se2, env_pack["pos0"], env_pack["rot0"], mode_index, rcfg, check_mode="full_diagnostic",
        )

    tau0_v = {
        "candidate_id": "tau0",
        "fingerprint": verified0["tau0"]["fingerprint"],
        "j_pr": float("nan"),
        "j_dev": 0.0,
        "c_star": float(c0),
        "j_shgdp": float(j0),
        "hard_pass": bool(h0.hard_pass),
        "n_rg_star": h0.n_rg_star,
        "n_sw_star": h0.n_sw_star,
        "shortlist": False,
        "hard_runtime_s": 0.0,
    }
    out_verified = [tau0_v]
    hard_times = []
    n_new = 0
    for rank, s in enumerate(ranked, start=1):
        cid = s["candidate_id"]
        reuse = verified_any.get(cid) or verified0.get(cid)
        if reuse is not None and "c_star" in reuse:
            v = dict(reuse)
            v["shortlist"] = rank <= 10
            v["H_index"] = rank
            if "hard_runtime_s" not in v:
                v["hard_runtime_s"] = float("nan")
            out_verified.append(v)
            hard_times.append(float(v.get("hard_runtime_s", float("nan"))))
            continue
        i = id_to_i[cid]
        ctrl = soft_ctrl[i]
        t1 = time.perf_counter()
        se2 = np.asarray(resample_once(ctrl, **rcfg.resample_kwargs, degree=rcfg.degree).se2, dtype=np.float64)
        h = verify(se2)
        dt = time.perf_counter() - t1
        v = {
            "candidate_id": cid,
            "fingerprint": s["fingerprint"],
            "j_pr": float(s["j_pr"]),
            "j_dev": float(s["j_dev"]),
            "c_star": float(h.c_star),
            "j_shgdp": float(h.j_shgdp),
            "hard_pass": bool(h.hard_pass),
            "n_rg_star": h.n_rg_star,
            "n_sw_star": h.n_sw_star,
            "shortlist": rank <= 10,
            "H_index": rank,
            "hard_runtime_s": float(dt),
        }
        out_verified.append(v)
        hard_times.append(float(dt))
        n_new += 1

    n_cand = len(out_verified) - 1
    curve_h = _curve_vs_h(lambda h: out_verified[: 1 + min(h, n_cand)], c0, j0)
    base = float(row.get("proposal_runtime_s", 0.0)) + float(row.get("shortlist_runtime_s", 0.0))
    # Fill missing reused hard times with mean of measured new/known finite times.
    finite = [t for t in hard_times if np.isfinite(t)]
    fill = float(np.mean(finite)) if finite else float(row.get("hard_runtime_s", 0.0)) / max(1, min(10, n_cand))
    hard_times = [fill if not np.isfinite(t) else t for t in hard_times]
    cum = np.cumsum(hard_times) if hard_times else np.asarray([], dtype=np.float64)
    rt_hs, rt_vals = [], []
    for h in HARD_H:
        hh = min(int(h), n_cand)
        rt_hs.append(int(h))
        rt_vals.append(base + (float(cum[hh - 1]) if hh > 0 else 0.0))
    blob["verified_anytime"] = out_verified
    blob["curve_h"] = curve_h
    blob["curve_runtime"] = {"H": rt_hs, "runtime_s": rt_vals}
    blob["anytime_H"] = int(min(max_h, n_cand))
    blob["anytime_n_new_verify"] = int(n_new)
    _atomic_write_json(results / rel_json, blob)
    return {
        "status": "ok",
        "task_id": task_id,
        "seed": seed,
        "n_new": n_new,
        "n_cand": n_cand,
        "curve_h_R0": curve_h["R0"],
        "curve_runtime_s": rt_vals,
    }


def run(
    object_id: str,
    split: str,
    results: Path | None,
    max_h: int,
    max_tasks: int | None,
    method: str = DEFAULT_METHOD,
    max_new: int | None = 3,
) -> None:
    results = Path(results) if results else RAL_V2_ROOT / object_id / "results" / "RAL_E03_matched_v3"
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    cfg = load_config(str(cfg_path), data_mode="full")
    s_max = _load_s_max(object_id, None)
    scales_sum = load_e02_sum_scales(object_id)
    spec = get_object(object_id)
    gman = load_grasp_manifest(object_id)
    subset = list(gman[f"{cfg.grasp_subset}_indices"])
    robot, obj_cmodel, grasp_by_id_all, _, _, _ = _load_robot_and_object(object_id)
    grasp_by_id = {i: grasp_by_id_all[g] for i, g in enumerate(subset)}
    grasp_ids = list(range(len(subset)))
    fa_rt, h_e, t_e = load_calibrated_runtime(cfg.paths.family_aware_checkpoint, torch.device(cfg.device))
    go_rt = go_h_e = go_t_e = None
    if Path(cfg.paths.grasp_only_checkpoint).is_file():
        go_rt, go_h_e, go_t_e = load_calibrated_runtime(
            cfg.paths.grasp_only_checkpoint, torch.device(cfg.device),
        )
    grasp_feat = torch.as_tensor(load_grasp_features(str(spec.grasp_fps40_path)), dtype=torch.float32)
    env_pack = {
        "robot": robot,
        "obj_cmodel": obj_cmodel,
        "grasp_by_id": grasp_by_id,
        "grasp_ids": grasp_ids,
        "fa_rt": fa_rt, "h_e": h_e, "t_e": t_e,
        "go_rt": go_rt, "go_h_e": go_h_e, "go_t_e": go_t_e,
        "grasp_feat_sub": grasp_feat[subset],
        "object_radius": float(cfg.object_radius),
    }
    rows = [json.loads(l) for l in (results / "trials.jsonl").read_text().splitlines() if l.strip()]
    rows = [
        r for r in rows
        if r["method"] == method and r["object_id"] == object_id
    ]
    if split != "all":
        key = "refinement_calibration" if split == "calibration" else "refinement_test"
        rows = [r for r in rows if r["split"] == key]
    rows.sort(key=lambda r: (r["split"], r["task_id"], int(r["seed"])))
    if max_tasks is not None:
        rows = rows[: int(max_tasks)]
    log_path = results / "expand_soft_anytime.jsonl"
    done = 0
    n_work = 0
    recycled = False
    for i, row in enumerate(rows):
        t0 = time.perf_counter()
        info = _expand_one(
            env_pack, cfg, scales_sum, s_max, results, row,
            max_h=max_h, method=method,
        )
        info["i"] = i
        info["n"] = len(rows)
        info["dt_s"] = time.perf_counter() - t0
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(info) + "\n")
        done += 1
        print(json.dumps(info), flush=True)
        if info.get("status") == "ok":
            n_work += 1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if max_new is not None and n_work >= int(max_new):
            recycled = True
            print(f"[recycle] max_new={max_new}; exit for fresh process", flush=True)
            break
    write_json(
        results / "expand_soft_anytime_done.json",
        {
            "n": done, "n_work": n_work, "split": split, "max_h": max_h,
            "method": method, "recycled": recycled,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--split", default="test", choices=["test", "calibration", "all"])
    ap.add_argument("--results", default="")
    ap.add_argument("--max-h", type=int, default=ANYTIME_H)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--method", default=DEFAULT_METHOD)
    ap.add_argument("--max-new", type=int, default=3, help="recycle process after this many real expands")
    args = ap.parse_args()
    run(
        args.object_id, args.split, Path(args.results) if args.results else None,
        args.max_h, args.max_tasks, method=args.method, max_new=args.max_new,
    )


if __name__ == "__main__":
    main()
