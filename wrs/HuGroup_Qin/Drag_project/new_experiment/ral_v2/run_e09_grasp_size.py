"""Grasp-set size sensitivity: nested G10⊂G20⊂G30⊂G40, ESDP-CMA only."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import annotate_row, write_json
from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.objects import get_object
from new_experiment.core.mode_index import action_matrix
from new_experiment.ral_v2.refinement_run import (
    _load_s_max,
    _prepare_task,
    _score_ctrl,
    load_e02_sum_scales,
    run_trial,
)

ensure_pythonpath()

SUBSETS = ("G10", "G20", "G30", "G40")
METHOD = "cma_j_esdp"
HARD_CAP = 10
RECYCLE = 75


def _finite_c(c) -> float:
    if c is None:
        return float("inf")
    v = float(c)
    return v if math.isfinite(v) else float("inf")


def _bucket(c: float) -> str:
    if not math.isfinite(c):
        return "fail"
    if c == 0.0:
        return "zero"
    return "mid"


def _j_esdp0(prepared) -> float:
    rcfg = prepared["rcfg"]
    A = action_matrix(
        prepared["mode_index"], rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64,
    )
    terms, _ = _score_ctrl(
        prepared["ctrl0"].numpy(), prepared["ctrl0"], prepared["cost_fn"], A,
        prepared["weights"], rcfg, prepared["interior_mask"], prepared["mode_index"],
    )
    return float(terms.j_pr)


def _j_esdp_out(out: dict) -> float | None:
    sid = out.get("selected_id")
    for v in out.get("verified") or []:
        if v.get("candidate_id") == sid:
            jp = v.get("j_pr")
            if jp is not None and math.isfinite(float(jp)):
                return float(jp)
    return None


def _task_ids(object_id: str) -> list[tuple[str, str]]:
    cohorts = json.loads((RAL_V2_ROOT / object_id / "cohorts.json").read_text())
    out, seen = [], set()
    for key in ("refinement_test", "repair_test"):
        for tid in cohorts.get(key) or []:
            if tid in seen:
                continue
            seen.add(tid)
            out.append((key, tid))
    return out


def run_object(object_id: str, *, max_new: int, n_seeds: int, resume: bool) -> int:
    cfg = load_config(
        str(Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{object_id}.yaml"),
        data_mode="full",
    )
    out_dir = RAL_V2_ROOT / object_id / "results" / "e09_grasp_size"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = _task_ids(object_id)
    seeds = list(cfg.proposal.seeds)[:n_seeds]
    s_max = _load_s_max(object_id, None)
    scales_sum = load_e02_sum_scales(object_id)
    spec = get_object(object_id)
    gman = load_grasp_manifest(object_id)
    robot, obj_cmodel, grasp_by_id_all, _, _, _ = _load_robot_and_object(object_id)
    fa_rt, h_e, t_e = load_calibrated_runtime(cfg.paths.family_aware_checkpoint, torch.device(cfg.device))
    feat40 = torch.as_tensor(load_grasp_features(str(spec.grasp_fps40_path)), dtype=torch.float32)
    bank = RAL_V2_ROOT / object_id / "straight_bank"
    ckpt = JsonlResume(
        out_dir / "trials.jsonl",
        ("object_id", "grasp_subset", "task_id", "seed"),
        config_hash=cfg.config_hash, resume=resume,
    )
    n_new = 0
    for subset in SUBSETS:
        idxs = subset_indices(gman, subset)
        grasp_by_id = {i: grasp_by_id_all[g] for i, g in enumerate(idxs)}
        grasp_ids = list(range(len(idxs)))
        feat = feat40[idxs]
        for split, tid in tasks:
            npz = dict(np.load(bank / f"{tid}.npz", allow_pickle=False))
            se2 = np.asarray(npz["se2"], dtype=np.float64)
            pos0 = torch.as_tensor(npz["pos0"], dtype=torch.float32)
            rot0 = torch.as_tensor(npz["rot0"], dtype=torch.float32)
            env_pack = {
                "robot": robot, "obj_cmodel": obj_cmodel, "grasp_by_id": grasp_by_id,
                "grasp_ids": grasp_ids, "fa_rt": fa_rt, "h_e": h_e, "t_e": t_e,
                "go_rt": None, "go_h_e": None, "go_t_e": None,
                "grasp_feat_sub": feat, "object_radius": float(spec.object_radius),
                "pos0": pos0, "rot0": rot0,
            }
            prepared = None
            jes0 = None
            init_hgdp_s = None
            for seed in seeds:
                if ckpt.has(object_id, subset, tid, seed):
                    continue
                if n_new >= max_new:
                    _write_summary(out_dir, object_id, ckpt.rows)
                    return RECYCLE
                if prepared is None:
                    t_init = time.perf_counter()
                    prepared = _prepare_task(
                        env_pack, cfg, METHOD, se2, s_max, scales_sum, lambda_opt=0.25,
                    )
                    prepared["hard_cap"] = HARD_CAP
                    init_hgdp_s = time.perf_counter() - t_init
                    jes0 = _j_esdp0(prepared)
                c_in = _finite_c(prepared["c_star0"])
                if c_in == 0.0:
                    row = {
                        "object_id": object_id, "grasp_subset": subset, "split": split,
                        "task_id": tid, "seed": int(seed), "method": METHOD,
                        "ran_opt": False,
                        "c_in": 0.0, "c_out": 0.0,
                        "in_bucket": "zero", "out_bucket": "zero",
                        "j_in": float(prepared["j0"]), "j_out": float(prepared["j0"]),
                        "j_esdp_in": jes0, "j_esdp_out": jes0,
                        "n_hgdp_init": 1, "n_hgdp_opt": 0, "n_hgdp": 1,
                        "n_esdp": 0, "n_soft": 0,
                        "init_hgdp_s": float(init_hgdp_s),
                        "esdp_time_s": 0.0, "hgdp_opt_s": 0.0,
                        "opt_time_s": 0.0,
                        "runtime_s": float(init_hgdp_s),
                        "soft_runtime_s": 0.0, "hard_runtime_s": 0.0,
                    }
                else:
                    out = run_trial(env_pack, prepared, METHOD, int(seed))
                    c_out = _finite_c(out["hres"].c_star) if out["hres"].hard_pass else float("inf")
                    n_hgdp = int(out["n_hgdp"])
                    n_esdp = int(out["n_soft"])
                    row = {
                        "object_id": object_id, "grasp_subset": subset, "split": split,
                        "task_id": tid, "seed": int(seed), "method": METHOD,
                        "ran_opt": True,
                        "c_in": c_in, "c_out": c_out,
                        "in_bucket": _bucket(c_in), "out_bucket": _bucket(c_out),
                        "j_in": float(out["j0"]),
                        "j_out": float(out["hres"].j_shgdp) if math.isfinite(c_out) else None,
                        "j_esdp_in": jes0, "j_esdp_out": _j_esdp_out(out),
                        "n_hgdp_init": 1, "n_hgdp_opt": max(n_hgdp - 1, 0),
                        "n_hgdp": n_hgdp, "n_esdp": n_esdp, "n_soft": n_esdp,
                        "init_hgdp_s": float(init_hgdp_s),
                        "esdp_time_s": float(out["proposal_runtime_s"]),
                        "hgdp_opt_s": float(out["hard_runtime_s"]),
                        "opt_time_s": float(out["runtime"]),
                        "runtime_s": float(init_hgdp_s) + float(out["runtime"]),
                        "soft_runtime_s": float(out["proposal_runtime_s"]),
                        "hard_runtime_s": float(out["hard_runtime_s"]),
                    }
                print(
                    f"[e09] {object_id} {subset} {tid} seed={seed} "
                    f"{row['in_bucket']}->{row['out_bucket']} t={row['runtime_s']:.1f}s",
                    flush=True,
                )
                ckpt.commit(annotate_row(row, config_hash=cfg.config_hash))
                n_new += 1
    _write_summary(out_dir, object_id, ckpt.rows)
    return 0


def _write_summary(out_dir: Path, object_id: str, rows: list[dict]) -> None:
    by = {}
    for r in rows:
        by.setdefault(r["grasp_subset"], []).append(r)
    summary = {"object_id": object_id, "by_subset": {}}
    for sub in SUBSETS:
        rs = by.get(sub) or []
        n = len(rs)
        if n == 0:
            summary["by_subset"][sub] = {"n": 0}
            continue
        n_ref = sum(1 for r in rs if r["in_bucket"] == "mid")
        n_rep = sum(1 for r in rs if r["in_bucket"] == "fail")
        r_ref = (
            sum(
                1 for r in rs
                if r["in_bucket"] == "mid" and _finite_c(r["c_out"]) < _finite_c(r["c_in"])
            ) / n_ref if n_ref else None
        )
        r_rep = (
            sum(
                1 for r in rs
                if r["in_bucket"] == "fail" and math.isfinite(_finite_c(r["c_out"]))
            ) / n_rep if n_rep else None
        )

        def frac(key, bucket):
            return sum(1 for r in rs if r[key] == bucket) / n

        opt = [r for r in rs if r.get("ran_opt")]
        jes = [
            float(r["j_esdp_out"]) for r in rs
            if r.get("j_esdp_out") is not None and math.isfinite(float(r["j_esdp_out"]))
        ]
        one_per_task = {}
        for r in rs:
            one_per_task.setdefault(r["task_id"], r)
        inits = list(one_per_task.values())
        summary["by_subset"][sub] = {
            "n": n, "n_refinement": n_ref, "n_repair": n_rep,
            "n_opt": len(opt),
            "in_zero": frac("in_bucket", "zero"),
            "in_mid": frac("in_bucket", "mid"),
            "in_fail": frac("in_bucket", "fail"),
            "out_zero": frac("out_bucket", "zero"),
            "out_mid": frac("out_bucket", "mid"),
            "out_fail": frac("out_bucket", "fail"),
            "R_ref": r_ref, "R_repair": r_rep,
            "mean_init_hgdp_s": float(np.mean([r.get("init_hgdp_s", 0.0) for r in inits])) if inits else 0.0,
            "mean_n_hgdp_init": 1.0,
            "mean_n_hgdp_opt": float(np.mean([r.get("n_hgdp_opt", 0) for r in opt])) if opt else 0.0,
            "mean_hgdp_opt_s": float(np.mean([r.get("hgdp_opt_s", r.get("hard_runtime_s", 0.0)) for r in opt])) if opt else 0.0,
            "mean_n_esdp": float(np.mean([r.get("n_esdp", r.get("n_soft", 0)) for r in opt])) if opt else 0.0,
            "mean_esdp_time_s": float(np.mean([r.get("esdp_time_s", r.get("soft_runtime_s", 0.0)) for r in opt])) if opt else 0.0,
            "mean_opt_time_s": float(np.mean([r.get("opt_time_s", r["runtime_s"]) for r in opt])) if opt else 0.0,
            "mean_j_esdp": float(np.mean(jes)) if jes else None,
        }
    g20 = summary["by_subset"].get("G20") or {}
    g40 = summary["by_subset"].get("G40") or {}
    summary["g20_opt_vs_g40_straight"] = {
        "g20_out_zero": g20.get("out_zero"),
        "g40_in_zero": g40.get("in_zero"),
        "g20_out_fail": g20.get("out_fail"),
        "g40_in_fail": g40.get("in_fail"),
        "note": "compare after the run; do not claim cheaper a priori",
    }
    summary["nested_cstar"] = _nested_cstar(rows)
    write_json(out_dir / "e09_summary.json", summary)


def _nested_cstar(rows: list[dict]) -> dict:
    """Straight-line C* should be monotone under nested grasp sets."""
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task_id"], {})[r["grasp_subset"]] = _finite_c(r.get("c_in"))
    order = list(SUBSETS)
    n_ok = n_bad = 0
    for tid, d in by_task.items():
        if any(s not in d for s in order):
            continue
        vals = [d[s] for s in order]
        ok = all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
        n_ok += int(ok)
        n_bad += int(not ok)
    return {"n_complete_tasks": n_ok + n_bad, "n_monotone": n_ok, "n_violate": n_bad}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--max-new", type=int, default=5)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    raise SystemExit(run_object(
        args.object_id, max_new=args.max_new, n_seeds=args.n_seeds, resume=args.resume,
    ))


if __name__ == "__main__":
    main()
