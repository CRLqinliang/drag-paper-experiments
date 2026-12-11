"""Soft-CMA diagnostics: J_esdp landscape + calibration search pilots."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.results_io import write_json
from new_experiment.common.workspace_bounds import EBM_HARD_BOUNDS, project_control_xy
from new_experiment.core.bspline import resample_once
from new_experiment.core.cmaes_baseline import run_cmaes_surrogate_fixed110
from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features
from new_experiment.core.mode_index import action_matrix
from new_experiment.core.repair_v2 import _verify_se2
from new_experiment.experiments.cal_joint.e04_pareto_lib import ctrl_fingerprint
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.refinement_run import (
    _select_j_shgdp,
    _load_s_max,
    _prepare_task,
    _score_ctrl,
    _score_ctrl_batch,
    _soft_filter_shortlist,
    _terms_dict,
    load_e02_sum_scales,
)

ensure_pythonpath()

METHOD = "cma_j_esdp"


def _env(object_id: str):
    cfg = load_config(
        str(Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{object_id}.yaml"),
        data_mode="full",
    )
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
    return {
        "cfg": cfg, "s_max": s_max, "scales_sum": scales_sum, "spec": spec,
        "robot": robot, "obj_cmodel": obj_cmodel, "grasp_by_id": grasp_by_id,
        "grasp_ids": grasp_ids, "fa_rt": fa_rt, "h_e": h_e, "t_e": t_e,
        "go_rt": go_rt, "go_h_e": go_h_e, "go_t_e": go_t_e,
        "grasp_feat_sub": grasp_feat[subset], "object_radius": float(cfg.object_radius),
    }


def _task_env(base, object_id: str, task_id: str):
    npz = dict(np.load(RAL_V2_ROOT / object_id / "straight_bank" / f"{task_id}.npz", allow_pickle=False))
    return {
        **base,
        "pos0": torch.as_tensor(npz["pos0"], dtype=torch.float32),
        "rot0": torch.as_tensor(npz["rot0"], dtype=torch.float32),
        "se2_line": np.asarray(npz["se2"], dtype=np.float64),
    }


def _interp_ctrl(a, b, t, interior_mask):
    out = np.asarray(a, dtype=np.float64).copy()
    out[interior_mask] = (1.0 - t) * a[interior_mask] + t * b[interior_mask]
    return project_control_xy(out, free_mask=interior_mask, bounds=EBM_HARD_BOUNDS)


def landscape(object_id: str, results: Path, out: Path, n_succ: int = 4, n_fail: int = 4, n_t: int = 11):
    base = _env(object_id)
    rows = [json.loads(l) for l in (results / "trials.jsonl").read_text().splitlines() if l.strip()]
    soft = [r for r in rows if r["method"] == METHOD and r["split"] == "refinement_test"]
    hard = {
        (r["task_id"], int(r["seed"])): r
        for r in rows if r["method"] == "cma_hard" and r["split"] == "refinement_test"
    }
    succ, fail = [], []
    for r in soft:
        blob = json.loads((results / r["candidate_json"]).read_text())
        lab = [v for v in (blob.get("verified_anytime") or blob.get("verified") or []) if v["candidate_id"] != "tau0"]
        c0 = [v for v in lab if bool(v.get("hard_pass")) and float(v.get("c_star", math.inf)) == 0.0]
        (succ if c0 else fail).append((r, blob, c0))

    def diversify(items, n):
        out, seen = [], set()
        for it in items:
            tid = it[0]["task_id"]
            if tid in seen:
                continue
            seen.add(tid)
            out.append(it)
            if len(out) >= n:
                break
        return out

    picks = [("succ", x) for x in diversify(succ, n_succ)] + [("fail", x) for x in diversify(fail, n_fail)]
    curves = []
    for kind, (r, blob, c0s) in picks:
        env = _task_env(base, object_id, r["task_id"])
        prepared = _prepare_task(env, base["cfg"], METHOD, env["se2_line"], base["s_max"], base["scales_sum"])
        rcfg, ctrl0, interior_mask = prepared["rcfg"], prepared["ctrl0"].numpy(), prepared["interior_mask"]
        A = action_matrix(prepared["mode_index"], rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
        soft_ctrl = np.asarray(dict(np.load(results / r["candidate_npz"], allow_pickle=False))["soft_ctrl"])
        soft = blob["soft"]
        id_to_i = {s["candidate_id"]: i for i, s in enumerate(soft)}
        if kind == "succ":
            target_id = min(c0s, key=lambda v: (float(v["j_pr"]), v["candidate_id"]))["candidate_id"]
            target = soft_ctrl[id_to_i[target_id]]
            target_src = "soft_c0"
        else:
            # Prefer a hard-verified C*=0 on the same task; else use best soft score.
            target_src = "soft_best"
            target = soft_ctrl[int(np.argmin([float(s["j_pr"]) for s in soft]))]
            href = hard.get((r["task_id"], int(r["seed"])))
            if href is not None:
                hb = json.loads((results / href["candidate_json"]).read_text())
                hc0 = [
                    c for c in (hb.get("hard") or [])
                    if bool(c.get("hard_pass")) and float(c.get("c_star", math.inf)) == 0.0
                ]
                if hc0 and "hard_ctrl" in dict(np.load(results / href["candidate_npz"], allow_pickle=False)):
                    arrays = dict(np.load(results / href["candidate_npz"], allow_pickle=False))
                    chosen = min(hc0, key=lambda c: (float(c["j_shgdp"]), c["candidate_id"]))
                    idx = next(i for i, c in enumerate(hb["hard"]) if c["candidate_id"] == chosen["candidate_id"])
                    target = np.asarray(arrays["hard_ctrl"][idx], dtype=np.float64)
                    target_src = "hard_c0"
        ts = np.linspace(0.0, 1.0, n_t)
        xs, j_esdp, m0, m0_raw, m0_smooth, c_star, j_sh = [], [], [], [], [], [], []
        for t in ts:
            ctrl = _interp_ctrl(ctrl0, target, float(t), interior_mask)
            terms, resampled = _score_ctrl(
                ctrl, prepared["ctrl0"], prepared["cost_fn"], A, prepared["weights"],
                rcfg, interior_mask, prepared["mode_index"],
            )
            c, margin = prepared["cost_fn"].cost_and_margin(
                torch.as_tensor(resampled.se2, dtype=torch.float64)
            )
            bottleneck = 0.1 * (
                torch.logsumexp(margin / 0.1, dim=0)
                - math.log(margin.shape[0])
            )
            smooth = -0.5 * (
                torch.logsumexp(-bottleneck / 0.5, dim=0)
                - math.log(margin.shape[1])
            )
            h = _verify_se2(
                env["robot"], env["obj_cmodel"], env["grasp_by_id"], env["grasp_ids"],
                resampled.se2, env["pos0"], env["rot0"], prepared["mode_index"], rcfg,
                check_mode="full_diagnostic",
            )
            xs.append(float(t))
            j_esdp.append(float(terms.j_pr))
            m0.append(float(c.amax(dim=0).amin()))
            m0_raw.append(float(margin.amax(dim=0).amin()))
            m0_smooth.append(float(smooth))
            c_star.append(float(h.c_star) if math.isfinite(float(h.c_star)) else float("inf"))
            j_sh.append(float(h.j_shgdp) if math.isfinite(float(h.j_shgdp)) else float("inf"))
        curves.append({
            "kind": kind, "task_id": r["task_id"], "seed": int(r["seed"]),
            "target_src": target_src, "t": xs, "j_esdp": j_esdp, "m0": m0,
            "m0_raw": m0_raw, "m0_smooth": m0_smooth,
            "c_star": c_star, "j_shgdp": j_sh,
            "init_c_star": float(r["initial_c_star"]), "init_j_esdp": float(j_esdp[0]),
        })
        print(f"[landscape] {kind} {r['task_id'][:8]} seed={r['seed']} target={target_src} "
              f"J {j_esdp[0]:.3f}->{j_esdp[-1]:.3f} C* {c_star[0]}->{c_star[-1]}", flush=True)

    write_json(out / "landscape_curves.json", {"curves": curves})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for c in curves:
        color = "#d62728" if c["kind"] == "succ" else "#1f77b4"
        ls = "-" if c["target_src"] != "hard_c0" else "--"
        axes[0].plot(c["t"], c["j_esdp"], color=color, ls=ls, alpha=0.85)
        y = [0.0 if math.isfinite(v) and v == 0.0 else (1.0 if math.isfinite(v) else 2.0) for v in c["c_star"]]
        axes[1].plot(c["t"], y, color=color, ls=ls, alpha=0.85, marker="o", ms=3)
    axes[0].set_xlabel(r"interpolation $t$"); axes[0].set_ylabel(r"$J_{\rm esdp}$")
    axes[0].set_title("Soft score along ctrl0→target"); axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel(r"interpolation $t$"); axes[1].set_ylabel(r"$C^\star$ code (0 / >0 / inf)")
    axes[1].set_title("Hard release cost along same path"); axes[1].grid(True, alpha=0.3)
    axes[0].plot([], [], color="#d62728", label="succ→soft C0")
    axes[0].plot([], [], color="#1f77b4", label="fail→soft best / hard C0")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_landscape.png", dpi=160)
    fig.savefig(out / "fig_landscape.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for c in curves:
        color = "#d62728" if c["kind"] == "succ" else "#1f77b4"
        ls = "-" if c["target_src"] != "hard_c0" else "--"
        axes[0].plot(c["t"], c["m0"], color=color, ls=ls, alpha=0.85)
        y = [0.0 if math.isfinite(v) and v == 0.0 else (1.0 if math.isfinite(v) else 2.0) for v in c["c_star"]]
        axes[1].plot(c["t"], y, color=color, ls=ls, alpha=0.85, marker="o", ms=3)
    axes[0].set_xlabel(r"interpolation $t$"); axes[0].set_ylabel(r"$M_0$")
    axes[0].set_yscale("symlog", linthresh=1e-12)
    axes[0].set_title("Zero-release bottleneck"); axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel(r"interpolation $t$"); axes[1].set_ylabel(r"$C^\star$ code (0 / >0 / inf)")
    axes[1].set_title("Hard release cost along same path"); axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_landscape_m0.png", dpi=160)
    fig.savefig(out / "fig_landscape_m0.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    for c in curves:
        color = "#d62728" if c["kind"] == "succ" else "#1f77b4"
        ls = "-" if c["target_src"] != "hard_c0" else "--"
        axes[0].plot(c["t"], c["m0_raw"], color=color, ls=ls, alpha=0.85)
        axes[1].plot(c["t"], c["m0_smooth"], color=color, ls=ls, alpha=0.85)
        y = [0.0 if math.isfinite(v) and v == 0.0 else (1.0 if math.isfinite(v) else 2.0) for v in c["c_star"]]
        axes[2].plot(c["t"], y, color=color, ls=ls, alpha=0.85, marker="o", ms=3)
    axes[0].set_ylabel(r"$M_0^{\rm raw}$")
    axes[1].set_ylabel(r"$\widetilde M_0$")
    axes[2].set_ylabel(r"$C^\star$ code")
    for ax in axes:
        ax.set_xlabel(r"interpolation $t$")
        ax.grid(True, alpha=0.3)
    axes[0].set_title("Raw calibrated bottleneck")
    axes[1].set_title(r"Smooth bottleneck ($\tau_l=.1,\tau_u=.5$)")
    axes[2].set_title("Hard release cost")
    fig.tight_layout()
    fig.savefig(out / "fig_landscape_m0_raw.png", dpi=160)
    fig.savefig(out / "fig_landscape_m0_raw.pdf")
    plt.close(fig)
    print("wrote", out / "fig_landscape.png")


def _run_soft_variant(
    env, prepared, *, seed: int, sigma0: float, popsize: int, n_updates: int,
    n_restarts: int,
):
    rcfg = prepared["rcfg"]
    ctrl0 = prepared["ctrl0"]
    interior_mask = prepared["interior_mask"]
    A = action_matrix(prepared["mode_index"], rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
    soft = []
    budget = int(popsize) * (int(n_updates) + 1)
    if budget * int(n_restarts) != 110:
        raise RuntimeError(f"budget {budget}*{n_restarts} != 110")
    t0 = time.perf_counter()
    for ri in range(int(n_restarts)):
        term_cache = {}

        def score_batch_fn(ctrls, _cache=term_cache):
            rows = _score_ctrl_batch(
                ctrls, ctrl0, prepared["cost_fn"], A, prepared["weights"],
                rcfg, interior_mask, prepared["mode_index"],
            )
            out = []
            for ctrl_np, (terms, resampled) in zip(ctrls, rows):
                fp = ctrl_fingerprint(ctrl_np)
                _cache[fp] = _terms_dict(terms)
                out.append((
                    float(terms.j_pr), float(terms.j_dev),
                    np.asarray(resampled.se2, dtype=np.float64),
                ))
            return out

        with torch.no_grad():
            cres = run_cmaes_surrogate_fixed110(
                ctrl0.numpy(), interior_mask=interior_mask,
                score_batch_fn=score_batch_fn,
                seed=int(seed) + 1000 * ri, sigma0=float(sigma0),
                opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
                popsize=int(popsize), n_updates=int(n_updates),
            )
        for c in cres.candidates:
            fp = ctrl_fingerprint(c.ctrl)
            soft.append({
                "candidate_id": f"r{ri}_{c.candidate_id}",
                "chain": ri, "step": None, "fingerprint": fp,
                "ctrl": np.asarray(c.ctrl, dtype=np.float64),
                "se2": np.asarray(c.se2, dtype=np.float64),
                "n_waypoints": int(np.asarray(c.se2).shape[0]),
                "j_pr": float(c.score), "j_dev": float(c.j_dev),
                "terms": term_cache.get(fp, {"j_pr": float(c.score)}),
            })
    proposal_s = time.perf_counter() - t0
    short, soft = _soft_filter_shortlist(
        soft, se2_line=np.asarray(rcfg.se2_line), object_radius=float(rcfg.object_radius),
        s_max=float(rcfg.stretch_max), k=10, policy="global",
    )
    verified = [{
        "candidate_id": "tau0", "j_pr": float("nan"), "j_dev": 0.0,
        "c_star": float(prepared["c_star0"]), "j_shgdp": float(prepared["j0"]),
        "hard_pass": bool(prepared["h0"].hard_pass),
    }]
    for s in short:
        h = _verify_se2(
            env["robot"], env["obj_cmodel"], env["grasp_by_id"], env["grasp_ids"],
            s["se2"], env["pos0"], env["rot0"], prepared["mode_index"], rcfg,
            check_mode="full_diagnostic",
        )
        verified.append({
            "candidate_id": s["candidate_id"], "j_pr": float(s["j_pr"]), "j_dev": float(s["j_dev"]),
            "c_star": float(h.c_star), "j_shgdp": float(h.j_shgdp), "hard_pass": bool(h.hard_pass),
        })
    sel = _select_j_shgdp(verified)
    return {
        "n_soft": len(soft), "n_short": len(short),
        "proposal_runtime_s": proposal_s,
        "selected_id": None if sel is None else sel["candidate_id"],
        "final_c_star": float("inf") if sel is None else float(sel["c_star"]),
        "final_j_shgdp": float("inf") if sel is None else float(sel["j_shgdp"]),
        "zero_release": bool(sel is not None and float(sel["c_star"]) == 0.0),
        "n_c0_short": sum(
            1 for v in verified[1:]
            if bool(v.get("hard_pass")) and float(v.get("c_star", math.inf)) == 0.0
        ),
        "min_soft_j_pr": float(min(float(s["j_pr"]) for s in soft)),
    }


def search_pilot(
    object_id: str, out: Path, max_tasks: int = 10, n_seeds: int = 1,
    method: str = METHOD,
):
    base = _env(object_id)
    cohorts = json.loads((RAL_V2_ROOT / object_id / "cohorts.json").read_text())
    tasks = list(cohorts["refinement_calibration"][:max_tasks])
    variants = [
        {"name": "base_s0.5", "sigma0": 0.5, "popsize": 10, "n_updates": 10, "n_restarts": 1},
        {"name": "sigma1.0", "sigma0": 1.0, "popsize": 10, "n_updates": 10, "n_restarts": 1},
        {"name": "sigma1.5", "sigma0": 1.5, "popsize": 10, "n_updates": 10, "n_restarts": 1},
        {"name": "restarts2_pop5", "sigma0": 0.5, "popsize": 5, "n_updates": 10, "n_restarts": 2},
        {"name": "restarts2_sigma1_pop5", "sigma0": 1.0, "popsize": 5, "n_updates": 10, "n_restarts": 2},
    ]
    log_path = out / "search_pilot.jsonl"
    if log_path.exists():
        log_path.unlink()
    for ti, tid in enumerate(tasks):
        env = _task_env(base, object_id, tid)
        prepared = None
        for seed in range(n_seeds):
            if prepared is None:
                prepared = _prepare_task(
                    env, base["cfg"], method, env["se2_line"], base["s_max"], base["scales_sum"],
                )
            for v in variants:
                t0 = time.perf_counter()
                info = _run_soft_variant(
                    env, prepared, seed=seed,
                    **{k: v[k] for k in ("sigma0", "popsize", "n_updates", "n_restarts")},
                )
                row = {
                    "task_id": tid, "seed": seed, "variant": v["name"], **v, **info,
                    "runtime_s": time.perf_counter() - t0,
                    "init_c_star": float(prepared["c_star0"]),
                }
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(
                    f"[{ti+1}/{len(tasks)}] {tid[:8]} {v['name']} seed={seed} "
                    f"R0={int(row['zero_release'])} C*={row['final_c_star']} "
                    f"nC0={row['n_c0_short']} t={row['runtime_s']:.1f}s",
                    flush=True,
                )
        prepared = None
        torch.cuda.empty_cache()

    rows = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    summary = {}
    for name in [v["name"] for v in variants]:
        sub = [r for r in rows if r["variant"] == name]
        summary[name] = {
            "n": len(sub),
            "R0": float(np.mean([r["zero_release"] for r in sub])),
            "mean_n_c0_short": float(np.mean([r["n_c0_short"] for r in sub])),
            "mean_min_soft_j_pr": float(np.mean([r["min_soft_j_pr"] for r in sub])),
            "mean_runtime_s": float(np.mean([r["runtime_s"] for r in sub])),
        }
    # paired deltas vs base
    base_map = {(r["task_id"], r["seed"]): r for r in rows if r["variant"] == "base_s0.5"}
    for name in summary:
        if name == "base_s0.5":
            continue
        d = []
        for r in rows:
            if r["variant"] != name:
                continue
            b = base_map.get((r["task_id"], r["seed"]))
            if b is None:
                continue
            d.append(float(r["zero_release"]) - float(b["zero_release"]))
        summary[name]["paired_delta_R0_vs_base"] = float(np.mean(d)) if d else float("nan")
    write_json(out / "search_pilot_summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="bottle")
    ap.add_argument("--results", default="")
    ap.add_argument("--mode", choices=["landscape", "pilot", "both"], default="both")
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--out", default="")
    ap.add_argument("--max-tasks", type=int, default=10)
    ap.add_argument("--n-seeds", type=int, default=1)
    args = ap.parse_args()
    results = Path(args.results) if args.results else RAL_V2_ROOT / args.object_id / "results" / "RAL_E03_matched_v3"
    out = Path(args.out) if args.out else results / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    if args.mode in ("landscape", "both"):
        landscape(args.object_id, results, out)
    if args.mode in ("pilot", "both"):
        search_pilot(
            args.object_id, out, max_tasks=args.max_tasks, n_seeds=args.n_seeds,
            method=args.method,
        )


if __name__ == "__main__":
    main()
