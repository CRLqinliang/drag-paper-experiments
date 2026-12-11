"""Unified RAL-E03 refinement: ESDP-CMA proposed + Langevin/Random/hard baselines."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import write_csv, write_json, write_parquet
from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    assert_se2_in_ebm_domain,
    bounds_hash as workspace_bounds_hash,
    project_control_xy,
)
from new_experiment.core.bspline import (
    j_dev,
    evaluate_bspline_torch,
    fit_initial_spline,
    path_self_intersects_xy,
    resample_once,
)
from new_experiment.core.cmaes_baseline import (
    run_cmaes_hard_oracle_rank,
    run_cmaes_surrogate_fixed110,
)
from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features, make_local_cost_fn
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.proposal import (
    ComponentScales,
    ProposalWeights,
    compute_j_pr,
    compute_j_pr_batch,
    langevin_search,
)
from new_experiment.core.repair_v2 import _action_matrix_fn, verify_se2_with_inputs
from new_experiment.core.hgdp import HgdpResult, hgdp_verify
from new_experiment.core.hgdp_from_qlists import QlistHgdpInputs
from new_experiment.core.transition_prior import prior_lambdas, prior_spec
from new_experiment.experiments.cal_joint.e04_pareto_lib import (
    ctrl_fingerprint,
    oracle_breakpoints,
)
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.anytime_pool import AnytimePool, workers_from_env
from new_experiment.ral_v2.campaign import CAMPAIGN, assert_jsonl_current, write_heartbeat, write_job_done
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.cohorts import REFINEMENT_PROTOCOL
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.hash_utils import file_sha1, stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.stretch import path_constraint_failures, stretch_ratio

PROTOCOL_VERSION = "ral_e03_refinement_v6_analytic_branches"
SOFT_EVALS = 110
SHORTLIST_K = 10
HARD_H = (10, 30, 60, 110)
CMA_POPSIZE = 10
CMA_UPDATES = 10
M0_METHOD = "cma_m0"
M0_SMOOTH_METHOD = "cma_m0_smooth"
HSEQ_METHOD = "cma_j_esdp_hseq"
HSEQ_MARGIN_OFFSET = 0.8

# Fig1: objectives under CMA-ES (proposed optimizer).
CMA_OBJ_METHODS = [
    "cma_j_pos", "cma_j_esdp_without_beta", "cma_j_best", "cma_j_esdp",
]
# Fig2: optimizers under J_esdp. gd_* = Langevin with noise_std=0.
OPTIMIZER_METHODS = ["cma_j_esdp", "gd_j_esdp", "langevin_j_esdp", "random_j_esdp"]
HARD_METHODS = ["cma_hard"]
# legacy artifact name from pre-scalar runs; same hard objective (argmin J_shgdp)
HARD_METHOD_ALIASES = {"cma_hard_lex": "cma_hard"}
SOFT_METHODS = [
    "cma_j_pos", "cma_j_esdp_without_beta", "cma_j_best", "cma_j_esdp",
    "langevin_j_esdp", "random_j_esdp",
]
ALL_METHODS = [*SOFT_METHODS, *HARD_METHODS]


def _uses_hseq(method: str) -> bool:
    return method.endswith("_hseq")


def _objective_name(method: str) -> str:
    if method in (
        "cma_hard", M0_METHOD, M0_SMOOTH_METHOD, HSEQ_METHOD,
    ):
        return "j_esdp"
    name = method
    for suffix in ("_hseq",):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    for prefix in ("cma_", "langevin_", "random_", "gd_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _normalize_method(method: str) -> str:
    return HARD_METHOD_ALIASES.get(method, method)


def _optimizer_name(method: str) -> str:
    method = _normalize_method(method)
    if method == "cma_hard":
        return "cma_hard"
    if method.startswith("cma_"):
        return "cma"
    if method.startswith("langevin_") or method.startswith("gd_"):
        return "langevin"
    if method.startswith("random_"):
        return "random"
    raise ValueError(method)


def refinement_weights(method: str) -> ProposalWeights:
    m = _objective_name(method)
    kw = dict(
        lambda_sdp=0.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0,
        lambda_cmp=0.0, lambda_ctl=0.0, lambda_best=0.0,
        t_s=1.0, t_p=1.0, t_b=0.3,
    )
    if m == "j_pos":
        kw["lambda_pos"] = 1.0
    elif m in ("j_esdp", "j_esdp_without_beta", "j_esdp_stay"):
        kw["lambda_sdp"] = 1.0
    elif m == "j_best":
        kw["lambda_best"] = 1.0
    elif m == "j_sum":
        kw["lambda_sdp"] = 1.0
        kw["lambda_pos"] = 1.0
    else:
        raise ValueError(m)
    return ProposalWeights(**kw)


def load_e02_sum_scales(object_id: str, campaign: str = CAMPAIGN) -> ComponentScales:
    for name in (f"e02_table_summary_{campaign}.json",):
        path = RAL_V2_ROOT / name
        if not path.is_file():
            continue
        table = json.loads(path.read_text())
        if table.get("campaign") != campaign:
            continue
        block = table.get(object_id)
        if block and "sigma_esdp" in block:
            return ComponentScales(
                scale_sdp=float(block["sigma_esdp"]),
                scale_pos=float(block["sigma_pos"]),
            )
    return ComponentScales(scale_sdp=1.0, scale_pos=1.0)


def _load_s_max(object_id: str, override: float | None) -> float:
    if override is not None:
        return float(override)
    path = RAL_V2_ROOT / object_id / "s_max.json"
    if path.is_file():
        return float(json.loads(path.read_text())["s_max"])
    return 1.3


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp)
    tmp_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp)
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, path)


def _score_ctrl(ctrl_np, ctrl0, cost_fn, A, weights, rcfg, interior_mask, mode_index):
    ctrl = torch.as_tensor(ctrl_np, dtype=ctrl0.dtype)
    resampled = resample_once(ctrl_np, **rcfg.resample_kwargs, degree=rcfg.degree)
    p_bar = evaluate_bspline_torch(ctrl, resampled.s_values, degree=rcfg.degree)
    delta = ctrl[interior_mask] - ctrl0[interior_mask]
    _, terms = compute_j_pr(
        p_bar, resampled.s_values, cost_fn, A, ctrl0, delta, weights,
        scales=rcfg.scales, r_theta=rcfg.r_theta,
        interior_free_mask=interior_mask, materialize_terms=True,
        mode_index=mode_index, mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
        lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
        stay_only=bool(getattr(rcfg, "stay_only", False)),
    )
    return terms, resampled


def _score_ctrl_batch(ctrls, ctrl0, cost_fn, A, weights, rcfg, interior_mask, mode_index):
    """Score many ctrls with one EBM forward (variable-L concat)."""
    p_bars, s_list, deltas, resampled_list = [], [], [], []
    for ctrl_np in ctrls:
        ctrl = torch.as_tensor(ctrl_np, dtype=ctrl0.dtype)
        resampled = resample_once(ctrl_np, **rcfg.resample_kwargs, degree=rcfg.degree)
        p_bars.append(evaluate_bspline_torch(ctrl, resampled.s_values, degree=rcfg.degree))
        deltas.append(ctrl[interior_mask] - ctrl0[interior_mask])
        s_list.append(resampled.s_values)
        resampled_list.append(resampled)
    scored = compute_j_pr_batch(
        p_bars, s_list, cost_fn, A, ctrl0, deltas, weights,
        scales=rcfg.scales, r_theta=rcfg.r_theta,
        interior_free_mask=interior_mask, materialize_terms=True,
        mode_index=mode_index, mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
        lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
        stay_only=bool(getattr(rcfg, "stay_only", False)),
    )
    return [(terms, r) for (_, terms), r in zip(scored, resampled_list)]


def _smooth_zero_release_bottleneck(
    margin: torch.Tensor,
    waypoint_temperature: float = 0.1,
    mode_temperature: float = 0.5,
) -> torch.Tensor:
    bottleneck = waypoint_temperature * (
        torch.logsumexp(margin / waypoint_temperature, dim=0)
        - math.log(margin.shape[0])
    )
    return -mode_temperature * (
        torch.logsumexp(-bottleneck / mode_temperature, dim=0)
        - math.log(margin.shape[1])
    )


def _score_m0_ctrl(
    ctrl_np, ctrl0, j_pr_fn, A, weights, rcfg, interior_mask, mode_index,
):
    ctrl = torch.as_tensor(ctrl_np, dtype=ctrl0.dtype)
    resampled = resample_once(ctrl_np, **rcfg.resample_kwargs, degree=rcfg.degree)
    p_bar = evaluate_bspline_torch(ctrl, resampled.s_values, degree=rcfg.degree)
    delta = ctrl[interior_mask] - ctrl0[interior_mask]
    c, margin = j_pr_fn.cost_and_margin(p_bar)
    _, terms = compute_j_pr(
        p_bar, resampled.s_values, lambda _: c, A, ctrl0, delta, weights,
        scales=rcfg.scales, r_theta=rcfg.r_theta,
        interior_free_mask=interior_mask, materialize_terms=True,
        mode_index=mode_index, mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
        lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
    )
    m0 = float(c.amax(dim=0).amin())
    m0_smooth = float(_smooth_zero_release_bottleneck(margin))
    return m0, m0_smooth, terms, resampled


def _score_m0_ctrl_batch(
    ctrls, ctrl0, j_pr_fn, A, weights, rcfg, interior_mask, mode_index,
):
    p_bars, s_list, deltas, resampled_list = [], [], [], []
    for ctrl_np in ctrls:
        ctrl = torch.as_tensor(ctrl_np, dtype=ctrl0.dtype)
        resampled = resample_once(ctrl_np, **rcfg.resample_kwargs, degree=rcfg.degree)
        p_bars.append(evaluate_bspline_torch(ctrl, resampled.s_values, degree=rcfg.degree))
        deltas.append(ctrl[interior_mask] - ctrl0[interior_mask])
        s_list.append(resampled.s_values)
        resampled_list.append(resampled)
    packed = j_pr_fn.cost_and_margin_batch(p_bars)
    out = []
    for (c, margin), p_bar, s_values, delta, resampled in zip(
        packed, p_bars, s_list, deltas, resampled_list,
    ):
        _, terms = compute_j_pr(
            p_bar, s_values, (lambda _p, _c=c: _c), A, ctrl0, delta, weights,
            scales=rcfg.scales, r_theta=rcfg.r_theta,
            interior_free_mask=interior_mask, materialize_terms=True,
            mode_index=mode_index, mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
            lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
        )
        m0 = float(c.amax(dim=0).amin())
        m0_smooth = float(_smooth_zero_release_bottleneck(margin))
        out.append((m0, m0_smooth, terms, resampled))
    return out


def _terms_dict(terms) -> dict[str, float]:
    keys = (
        "j_pr", "j_sdp", "j_pos", "j_btl", "j_dev", "j_cmp", "j_best",
        "j_sdp_n", "j_pos_n", "j_btl_n", "j_dev_n",
    )
    out = {}
    for k in keys:
        if hasattr(terms, k):
            out[k] = float(getattr(terms, k))
    return out


def _soft_filter_shortlist(
    soft: list[dict],
    *,
    se2_line: np.ndarray,
    object_radius: float,
    s_max: float,
    k: int,
    policy: str = "global",
) -> tuple[list[dict], list[dict]]:
    """Drop duplicate fingerprints, then select Top-K by ``J_pr``."""
    annotated = []
    seen_fp = set()
    for s0 in soft:
        s = dict(s0)
        se2 = np.asarray(s["se2"], dtype=np.float64)
        assert_se2_in_ebm_domain(se2, name=s["candidate_id"])
        stretch_fail, self_fail = path_constraint_failures(
            se2, se2_line, object_radius,
            s_max=s_max, reject_self_intersection=True,
        )
        s["stretch"] = float(stretch_ratio(se2, se2_line, object_radius))
        s["stretch_fail"] = bool(stretch_fail)
        s["self_intersection_fail"] = bool(self_fail)
        s["in_domain"] = True
        s["duplicate"] = False
        s["eligible"] = False
        fp = s["fingerprint"]
        if fp in seen_fp:
            s["duplicate"] = True
        else:
            seen_fp.add(fp)
            s["eligible"] = True
        annotated.append(s)
    kept = [s for s in annotated if s["eligible"]]
    kept.sort(key=lambda x: (float(x["j_pr"]), str(x["candidate_id"])))
    if policy == "global":
        short = kept[: int(k)]
    elif policy == "chain_balanced":
        groups: dict[int, list[dict]] = {}
        for s in kept:
            if s["chain"] is None:
                raise ValueError("chain_balanced requires Langevin chain ids")
            groups.setdefault(int(s["chain"]), []).append(s)
        short = []
        depth = 0
        while len(short) < int(k):
            layer = [g[depth] for g in groups.values() if depth < len(g)]
            if not layer:
                break
            layer.sort(key=lambda x: (float(x["j_pr"]), str(x["candidate_id"])))
            short.extend(layer[: int(k) - len(short)])
            depth += 1
    else:
        raise ValueError(f"unknown shortlist policy {policy}")
    short_ids = {s["candidate_id"] for s in short}
    for s in annotated:
        s["shortlist"] = s["candidate_id"] in short_ids
    return short, annotated


def _j_at_lambda(
    inputs, mode_index, lam: float, *, mu_rg: float = 1.0, mu_sw: float = 1.0,
    stay_only: bool = False,
) -> float:
    lam_rg, lam_sw = prior_lambdas(float(lam))
    h = hgdp_verify(
        inputs.valid, inputs.drag_valid, mode_index, _action_matrix_fn(mode_index),
        mu_rg=float(mu_rg), mu_sw=float(mu_sw), lambda_rg=lam_rg, lambda_sw=lam_sw,
        compute_path_width=False, stay_only=stay_only,
    )
    return float(h.j_shgdp)


def _verify_dual_lambda(robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0, mode_index, rcfg):
    """HG-DP at rcfg Lambda (selection) + cheap re-score at Lambda=0.25 (report meter)."""
    hres, inputs = verify_se2_with_inputs(
        robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0, mode_index, rcfg,
    )
    j025 = _j_at_lambda(
        inputs, mode_index, 0.25, mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
        stay_only=bool(getattr(rcfg, "stay_only", False)),
    )
    return hres, j025, inputs


def _hres_from_row(r: dict) -> HgdpResult:
    ok = bool(r["hard_pass"])
    return HgdpResult(
        hard_pass=ok,
        log_s_h=-float(r["j_shgdp"]) if ok else float("-inf"),
        log_t_l=0.0,
        j_shgdp=float(r["j_shgdp"]) if ok else float("inf"),
        n_rg_bar=None,
        n_sw_bar=None,
        best_path=None,
        n_rg_star=r["n_rg_star"],
        n_sw_star=r["n_sw_star"],
        c_star=float(r["c_star"]) if ok else float("inf"),
    )


def _select_j_shgdp(verified: list[dict], key: str = "j_shgdp") -> dict | None:
    ok = [
        c for c in verified
        if bool(c.get("hard_pass"))
        and np.isfinite(float(c.get("c_star", float("inf"))))
        and np.isfinite(float(c[key]))
    ]
    if not ok:
        return None
    return min(ok, key=lambda c: (float(c["c_star"]), float(c[key]), str(c["candidate_id"])))


def _select_under_budget(cands: list[dict], b_dev: float, key: str = "j_shgdp") -> dict | None:
    return _select_j_shgdp([
        c for c in cands
        if np.isfinite(float(c["j_dev"]))
        and float(c["j_dev"]) <= float(b_dev) + 1e-12
    ], key=key)


def _curve_vs_b(verified: list[dict], c0: float, j0: float, key: str = "j_shgdp") -> dict:
    bps = oracle_breakpoints(verified)
    r0, dj, n_tie, ids = [], [], [], []
    for b in bps:
        s = _select_under_budget(verified, b, key=key)
        if s is None:
            r0.append(0.0)
            dj.append(float("nan"))
            n_tie.append(0)
            ids.append(None)
            continue
        r0.append(1.0 if float(s["c_star"]) == 0.0 else 0.0)
        tie = float(s["c_star"]) == float(c0) and float(c0) > 0.0
        dj.append(float(j0) - float(s[key]) if tie else float("nan"))
        n_tie.append(1 if tie else 0)
        ids.append(s["candidate_id"])
    return {"B": bps, "R0": r0, "neg_delta_j_tie": dj, "n_tie": n_tie, "selected_ids": ids}


def _curve_vs_h(verified_prefix_fn, c0: float, j0: float, hs=HARD_H) -> dict:
    r0, dj, n_tie, ids = [], [], [], []
    for h in hs:
        verified = verified_prefix_fn(int(h))
        sel = _select_j_shgdp(verified)
        if sel is None:
            r0.append(0.0)
            dj.append(float("nan"))
            n_tie.append(0)
            ids.append(None)
        else:
            r0.append(1.0 if float(sel["c_star"]) == 0.0 else 0.0)
            tie = float(sel["c_star"]) == float(c0) and float(c0) > 0.0
            dj.append(float(j0) - float(sel["j_shgdp"]) if tie else float("nan"))
            n_tie.append(1 if tie else 0)
            ids.append(sel["candidate_id"])
    return {"H": list(hs), "R0": r0, "neg_delta_j_tie": dj, "n_tie": n_tie, "selected_ids": ids}


def _prepare_task(
    env_pack, cfg, method, se2_line, s_max, scales_sum, setup=None,
    lambda_opt: float = 0.25, alpha_e_opt: float | None = None,
):
    grasp_by_id = env_pack["grasp_by_id"]
    grasp_ids = env_pack["grasp_ids"]
    fa_rt, h_e, t_e = env_pack["fa_rt"], env_pack["h_e"], env_pack["t_e"]
    go_rt, go_h_e, go_t_e = env_pack["go_rt"], env_pack["go_h_e"], env_pack["go_t_e"]
    grasp_feat_sub = env_pack["grasp_feat_sub"]
    object_radius = float(env_pack["object_radius"])
    weights = refinement_weights(method)
    rcfg = make_repair_config(cfg)
    rcfg = replace(
        rcfg,
        weights=weights,
        stretch_max=float(s_max),
        se2_line=np.asarray(se2_line, dtype=np.float64),
        object_radius=object_radius,
        reject_self_intersection=False,
        noise_std=float(cfg.proposal.noise_std),
        init_perturb_std=float(cfg.proposal.init_scale),
        scales=None,
    )
    if _objective_name(method) == "j_sum":
        rcfg = replace(rcfg, scales=scales_sum)
    if setup:
        rcfg = replace(
            rcfg,
            S=int(setup["num_chains"]),
            opt_steps=int(setup["num_steps"]),
            lr=float(setup["lr"]),
            noise_std=float(setup["noise_std"]),
            noise_anneal_final_frac=float(setup["anneal_final_frac"]),
        )
    # Gradient descent = Langevin dynamics with zero noise.
    if method.startswith("gd_"):
        rcfg = replace(rcfg, noise_std=0.0)
    # Soft search + hard selection use lambda_opt; plots may re-score at 0.25.
    lam_opt = float(lambda_opt)
    half = 0.5 * lam_opt
    rcfg = replace(rcfg, lambda_rg=half, lambda_sw=half)
    gamma_e = float(
        cfg.surrogate.gamma_e if alpha_e_opt is None else alpha_e_opt
    )
    use_hseq = _uses_hseq(method)
    fa_h_e = (
        float(h_e) - HSEQ_MARGIN_OFFSET * float(t_e)
        if use_hseq else float(h_e)
    )
    fa_fn = make_local_cost_fn(
        fa_rt, grasp_feat_sub, grasp_ids, env_pack["pos0"], env_pack["rot0"],
        fa_h_e, t_e, gamma_e=gamma_e,
    )
    go_fn = None
    if go_rt is not None:
        go_h = (
            float(go_h_e) - HSEQ_MARGIN_OFFSET * float(go_t_e)
            if use_hseq else float(go_h_e)
        )
        go_fn = make_local_cost_fn(
            go_rt, grasp_feat_sub, grasp_ids, env_pack["pos0"], env_pack["rot0"],
            go_h, go_t_e, gamma_e=gamma_e,
        )
    cost_fn = go_fn if _objective_name(method) == "j_esdp_without_beta" else fa_fn
    if cost_fn is None:
        raise RuntimeError(f"{method}: grasp-only EBM missing")
    if method == "cma_j_esdp_stay":
        rcfg = replace(rcfg, stay_only=True)
    c0 = fit_initial_spline(se2_line, rcfg.n_ctrl, degree=rcfg.degree)
    if int(c0.shape[0]) != int(rcfg.n_ctrl):
        raise ValueError(f"n_ctrl mismatch {c0.shape[0]} vs {rcfg.n_ctrl}")
    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    interior_mask = np.zeros(rcfg.n_ctrl, dtype=bool)
    interior_mask[1:-1] = True
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    tau0 = resample_once(c0, **rcfg.resample_kwargs, degree=rcfg.degree)
    assert_se2_in_ebm_domain(tau0.se2, name="tau0")
    h0, j0_025, inputs0 = _verify_dual_lambda(
        env_pack["robot"], env_pack["obj_cmodel"], grasp_by_id, grasp_ids,
        tau0.se2, env_pack["pos0"], env_pack["rot0"], mode_index, rcfg,
    )
    return {
        "rcfg": rcfg,
        "lambda_opt": lam_opt,
        "alpha_e_opt": gamma_e,
        "weights": weights, "cost_fn": cost_fn, "ctrl0": ctrl0,
        "interior_mask": interior_mask, "mode_index": mode_index, "tau0": tau0, "h0": h0,
        "inputs0": inputs0,
        "c_star0": float(h0.c_star), "j0": float(h0.j_shgdp), "j0_025": float(j0_025),
        "shortlist_policy": (
            setup["shortlist_policy"] if _optimizer_name(method) == "langevin" else "global"
        ),
    }


def run_trial(env_pack, prepared, method: str, seed: int) -> dict[str, Any]:
    rcfg = prepared["rcfg"]
    ctrl0 = prepared["ctrl0"]
    interior_mask = prepared["interior_mask"]
    mode_index = prepared["mode_index"]
    cost_fn = prepared["cost_fn"]
    weights = prepared["weights"]
    ts_anneal_final = prepared.get("ts_anneal_final")
    use_ts_anneal = ts_anneal_final is not None and float(weights.lambda_sdp) > 0.0
    ts_now = {"t": float(weights.t_s)}
    tau0, h0 = prepared["tau0"], prepared["h0"]
    c0, j0 = prepared["c_star0"], prepared["j0"]
    j0_025 = float(prepared.get("j0_025", j0))
    hard_cap = prepared.get("hard_cap")
    grasp_by_id = env_pack["grasp_by_id"]
    grasp_ids = env_pack["grasp_ids"]
    pos0, rot0 = env_pack["pos0"], env_pack["rot0"]
    se2_line = np.asarray(rcfg.se2_line, dtype=np.float64)
    object_radius = float(rcfg.object_radius)
    s_max = float(rcfg.stretch_max)
    A = action_matrix(mode_index, rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
    soft_evals = int(rcfg.S) * (int(rcfg.opt_steps) + 1)
    if soft_evals != SOFT_EVALS and method != "cma_hard":
        raise RuntimeError(f"soft evals {soft_evals} != {SOFT_EVALS}")
    opt = _optimizer_name(method)

    def verify_pair(se2):
        return _verify_dual_lambda(
            env_pack["robot"], env_pack["obj_cmodel"], grasp_by_id, grasp_ids,
            se2, pos0, rot0, mode_index, rcfg,
        )

    def verify(se2):
        return verify_pair(se2)[0]

    def verify_many(se2s):
        pool = env_pack.get("anytime_pool")
        if pool is None:
            return [verify(s) for s in se2s]
        rows = pool.map([(i, s) for i, s in enumerate(se2s)], pos0, rot0, rcfg)
        return [_hres_from_row(r) for r in rows]

    t0 = time.perf_counter()
    soft: list[dict] = []
    hard_cands: list[dict] = []
    n_soft_forward = 0
    n_soft_backward = 0

    if method == "cma_hard":
        def j_dev_fn(ctrl):
            # D_BS is a geometric diagnostic. Computing an EBM/SoftDP score
            # here adds unrelated model calls to the exact-score baseline.
            delta = torch.as_tensor(ctrl, dtype=ctrl0.dtype)[interior_mask]-ctrl0[interior_mask]
            return float(j_dev(None, np.empty(0), ctrl0, delta, r_theta=rcfg.r_theta,
                               interior_free_mask=interior_mask))

        t_prop = time.perf_counter()
        cres = run_cmaes_hard_oracle_rank(
            ctrl0.numpy(), interior_mask=interior_mask, verify_fn=verify,
            resample_kwargs=rcfg.resample_kwargs, degree=rcfg.degree,
            seed=seed, sigma0=float(rcfg.init_perturb_std),
            opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
            j_dev_fn=j_dev_fn, verify_many_fn=verify_many,
            popsize=CMA_POPSIZE, n_generations=CMA_UPDATES + 1,
        )
        proposal_runtime_s = 0.0
        shortlist_runtime_s = 0.0
        hard_runtime_s = time.perf_counter() - t_prop
        for i, c in enumerate(cres.candidates):
            hard_cands.append({
                "candidate_id": c.candidate_id,
                "generation": int(c.generation),
                "index": int(c.index),
                "H_index": i + 1,
                "fingerprint": ctrl_fingerprint(c.ctrl),
                "j_pr": float("nan"),
                "j_dev": float(c.j_dev),
                "ctrl": np.asarray(c.ctrl, dtype=np.float64),
                "se2": np.asarray(c.se2, dtype=np.float64),
                "n_waypoints": int(np.asarray(c.se2).shape[0]),
                "c_star": float(c.hres.c_star),
                "j_shgdp": float(c.hres.j_shgdp),
                "hard_pass": bool(c.hres.hard_pass),
                "n_rg_star": c.hres.n_rg_star,
                "n_sw_star": c.hres.n_sw_star,
                "stretch": float(stretch_ratio(c.se2, se2_line, object_radius)),
                "self_intersects": bool(path_self_intersects_xy(c.se2)),
            })
        verified_all = [
            {
                "candidate_id": "tau0",
                "fingerprint": ctrl_fingerprint(ctrl0.numpy()),
                "j_pr": float("nan"),
                "j_dev": 0.0,
                "c_star": float(c0),
                "j_shgdp": float(j0),
                "hard_pass": bool(h0.hard_pass),
                "n_rg_star": h0.n_rg_star,
                "n_sw_star": h0.n_sw_star,
            }
        ] + [
            {
                "candidate_id": c["candidate_id"],
                "fingerprint": c["fingerprint"],
                "j_pr": float("nan"),
                "j_dev": float(c["j_dev"]),
                "c_star": float(c["c_star"]),
                "j_shgdp": float(c["j_shgdp"]),
                "hard_pass": bool(c["hard_pass"]),
                "n_rg_star": c["n_rg_star"],
                "n_sw_star": c["n_sw_star"],
            }
            for c in hard_cands
        ]

        def prefix(h):
            return [verified_all[0]] + verified_all[1: 1 + int(h)]

        curve_h = _curve_vs_h(prefix, c0, j0)
        n_hard = len(hard_cands)
        curve_runtime = {
            "H": list(HARD_H),
            "runtime_s": [],
        }
        for h in HARD_H:
            select_t0 = time.perf_counter()
            _select_j_shgdp(prefix(h))
            selection_s = time.perf_counter()-select_t0
            curve_runtime['runtime_s'].append(
                float(cres.generation_elapsed_s[(min(h,n_hard)-1)//CMA_POPSIZE])+selection_s)
        sel = _select_j_shgdp(prefix(110))
        if sel is None or sel["candidate_id"] == "tau0":
            selected_id = None if sel is None else "tau0"
            final_se2, hres = tau0.se2, h0
            selected_j_shgdp_025 = float(j0_025)
        else:
            selected_id = sel["candidate_id"]
            chosen = next(c for c in hard_cands if c["candidate_id"] == selected_id)
            final_se2 = chosen["se2"]
            hres = next(c.hres for c in cres.candidates if c.candidate_id == selected_id)
            if abs(rcfg.lambda_rg+rcfg.lambda_sw-.25) < 1e-12:
                selected_j_shgdp_025 = hres.j_shgdp
            else:
                # Non-default-Lambda diagnostics still need a report-meter
                # re-score. The paper timing protocol uses Lambda=0.25.
                _, selected_j_shgdp_025, _ = verify_pair(final_se2)
            selected_j_shgdp_025 = float(selected_j_shgdp_025)
        dt = time.perf_counter() - t0
        curve_runtime['runtime_s'][-1] = dt
        return {
            "initial_se2": tau0.se2,
            "final_se2": final_se2,
            "h0": h0,
            "hres": hres,
            "c_star0": c0,
            "j0": j0,
            "j0_025": j0_025,
            "selected_j_shgdp_025": selected_j_shgdp_025,
            "selected_id": selected_id,
            "n_soft": 0,
            "n_hard": len(hard_cands),
            "n_hgdp": 1 + len(hard_cands),
            "n_soft_forward": 0,
            "n_soft_backward": 0,
            "mean_waypoints": float(np.mean([c["n_waypoints"] for c in hard_cands])),
            "proposal_runtime_s": proposal_runtime_s,
            "shortlist_runtime_s": shortlist_runtime_s,
            "hard_runtime_s": hard_runtime_s,
            "runtime": dt,
            "soft": [],
            "hard_cands": hard_cands,
            "verified": verified_all,
            "curve_b": _curve_vs_b(verified_all, c0, j0),
            "curve_h": curve_h,
            "curve_runtime": curve_runtime,
            "ctrl0": ctrl0.numpy(),
        }

    # Soft methods
    t_prop = time.perf_counter()
    if opt == "cma":
        term_cache: dict[str, dict] = {}

        if method == M0_METHOD:
            def score_batch_fn(ctrls):
                rows = _score_m0_ctrl_batch(
                    ctrls, ctrl0, cost_fn, A, weights, rcfg,
                    interior_mask, mode_index,
                )
                out = []
                for ctrl_np, (m0, _, terms, resampled) in zip(ctrls, rows):
                    fp = ctrl_fingerprint(ctrl_np)
                    term_cache[fp] = {**_terms_dict(terms), "m0": m0}
                    out.append((
                        m0, float(terms.j_dev),
                        np.asarray(resampled.se2, dtype=np.float64),
                    ))
                return out

            with torch.no_grad():
                cres = run_cmaes_surrogate_fixed110(
                    ctrl0.numpy(), interior_mask=interior_mask,
                    score_batch_fn=score_batch_fn,
                    seed=seed, sigma0=float(rcfg.init_perturb_std),
                    opt_scale_xy=rcfg.opt_scale_xy,
                    opt_scale_theta=rcfg.opt_scale_theta,
                    popsize=CMA_POPSIZE, n_updates=CMA_UPDATES,
                )
        elif method == M0_SMOOTH_METHOD:
            def score_batch_fn(ctrls):
                rows = _score_m0_ctrl_batch(
                    ctrls, ctrl0, cost_fn, A, weights, rcfg,
                    interior_mask, mode_index,
                )
                out = []
                for ctrl_np, (_, m0_smooth, terms, resampled) in zip(ctrls, rows):
                    fp = ctrl_fingerprint(ctrl_np)
                    term_cache[fp] = {
                        **_terms_dict(terms), "m0_smooth": m0_smooth,
                    }
                    out.append((
                        m0_smooth, float(terms.j_dev),
                        np.asarray(resampled.se2, dtype=np.float64),
                    ))
                return out

            with torch.no_grad():
                cres = run_cmaes_surrogate_fixed110(
                    ctrl0.numpy(), interior_mask=interior_mask,
                    score_batch_fn=score_batch_fn,
                    seed=seed, sigma0=float(rcfg.init_perturb_std),
                    opt_scale_xy=rcfg.opt_scale_xy,
                    opt_scale_theta=rcfg.opt_scale_theta,
                    popsize=CMA_POPSIZE, n_updates=CMA_UPDATES,
                )
        else:
            def _before_generation(gen: int) -> None:
                if not use_ts_anneal:
                    return
                frac = float(gen) / float(CMA_UPDATES) if CMA_UPDATES else 0.0
                ts_now["t"] = 1.0 + (float(ts_anneal_final) - 1.0) * frac

            def score_batch_fn(ctrls):
                w = replace(weights, t_s=float(ts_now["t"])) if use_ts_anneal else weights
                rows = _score_ctrl_batch(
                    ctrls, ctrl0, cost_fn, A, w, rcfg,
                    interior_mask, mode_index,
                )
                out = []
                for ctrl_np, (terms, resampled) in zip(ctrls, rows):
                    fp = ctrl_fingerprint(ctrl_np)
                    term_cache[fp] = _terms_dict(terms)
                    out.append((
                        float(terms.j_pr), float(terms.j_dev),
                        np.asarray(resampled.se2, dtype=np.float64),
                    ))
                return out

            with torch.no_grad():
                cres = run_cmaes_surrogate_fixed110(
                    ctrl0.numpy(), interior_mask=interior_mask,
                    score_batch_fn=score_batch_fn,
                    seed=seed, sigma0=float(rcfg.init_perturb_std),
                    opt_scale_xy=rcfg.opt_scale_xy,
                    opt_scale_theta=rcfg.opt_scale_theta,
                    popsize=CMA_POPSIZE, n_updates=CMA_UPDATES,
                    before_generation=_before_generation,
                )
        n_soft_forward = len(cres.candidates)
        for c in cres.candidates:
            fp = ctrl_fingerprint(c.ctrl)
            soft.append({
                "candidate_id": c.candidate_id,
                "chain": None,
                "step": None,
                "fingerprint": fp,
                "ctrl": np.asarray(c.ctrl, dtype=np.float64),
                "se2": np.asarray(c.se2, dtype=np.float64),
                "n_waypoints": int(np.asarray(c.se2).shape[0]),
                "j_pr": float(c.score),
                "j_dev": float(c.j_dev),
                "terms": term_cache.get(fp, {"j_pr": float(c.score)}),
            })
        if use_ts_anneal:
            w_final = replace(weights, t_s=float(ts_anneal_final))
            for item in soft:
                terms, _resampled = _score_ctrl(
                    item["ctrl"], ctrl0, cost_fn, A, w_final, rcfg,
                    interior_mask, mode_index,
                )
                item["j_pr"] = float(terms.j_pr)
                item["j_dev"] = float(terms.j_dev)
                item["terms"] = _terms_dict(terms)
                item["terms"]["t_s_shortlist"] = float(ts_anneal_final)
    elif opt == "random":
        rng = np.random.default_rng(seed)
        n_int = int(interior_mask.sum())
        scale = np.array([rcfg.opt_scale_xy, rcfg.opt_scale_xy, rcfg.opt_scale_theta])
        for i in range(soft_evals):
            u = rng.normal(0.0, float(rcfg.init_perturb_std), size=(n_int, 3))
            ctrl = ctrl0.numpy().copy()
            ctrl[interior_mask] = ctrl0.numpy()[interior_mask] + u * scale
            ctrl = project_control_xy(ctrl, free_mask=interior_mask, bounds=EBM_HARD_BOUNDS)
            terms, resampled = _score_ctrl(
                ctrl, ctrl0, cost_fn, A, weights, rcfg, interior_mask, mode_index,
            )
            se2 = np.asarray(resampled.se2, dtype=np.float64)
            item = {
                "candidate_id": f"r{i}",
                "chain": None,
                "step": i,
                "fingerprint": ctrl_fingerprint(ctrl),
                "ctrl": ctrl,
                "se2": se2,
                "n_waypoints": int(se2.shape[0]),
                "j_pr": float(terms.j_pr),
                "j_dev": float(terms.j_dev),
                "terms": _terms_dict(terms),
            }
            soft.append(item)
        n_soft_forward = soft_evals
    elif opt == "langevin":
        for i in range(int(rcfg.S)):
            pr = langevin_search(
                ctrl0, interior_mask, cost_fn, A, weights,
                num_steps=int(rcfg.opt_steps), lr=float(rcfg.lr),
                noise_std=float(rcfg.noise_std),
                anneal_final_frac=float(rcfg.noise_anneal_final_frac),
                resample_kwargs=rcfg.resample_kwargs, degree=rcfg.degree,
                seed=seed + i, mode_index=mode_index,
                lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
                scales=rcfg.scales,
                opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
                init_perturb_std=float(rcfg.init_perturb_std),
                return_all_states=True, chain_id=i,
            )
            if len(pr.states) != int(rcfg.opt_steps) + 1:
                raise RuntimeError("langevin state count mismatch")
            n_soft_forward += len(pr.states)
            n_soft_backward += int(rcfg.opt_steps)
            for st in pr.states:
                ctrl = ctrl0.numpy().copy()
                dlt = st.delta.detach().cpu().numpy()
                ctrl[interior_mask] = ctrl0.numpy()[interior_mask] + dlt
                item = {
                    "candidate_id": st.candidate_id,
                    "chain": i,
                    "step": int(st.step),
                    "fingerprint": ctrl_fingerprint(ctrl),
                    "ctrl": ctrl,
                    "se2": np.asarray(st.se2, dtype=np.float64),
                    "n_waypoints": int(np.asarray(st.se2).shape[0]),
                    "j_pr": float(st.j_pr),
                    "j_dev": float(st.j_dev),
                    "terms": _terms_dict(st.terms) if st.terms is not None else {"j_pr": float(st.j_pr)},
                }
                soft.append(item)
    else:
        raise ValueError(method)
    proposal_runtime_s = time.perf_counter() - t_prop

    if len(soft) != soft_evals:
        raise RuntimeError(f"{method}: soft {len(soft)} != {soft_evals}")
    t_short = time.perf_counter()
    short, soft = _soft_filter_shortlist(
        soft, se2_line=se2_line, object_radius=object_radius, s_max=s_max, k=SHORTLIST_K,
        policy=prepared["shortlist_policy"],
    )
    shortlist_runtime_s = time.perf_counter() - t_short
    verified = [{
        "candidate_id": "tau0",
        "fingerprint": ctrl_fingerprint(ctrl0.numpy()),
        "j_pr": float("nan"),
        "j_dev": 0.0,
        "c_star": float(c0),
        "j_shgdp": float(j0),
        "j_shgdp_025": float(j0_025),
        "hard_pass": bool(h0.hard_pass),
        "n_rg_star": h0.n_rg_star,
        "n_sw_star": h0.n_sw_star,
        "shortlist": False,
    }]
    se2_by_id = {"tau0": np.asarray(tau0.se2, dtype=np.float64)}
    h_by_id = {"tau0": h0}
    inp_by_id = {"tau0": prepared["inputs0"]}
    ranked = [s for s in soft if s.get("eligible")]
    ranked.sort(key=lambda x: (float(x["j_pr"]), str(x["candidate_id"])))
    # Proposed Soft-CMA: anytime HG-DP up to max(HARD_H); others keep shortlist-K only.
    # hard_cap can shrink this (e.g. Lambda-sweep smoke only needs Top-10 for B-curves).
    default_cap = int(max(HARD_H)) if method in ("cma_j_esdp", "cma_j_esdp_stay") else int(SHORTLIST_K)
    cap = int(hard_cap) if hard_cap is not None else default_cap
    anytime_cap = min(cap, len(ranked), default_cap)
    t_hard = time.perf_counter()
    preverification_runtime_s = t_hard - t0
    hard_times: list[float] = []
    pool = env_pack.get("anytime_pool")
    par = bool(prepared.get("parallel_shortlist")) and pool is not None
    rest_ranked = ranked[SHORTLIST_K:anytime_cap]
    fut = None
    if pool is not None and rest_ranked and not par:
        fut = pool.map_rest(
            [(s["candidate_id"], s["se2"]) for s in rest_ranked],
            pos0, rot0, rcfg,
        )
    top_n = min(SHORTLIST_K, anytime_cap)
    top = ranked[:top_n]
    if par:
        top_res = [
            (_hres_from_row(r), r["j_shgdp_025"],
             QlistHgdpInputs(mode_index, torch.as_tensor(r["valid"]), torch.as_tensor(r["drag_valid"])),
             r["hard_runtime_s"])
            for r in pool.map([(s["candidate_id"], s["se2"]) for s in top], pos0, rot0, rcfg)
        ]
        if rest_ranked:
            fut = pool.map_rest(
                [(s["candidate_id"], s["se2"]) for s in rest_ranked],
                pos0, rot0, rcfg,
            )
    else:
        top_res = []
        for s in top:
            t1 = time.perf_counter()
            h, j025, inp = verify_pair(s["se2"])
            top_res.append((h, j025, inp, time.perf_counter() - t1))
    for rank, (s, (h, j025, inp, dt_h)) in enumerate(zip(top, top_res), start=1):
        inp_by_id[s["candidate_id"]] = inp
        hard_times.append(float(dt_h))
        entry = {
            "candidate_id": s["candidate_id"],
            "fingerprint": s["fingerprint"],
            "j_pr": float(s["j_pr"]),
            "j_dev": float(s["j_dev"]),
            "c_star": float(h.c_star),
            "j_shgdp": float(h.j_shgdp),
            "j_shgdp_025": float(j025),
            "hard_pass": bool(h.hard_pass),
            "n_rg_star": h.n_rg_star,
            "n_sw_star": h.n_sw_star,
            "shortlist": rank <= SHORTLIST_K,
            "H_index": rank,
            "hard_runtime_s": float(dt_h),
        }
        verified.append(entry)
        se2_by_id[s["candidate_id"]] = np.asarray(s["se2"], dtype=np.float64)
        h_by_id[s["candidate_id"]] = h
    t_top_wall = time.perf_counter() - t_hard
    if fut is not None:
        rest_by_id = {r["candidate_id"]: r for r in fut.get()}
        for rank, s in enumerate(rest_ranked, start=SHORTLIST_K + 1):
            r = rest_by_id[s["candidate_id"]]
            hard_times.append(float(r["hard_runtime_s"]))
            verified.append({
                "candidate_id": s["candidate_id"],
                "fingerprint": s["fingerprint"],
                "j_pr": float(s["j_pr"]),
                "j_dev": float(s["j_dev"]),
                "c_star": float(r["c_star"]),
                "j_shgdp": float(r["j_shgdp"]),
                "j_shgdp_025": float(r["j_shgdp_025"]),
                "hard_pass": bool(r["hard_pass"]),
                "n_rg_star": r["n_rg_star"],
                "n_sw_star": r["n_sw_star"],
                "shortlist": False,
                "H_index": rank,
                "hard_runtime_s": float(r["hard_runtime_s"]),
            })
            se2_by_id[s["candidate_id"]] = np.asarray(s["se2"], dtype=np.float64)
    elif rest_ranked:
        for rank, s in enumerate(rest_ranked, start=SHORTLIST_K + 1):
            t1 = time.perf_counter()
            h, j025, _ = verify_pair(s["se2"])
            dt_h = time.perf_counter() - t1
            hard_times.append(float(dt_h))
            verified.append({
                "candidate_id": s["candidate_id"],
                "fingerprint": s["fingerprint"],
                "j_pr": float(s["j_pr"]),
                "j_dev": float(s["j_dev"]),
                "c_star": float(h.c_star),
                "j_shgdp": float(h.j_shgdp),
                "j_shgdp_025": float(j025),
                "hard_pass": bool(h.hard_pass),
                "n_rg_star": h.n_rg_star,
                "n_sw_star": h.n_sw_star,
                "shortlist": False,
                "H_index": rank,
                "hard_runtime_s": float(dt_h),
            })
            se2_by_id[s["candidate_id"]] = np.asarray(s["se2"], dtype=np.float64)
            h_by_id[s["candidate_id"]] = h
    hard_runtime_s = time.perf_counter() - t_hard
    verified_select = [verified[0]] + [v for v in verified[1:] if v.get("shortlist")]
    sel = _select_j_shgdp(verified_select)  # selection under lambda_opt
    if sel is None:
        selected_id = None
        final_se2 = np.asarray(tau0.se2, dtype=np.float64)
        hres = h0
        selected_j_shgdp_025 = float(j0_025)
    else:
        selected_id = sel["candidate_id"]
        final_se2 = se2_by_id[selected_id]
        hres = h_by_id[selected_id]
        selected_j_shgdp_025 = float(sel["j_shgdp_025"])
    if bool(getattr(rcfg, "stay_only", False)) and (
        not bool(hres.hard_pass) or float(hres.c_star) != 0.0
    ):
        selected_id = None
        hres = HgdpResult(
            hard_pass=False, log_s_h=float("-inf"), log_t_l=0.0,
            j_shgdp=float("inf"), n_rg_bar=None, n_sw_bar=None,
            best_path=None, n_rg_star=None, n_sw_star=None,
            c_star=float("inf"), failure_reason="path_only_requires_cstar0",
        )
        selected_j_shgdp_025 = float("inf")
    final_inputs = inp_by_id[selected_id] if selected_id else prepared["inputs0"]
    mean_wp = float(np.mean([s["n_waypoints"] for s in soft])) if soft else 0.0
    n_cand = len(verified) - 1
    cum = np.cumsum(hard_times) if hard_times else np.asarray([], dtype=np.float64)
    base_rt = float(proposal_runtime_s) + float(shortlist_runtime_s)
    hard_select_s = float(t_top_wall) if top_n else 0.0
    # Main metrics use shortlist-K wall time; anytime extras only affect curve_h/runtime.
    runtime_select = time.perf_counter() - t0 if not rest_ranked else base_rt + hard_select_s
    curve_runtime = {
        "H": list(HARD_H),
        "runtime_s": [
            base_rt + (float(cum[min(h, n_cand) - 1]) if min(h, n_cand) > 0 else 0.0)
            for h in HARD_H
        ],
    }
    return {
        "initial_se2": tau0.se2,
        "final_se2": final_se2,
        "final_inputs": final_inputs,
        "h0": h0,
        "hres": hres,
        "c_star0": c0,
        "j0": j0,
        "j0_025": j0_025,
        "selected_j_shgdp_025": selected_j_shgdp_025,
        "selected_id": selected_id,
        "n_soft": len(soft),
        "n_hard": SHORTLIST_K,
        "n_hgdp": 1 + SHORTLIST_K,
        "n_soft_forward": int(n_soft_forward),
        "n_soft_backward": int(n_soft_backward),
        "mean_waypoints": mean_wp,
        "proposal_runtime_s": float(proposal_runtime_s),
        "shortlist_runtime_s": float(shortlist_runtime_s),
        "preverification_runtime_s": float(preverification_runtime_s),
        "hard_runtime_s": hard_select_s,
        "runtime": runtime_select,
        "soft": soft,
        "hard_cands": [],
        "verified": verified_select,
        "verified_anytime": verified,
        # Report meter locked at Lambda=0.25 for cross-Lambda curves.
        "curve_b": _curve_vs_b(verified_select, c0, j0_025, key="j_shgdp_025"),
        "curve_h": _curve_vs_h(lambda h: verified[: 1 + min(h, n_cand)], c0, j0),
        "curve_runtime": curve_runtime,
        "ctrl0": ctrl0.numpy(),
        "lambda_opt": float(prepared.get("lambda_opt", 0.25)),
    }


def _save_trial_artifacts(out_dir: Path, split: str, task_id: str, method: str, seed: int, out: dict) -> dict:
    rel_json = Path("candidates") / split / task_id / f"{method}_seed{seed}.json"
    rel_npz = Path("candidates") / split / task_id / f"{method}_seed{seed}.npz"
    rel_traj = Path("trajectories") / split / task_id / f"{method}_seed{seed}.npz"
    soft_compact = []
    ctrls = []
    for s in out["soft"]:
        soft_compact.append({
            "candidate_id": s["candidate_id"],
            "chain": s.get("chain"),
            "step": s.get("step"),
            "fingerprint": s["fingerprint"],
            "j_pr": float(s["j_pr"]),
            "j_dev": float(s["j_dev"]),
            "terms": s.get("terms") or {},
            "stretch": s.get("stretch"),
            "stretch_fail": s.get("stretch_fail"),
            "self_intersection_fail": s.get("self_intersection_fail"),
            "eligible": s.get("eligible"),
            "duplicate": s.get("duplicate"),
            "shortlist": s.get("shortlist"),
            "in_domain": s.get("in_domain"),
        })
        ctrls.append(np.asarray(s["ctrl"], dtype=np.float64))
    hard_compact = []
    hard_ctrls = []
    hard_se2 = []
    for c in out["hard_cands"]:
        hard_compact.append({
            k: c[k] for k in c if k not in ("ctrl", "se2")
        })
        hard_ctrls.append(c["ctrl"])
        hard_se2.append(c["se2"])
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "task_id": task_id,
        "method": method,
        "seed": int(seed),
        "selected_id": out["selected_id"],
        "verified": out["verified"],
        "soft": soft_compact,
        "hard": hard_compact,
        "curve_b": out["curve_b"],
        "curve_h": out["curve_h"],
    }
    if out.get("verified_anytime") is not None:
        payload["verified_anytime"] = out["verified_anytime"]
        payload["anytime_H"] = max(0, len(out["verified_anytime"]) - 1)
    if out.get("curve_runtime") is not None:
        payload["curve_runtime"] = out["curve_runtime"]
    _atomic_write_json(out_dir / rel_json, payload)
    arrays = {
        "branch_convention": np.array(BRANCH_CONVENTION),
        "branch_policy": np.array(BRANCH_POLICY),
        "ctrl0": np.asarray(out["ctrl0"], dtype=np.float64),
        "initial_se2": np.asarray(out["initial_se2"], dtype=np.float64),
        "final_se2": np.asarray(out["final_se2"], dtype=np.float64),
    }
    if ctrls:
        arrays["soft_ctrl"] = np.stack(ctrls, axis=0)
    if hard_ctrls:
        arrays["hard_ctrl"] = np.stack(hard_ctrls, axis=0)
        arrays["hard_se2_len"] = np.asarray([x.shape[0] for x in hard_se2], dtype=np.int32)
    _atomic_savez(out_dir / rel_npz, **arrays)
    traj = {
        "branch_convention": np.array(BRANCH_CONVENTION),
        "branch_policy": np.array(BRANCH_POLICY),
        "initial_se2": np.asarray(out["initial_se2"], dtype=np.float64),
        "final_se2": np.asarray(out["final_se2"], dtype=np.float64),
    }
    if out.get("final_inputs") is not None:
        traj["final_valid"] = out["final_inputs"].valid.numpy()
        traj["final_drag_valid"] = out["final_inputs"].drag_valid.numpy()
    _atomic_savez(out_dir / rel_traj, **traj)
    return {
        "candidate_json": rel_json.as_posix(),
        "candidate_npz": rel_npz.as_posix(),
        "trajectory_npz": rel_traj.as_posix(),
    }


def run_object(
    object_id: str,
    *,
    split: str = "all",
    cohort_kind: str = "refinement",
    methods: list[str] | None = None,
    max_tasks: int | None = None,
    n_seeds: int | None = None,
    out_dir: Path | None = None,
    s_max: float | None = None,
    resume: bool = True,
    task_start: int = 0,
    task_end: int | None = None,
    max_new_trials: int | None = None,
    langevin_num_chains: int | None = None,
    langevin_num_steps: int | None = None,
    langevin_lr: float | None = None,
    langevin_noise_std: float | None = None,
    langevin_anneal_final_frac: float = 1.0,
    shortlist_policy: str = "chain_balanced",
    lambda_opt: float = 0.25,
    alpha_e_opt: float | None = None,
    hard_cap: int | None = None,
    bank_dir: Path | None = None,
    cohorts_path: Path | None = None,
    grasp_subset: str | None = None,
    task_cohort_key: str | None = None,
    task_ids: list[str] | None = None,
    campaign: str = CAMPAIGN,
    heartbeat_path: Path | None = None,
    ts_anneal_final: float | None = None,
    parallel_shortlist: bool = False,
    cold_timing: bool = False,
    trial_keys: set[tuple[str, str, int]] | None = None,
    verification_parallelism: str = "trajectory",
) -> Path:
    ensure_pythonpath()
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    cfg = load_config(str(cfg_path), data_mode="full")
    if abs(float(cfg.proposal.init_scale) - 0.5) > 1e-12:
        raise RuntimeError(f"init_scale must be 0.5, got {cfg.proposal.init_scale}")
    if abs(float(cfg.proposal.noise_std) - 0.5) > 1e-12:
        raise RuntimeError(f"noise_std must be 0.5, got {cfg.proposal.noise_std}")
    setup = {
        "num_chains": int(cfg.proposal.num_chains if langevin_num_chains is None else langevin_num_chains),
        "num_steps": int(cfg.proposal.num_gradient_steps if langevin_num_steps is None else langevin_num_steps),
        "lr": float(cfg.proposal.step_size if langevin_lr is None else langevin_lr),
        "noise_std": float(cfg.proposal.noise_std if langevin_noise_std is None else langevin_noise_std),
        "anneal_final_frac": float(langevin_anneal_final_frac),
        "shortlist_policy": shortlist_policy,
    }
    if setup["num_chains"] * (setup["num_steps"] + 1) != SOFT_EVALS:
        raise ValueError("Langevin setup must use exactly 110 soft states")
    if setup["num_chains"] <= 0 or setup["num_steps"] < 0 or setup["lr"] <= 0.0 or setup["noise_std"] < 0.0:
        raise ValueError("invalid Langevin setup")
    if not 0.0 <= setup["anneal_final_frac"] <= 1.0:
        raise ValueError("anneal_final_frac must be in [0, 1]")
    methods = [_normalize_method(m) for m in (methods or ALL_METHODS)]
    for m in methods:
        _optimizer_name(m)
        if m != "cma_hard":
            _objective_name(m)
    seeds = list(cfg.proposal.seeds)
    if n_seeds is not None:
        seeds = seeds[: int(n_seeds)]
    s_max_v = _load_s_max(object_id, s_max)
    hard_cap_v = None if hard_cap is None else int(hard_cap)
    cohort_file = Path(cohorts_path) if cohorts_path else (RAL_V2_ROOT / object_id / "cohorts.json")
    cohorts = json.loads(cohort_file.read_text())
    if (
        cohort_kind == "refinement"
        and cohorts.get("refinement_protocol") not in (REFINEMENT_PROTOCOL, "known_connected_paired_v1")
    ):
        raise RuntimeError(f"cohorts must be rematched ({REFINEMENT_PROTOCOL})")
    cohort_hash = str(cohorts["split_hash"])
    if task_cohort_key:
        keys = (task_cohort_key,)
    elif cohort_kind == "repair":
        if split == "calibration":
            keys = ("repair_calibration",)
        elif split == "test":
            keys = ("repair_test",)
        else:
            keys = ("repair_calibration", "repair_test")
    else:
        if split == "calibration":
            keys = ("refinement_calibration",)
        elif split == "test":
            keys = ("refinement_test",)
        else:
            keys = ("refinement_calibration", "refinement_test")
    if task_ids is not None:
        key = task_cohort_key or "full_plan"
        tasks = [(key, eid) for eid in task_ids]
    else:
        tasks = []
        for k in keys:
            for eid in cohorts.get(k) or []:
                tasks.append((k, eid))
    tasks = tasks[task_start:task_end]
    if max_tasks is not None:
        tasks = tasks[: int(max_tasks)]

    default_out = "RAL_E04_scalar" if cohort_kind == "repair" else "RAL_E03_matched_v3"
    out_dir = Path(out_dir) if out_dir else (RAL_V2_ROOT / object_id / "results" / default_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scales_sum = load_e02_sum_scales(object_id, campaign)
    prior = prior_spec(float(lambda_opt))
    protocol_hash = stable_hash({
        "protocol_version": PROTOCOL_VERSION,
        "campaign": campaign,
        "prior_spec": prior,
        "proposed_method": "esdp_cma",
        "config_hash": cfg.config_hash,
        "cohort_hash": cohort_hash,
        "init_scale": cfg.proposal.init_scale,
        "langevin_setup": setup,
        "cma_popsize": CMA_POPSIZE,
        "cma_updates": CMA_UPDATES,
        "s_max": s_max_v,
        "geometric_filter": False,
        "soft_evals": SOFT_EVALS,
        "shortlist_k": SHORTLIST_K,
        "sigma_esdp": scales_sum.scale_sdp,
        "sigma_pos": scales_sum.scale_pos,
        "bounds": workspace_bounds_hash(),
        "lambda_opt": float(lambda_opt),
        "alpha_e_opt": float(
            cfg.surrogate.gamma_e if alpha_e_opt is None else alpha_e_opt
        ),
        "hard_cap": hard_cap_v,
        "cma_seed_zero": int(os.environ.get("DRAG_CMA_SEED_ZERO", "0")),
        "verification_parallelism": verification_parallelism,
        "cold_timing": cold_timing,
    })
    manifest = {
        "experiment_id": "RAL_E03",
        "protocol_version": PROTOCOL_VERSION,
        "campaign": campaign,
        "prior_spec": prior,
        "protocol_hash": protocol_hash,
        "proposed_method": "esdp_cma",
        "object_id": object_id,
        "config_hash": cfg.config_hash,
        "cohort_hash": cohort_hash,
        "s_max": s_max_v,
        "geometric_filter": False,
        "methods": methods,
        "seeds": seeds,
        "soft_evals": SOFT_EVALS,
        "shortlist_k": SHORTLIST_K,
        "hard_cma_H": list(HARD_H),
        "hard_cap": hard_cap_v,
        "cma_seed_zero": int(os.environ.get("DRAG_CMA_SEED_ZERO", "0")),
        "verification_parallelism": verification_parallelism,
        "cold_timing": cold_timing,
        "cma_popsize": CMA_POPSIZE,
        "cma_updates": CMA_UPDATES,
        "langevin_setup": setup,
        "lambda_opt": float(lambda_opt),
        "alpha_e_opt": float(
            cfg.surrogate.gamma_e if alpha_e_opt is None else alpha_e_opt
        ),
        "sigma_esdp": scales_sum.scale_sdp,
        "sigma_pos": scales_sum.scale_pos,
        "fa_ckpt": cfg.paths.family_aware_checkpoint,
        "go_ckpt": cfg.paths.grasp_only_checkpoint,
        "fa_ckpt_sha1": file_sha1(cfg.paths.family_aware_checkpoint),
        "bounds_hash": workspace_bounds_hash(),
    }
    write_json(out_dir / "run_manifest.json", manifest)

    spec = get_object(object_id)
    gman = load_grasp_manifest(object_id)
    subset_name = grasp_subset or cfg.grasp_subset
    subset = list(gman[f"{subset_name}_indices"])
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
    grasp_feat_sub = grasp_feat[subset]
    bank = Path(bank_dir) if bank_dir else (RAL_V2_ROOT / object_id / "straight_bank")

    if resume:
        assert_jsonl_current(out_dir / "trials.jsonl", config_hash=protocol_hash, campaign=campaign)
    resume_h = JsonlResume(
        out_dir / "trials.jsonl",
        ("object_id", "split", "task_id", "method", "seed"),
        config_hash=protocol_hash,
        resume=resume,
        cohort_hash=cohort_hash,
    )
    if heartbeat_path is not None:
        write_heartbeat(heartbeat_path, {
            "stage": "opt", "n_done": len(resume_h.rows), "object_id": object_id,
        })
    n_new = 0
    recycle = False
    anytime_pool = None
    n_w = workers_from_env()
    if n_w > 0 and (parallel_shortlist or any(m in ("cma_j_esdp", "cma_j_esdp_stay", "cma_hard") for m in methods)):
        if verification_parallelism == "grasp_slice":
            from new_experiment.ral_v2.analytic_rerun.timing import GraspSlicePool
            anytime_pool = GraspSlicePool(object_id, subset_name, n_w)
        elif verification_parallelism == "trajectory":
            anytime_pool = AnytimePool(object_id, subset_name, n_w)
        else:
            raise ValueError(verification_parallelism)
        print(f"[anytime] workers={n_w} subset={subset_name}", flush=True)

    for ti, (cohort_key, eid) in enumerate(tasks):
        npz = dict(np.load(bank / f"{eid}.npz", allow_pickle=False))
        if "witness_se2" in npz or "witness_ctrl" in npz:
            raise RuntimeError(f"{eid}: optimizer bank leaked witness path")
        se2 = np.asarray(npz["se2"], dtype=np.float64)
        pos0 = torch.as_tensor(npz["pos0"], dtype=torch.float32)
        rot0 = torch.as_tensor(npz["rot0"], dtype=torch.float32)
        env_pack = {
            "robot": robot, "obj_cmodel": obj_cmodel, "grasp_by_id": grasp_by_id,
            "grasp_ids": grasp_ids, "fa_rt": fa_rt, "h_e": h_e, "t_e": t_e,
            "go_rt": go_rt, "go_h_e": go_h_e, "go_t_e": go_t_e,
            "grasp_feat_sub": grasp_feat_sub, "object_radius": float(spec.object_radius),
            "pos0": pos0, "rot0": rot0, "anytime_pool": anytime_pool,
        }
        for method in methods:
            prepared = None
            for seed in seeds:
                if trial_keys is not None and (eid, method, int(seed)) not in trial_keys:
                    continue
                key = (object_id, cohort_key, eid, method, str(seed))
                if resume_h.has(*key):
                    continue
                # legacy hard-CMA rows were logged as cma_hard_lex
                if method == "cma_hard" and resume_h.has(
                    object_id, cohort_key, eid, "cma_hard_lex", str(seed)
                ):
                    continue
                if prepared is None:
                    t_prep = time.perf_counter()
                    prepared = _prepare_task(
                        env_pack, cfg, method, se2, s_max_v, scales_sum, setup,
                        lambda_opt=float(lambda_opt),
                        alpha_e_opt=alpha_e_opt,
                    )
                    prepared["prepare_runtime_s"] = time.perf_counter() - t_prep
                    prepared["hard_cap"] = hard_cap_v
                    prepared["ts_anneal_final"] = ts_anneal_final
                    prepared["parallel_shortlist"] = bool(parallel_shortlist)
                if cold_timing:
                    from new_experiment.core.repair_v2 import _pose_qlist_cache
                    _pose_qlist_cache.clear()
                    if anytime_pool is not None:
                        anytime_pool.cache_epoch += 1
                out = run_trial(env_pack, prepared, method, int(seed))
                paths = _save_trial_artifacts(out_dir, cohort_key, eid, method, int(seed), out)
                h1 = out["hres"]
                row = {
                    "object_id": object_id,
                    "split": cohort_key,
                    "task_id": eid,
                    "method": method,
                    "seed": int(seed),
                    "config_hash": protocol_hash,
                    "campaign": campaign,
                    "prior_spec": prior,
                    "cohort_hash": cohort_hash,
                    "s_max": float(s_max_v),
                    "lambda_opt": float(lambda_opt),
                    "alpha_e_opt": float(prepared["alpha_e_opt"]),
                    "initial_c_star": float(out["c_star0"]),
                    "initial_j_shgdp": float(out["j0"]),
                    "initial_j_shgdp_025": float(out.get("j0_025", out["j0"])),
                    "initial_hard_pass": bool(out["h0"].hard_pass),
                    "final_c_star": float(h1.c_star),
                    "final_j_shgdp": float(h1.j_shgdp),
                    "final_j_shgdp_025": float(
                        out["selected_j_shgdp_025"]
                    ),
                    "final_hard_pass": bool(h1.hard_pass),
                    "zero_release": bool(float(h1.c_star) == 0.0 and h1.hard_pass),
                    "selected_id": out["selected_id"],
                    "n_soft": int(out["n_soft"]),
                    "n_hard": int(out["n_hard"]),
                    "n_hgdp": int(out["n_hgdp"]),
                    "n_soft_forward": int(out["n_soft_forward"]),
                    "n_soft_backward": int(out["n_soft_backward"]),
                    "mean_waypoints": float(out["mean_waypoints"]),
                    "proposal_runtime_s": float(out["proposal_runtime_s"]),
                    "shortlist_runtime_s": float(out["shortlist_runtime_s"]),
                    "preverification_runtime_s": float(out.get("preverification_runtime_s", 0.0)),
                    "hard_runtime_s": float(out["hard_runtime_s"]),
                    "runtime_s": float(out["runtime"]),
                    "prepare_runtime_s": float(prepared["prepare_runtime_s"]),
                    "failure_reason": None if out["selected_id"] else "no_hard_pass",
                    **paths,
                }
                resume_h.commit(row)
                n_new += 1
                if heartbeat_path is not None:
                    write_heartbeat(heartbeat_path, {
                        "stage": "opt", "eid": eid, "method": method, "seed": int(seed),
                        "n_done": len(resume_h.rows),
                    })
                print(
                    f"[{ti+1}/{len(tasks)}] {eid[:8]} {method} seed={seed} "
                    f"C*{row['initial_c_star']}->{row['final_c_star']} "
                    f"soft={row['n_soft']} hard={row['n_hard']} t={row['runtime_s']:.1f}s",
                    flush=True,
                )
                del out
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if max_new_trials is not None and n_new >= int(max_new_trials):
                    recycle = True
                    print(
                        f"[recycle] reached max_new_trials={max_new_trials}; exiting for fresh process",
                        flush=True,
                    )
                    break
            prepared = None
            gc.collect()
            if recycle:
                break
        if recycle:
            break

    rows = resume_h.rows
    # Rebuild curves from all committed artifacts (resume-safe).
    curves = {"protocol_hash": protocol_hash, "trials": []}
    for r in rows:
        blob = json.loads((out_dir / r["candidate_json"]).read_text(encoding="utf-8"))
        curves["trials"].append({
            "task_id": r["task_id"],
            "split": r["split"],
            "method": r["method"],
            "seed": int(r["seed"]),
            "curve_b": blob.get("curve_b"),
            "curve_h": blob.get("curve_h"),
        })
    write_json(out_dir / "curves.json", curves)
    write_parquet(out_dir / "trials.parquet", rows)
    write_csv(out_dir / "trials.csv", rows)
    write_json(out_dir / "e03_results.json", {
        "experiment_id": "RAL_E03",
        "protocol_version": PROTOCOL_VERSION,
        "campaign": campaign,
        "prior_spec": prior,
        "protocol_hash": protocol_hash,
        "object_id": object_id,
        "n_rows": len(rows),
        "methods": methods,
        "cohort_hash": cohort_hash,
        "recycled": bool(recycle),
        "n_new_this_process": int(n_new),
    })
    if not recycle:
        write_job_done(
            out_dir / "trials.done.json",
            job=f"opt_{object_id}_{cohort_kind}",
            artifact=out_dir / "trials.jsonl",
            n=len(rows),
            extra={"config_hash": protocol_hash, "methods": methods},
        )
    if anytime_pool is not None:
        anytime_pool.close()
    if recycle:
        # Special exit so watchdog knows this is a healthy recycle, not a crash.
        raise SystemExit(75)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="RAL-E03 matched refinement")
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--s-max", type=float, default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--split", choices=("calibration", "test", "all"), default="all")
    ap.add_argument("--cohort-kind", choices=("refinement", "repair"), default="refinement")
    ap.add_argument("--task-start", type=int, default=0)
    ap.add_argument("--task-end", type=int, default=None)
    ap.add_argument("--max-new-trials", type=int, default=None,
                    help="exit after N newly completed trials (process recycle)")
    ap.add_argument("--langevin-num-chains", type=int, default=None)
    ap.add_argument("--langevin-num-steps", type=int, default=None)
    ap.add_argument("--langevin-lr", type=float, default=None)
    ap.add_argument("--langevin-noise-std", type=float, default=None)
    ap.add_argument("--langevin-anneal-final-frac", type=float, default=1.0)
    ap.add_argument("--shortlist-policy", choices=("global", "chain_balanced"), default="chain_balanced")
    ap.add_argument("--lambda-opt", type=float, default=0.25,
                    help="Lambda for soft J_esdp and hard selection; report meter stays 0.25")
    ap.add_argument("--alpha-e-opt", type=float, default=None,
                    help="alpha_e for the EBM gate (default: object config)")
    ap.add_argument("--hard-cap", type=int, default=None,
                    help="max HG-DP verifies per trial (default: 110 for cma_j_esdp)")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--bank-dir", default="")
    ap.add_argument("--cohorts-path", default="")
    ap.add_argument("--grasp-subset", default="")
    ap.add_argument("--task-cohort-key", default="")
    ap.add_argument("--campaign", default=CAMPAIGN)
    args = ap.parse_args()
    out = run_object(
        args.object_id,
        split=args.split,
        cohort_kind=args.cohort_kind,
        methods=args.methods,
        max_tasks=args.max_tasks,
        n_seeds=args.n_seeds,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        s_max=args.s_max,
        resume=args.resume,
        task_start=args.task_start,
        task_end=args.task_end,
        max_new_trials=args.max_new_trials,
        langevin_num_chains=args.langevin_num_chains,
        langevin_num_steps=args.langevin_num_steps,
        langevin_lr=args.langevin_lr,
        langevin_noise_std=args.langevin_noise_std,
        langevin_anneal_final_frac=args.langevin_anneal_final_frac,
        shortlist_policy=args.shortlist_policy,
        lambda_opt=args.lambda_opt,
        alpha_e_opt=args.alpha_e_opt,
        hard_cap=args.hard_cap,
        bank_dir=Path(args.bank_dir) if args.bank_dir else None,
        cohorts_path=Path(args.cohorts_path) if args.cohorts_path else None,
        grasp_subset=args.grasp_subset or None,
        task_cohort_key=args.task_cohort_key or None,
        campaign=args.campaign,
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
