"""BO-free dual-scale random B-spline common pool for prior-v7 Exp1/Exp2."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from experiment.protocol_v2.bspline import fit_initial_spline, resample_once
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.exp1_metrics import PoolEntry
from experiment.protocol_v2.exp1_v2 import FrozenScale, _se2_hash
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.proposal import ProposalWeights, compute_j_pr
from experiment.protocol_v2.repair_v2 import RepairConfig, _verify_se2


@dataclass(frozen=True)
class PriorV7TaskPool:
    task_id: str
    initial_hard_pass: bool
    pool: list[PoolEntry]
    candidate_meta: list[dict[str, Any]]


def generate_dual_scale_random_candidates(
    initial_se2: np.ndarray,
    cfg: RepairConfig,
    *,
    perturb_scales: list[float] | tuple[float, ...],
    n_random_per_scale: int,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[torch.Tensor], torch.Tensor, list[dict[str, Any]]]:
    """Reference trajectory + dual-scale random interior B-spline perturbations.

    No Langevin / EBM / BO. Returns unique candidates after SE(2) hash dedup.
    """
    c0 = fit_initial_spline(initial_se2, cfg.n_ctrl, degree=cfg.degree)
    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    n_int = cfg.n_ctrl - 2
    interior_mask = np.zeros(cfg.n_ctrl, dtype=bool)
    interior_mask[1:-1] = True
    tau0 = resample_once(c0, **cfg.resample_kwargs, degree=cfg.degree)

    candidate_se2: list[np.ndarray] = [tau0.se2]
    candidate_svals: list[np.ndarray] = [tau0.s_values]
    candidate_deltas: list[torch.Tensor] = [torch.zeros(n_int, 3, dtype=torch.float64)]
    meta: list[dict[str, Any]] = [{"source": "reference", "perturb_std": 0.0, "scale_idx": -1}]

    rng = np.random.default_rng(seed)
    for si, std in enumerate(perturb_scales):
        for _ in range(int(n_random_per_scale)):
            delta = torch.as_tensor(
                rng.normal(0.0, float(std), size=(n_int, 3)), dtype=torch.float64,
            )
            ctrl = ctrl0.clone()
            ctrl[interior_mask] = ctrl0[interior_mask] + delta
            r = resample_once(ctrl.numpy(), **cfg.resample_kwargs, degree=cfg.degree)
            candidate_se2.append(r.se2)
            candidate_svals.append(r.s_values)
            candidate_deltas.append(delta)
            meta.append({"source": "random", "perturb_std": float(std), "scale_idx": int(si)})

    seen: dict[str, int] = {}
    unique_idx: list[int] = []
    for i, se2 in enumerate(candidate_se2):
        h = _se2_hash(se2)
        if h not in seen:
            seen[h] = i
            unique_idx.append(i)

    return (
        [candidate_se2[i] for i in unique_idx],
        [candidate_svals[i] for i in unique_idx],
        [candidate_deltas[i] for i in unique_idx],
        ctrl0,
        [meta[i] for i in unique_idx],
    )


def build_prior_v7_pool_for_task(
    task_id: str,
    robot: Any,
    obj_cmodel: Any,
    grasp_by_id: dict,
    grasp_ids: list[int],
    initial_se2: np.ndarray,
    pos0: torch.Tensor,
    rot0: torch.Tensor,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    h_e: float,
    t_e: float,
    weights: ProposalWeights,
    cfg: RepairConfig,
    *,
    perturb_scales: list[float] | tuple[float, ...],
    n_random_per_scale: int,
    seed: int,
    frozen_scale: FrozenScale | None = None,
    grasp_only_rt: Any | None = None,
    grasp_only_h_e: float | None = None,
    grasp_only_t_e: float | None = None,
) -> PriorV7TaskPool:
    """Build one task's BO-free pool; one full HG-DP + SoftDP score per unique tau."""
    K = len(grasp_ids)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    A = action_matrix(mode_index, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64)
    local_cost_fn = make_local_cost_fn(fa_rt, grasp_feat_cpu, grasp_ids, pos0, rot0, h_e, t_e)
    go_cost_fn = None
    if grasp_only_rt is not None and grasp_only_h_e is not None and grasp_only_t_e is not None:
        go_cost_fn = make_local_cost_fn(
            grasp_only_rt, grasp_feat_cpu, grasp_ids, pos0, rot0,
            float(grasp_only_h_e), float(grasp_only_t_e),
        )

    unique_se2, unique_svals, unique_deltas, ctrl0, meta = generate_dual_scale_random_candidates(
        initial_se2, cfg,
        perturb_scales=perturb_scales,
        n_random_per_scale=n_random_per_scale,
        seed=seed,
    )

    raw_scores: list[dict[str, float]] = []
    hard_results = []
    for se2, s_vals, delta in zip(unique_se2, unique_svals, unique_deltas):
        p_bar = torch.as_tensor(se2, dtype=torch.float64)
        _, terms = compute_j_pr(
            p_bar, s_vals, local_cost_fn, A, ctrl0, delta, weights,
            mode_index=mode_index,
            lambda_rg=cfg.lambda_rg,
            lambda_sw=cfg.lambda_sw,
        )
        row = {
            "j_pos": float(terms.j_pos),
            "j_sdp": float(terms.j_sdp),
            "j_btl": float(terms.j_btl),
            "j_bal": float(terms.j_bal),
            "j_pr": float(terms.j_pr),
            "j_sdp_grasp_only": float("nan"),
        }
        if go_cost_fn is not None:
            _, go_terms = compute_j_pr(
                p_bar, s_vals, go_cost_fn, A, ctrl0, delta, weights,
                mode_index=mode_index,
                lambda_rg=cfg.lambda_rg,
                lambda_sw=cfg.lambda_sw,
            )
            row["j_sdp_grasp_only"] = float(go_terms.j_sdp)
        raw_scores.append(row)
        hard_results.append(
            _verify_se2(
                robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0, mode_index, cfg,
            )
        )

    if frozen_scale is not None:
        z_pos = np.array([frozen_scale.z("j_pos", s["j_pos"]) for s in raw_scores], dtype=np.float64)
        z_sdp = np.array([frozen_scale.z("j_sdp", s["j_sdp"]) for s in raw_scores], dtype=np.float64)
    else:
        def _z(key: str) -> np.ndarray:
            arr = np.array([s[key] for s in raw_scores], dtype=np.float64)
            std = arr.std()
            return (arr - arr.mean()) / std if std > 1e-9 else np.zeros_like(arr)
        z_pos, z_sdp = _z("j_pos"), _z("j_sdp")

    # Fixed seed for the stored random ranking (Exp2 uses multi-seed online).
    rng_scores = np.random.default_rng(seed + 1).random(len(raw_scores))

    pool: list[PoolEntry] = []
    for n, (res, raw) in enumerate(zip(hard_results, raw_scores)):
        scores = {
            "random": float(rng_scores[n]),
            "j_pos": float(raw["j_pos"]),
            "j_esdp": float(raw["j_sdp"]),
            "j_esdp_grasp_only": float(raw["j_sdp_grasp_only"]),
            "j_esdp_plus_pos": float(z_sdp[n] + z_pos[n]),
            # Legacy aliases used by older plot helpers.
            "ebm_only": float(raw["j_pos"]),
            "ebm_softdp": float(raw["j_sdp"]),
            "ebm_softdp_no_beta": float(raw["j_sdp_grasp_only"]),
            "sdp_plus_pose": float(z_sdp[n] + z_pos[n]),
        }
        pool.append(PoolEntry(
            proposal_id=f"{task_id}_p{n}",
            scores=scores,
            j_shgdp=res.j_shgdp,
            hard_pass=res.hard_pass,
            n_rg_bar=res.n_rg_bar,
            n_sw_bar=res.n_sw_bar,
            n_rg_star=res.n_rg_star,
            n_sw_star=res.n_sw_star,
            log_n_paths_by_k=res.log_n_paths_by_k,
            log_n_paths_total=res.log_n_paths_total,
            log_t_l=res.log_t_l,
            log_s_h_by_k=res.log_s_h_by_k,
            log_s_h=res.log_s_h,
            source=str(meta[n]["source"]),
        ))

    return PriorV7TaskPool(
        task_id=task_id,
        initial_hard_pass=bool(hard_results[0].hard_pass) if hard_results else False,
        pool=pool,
        candidate_meta=meta,
    )


def pool_entry_to_dict(e: PoolEntry) -> dict[str, Any]:
    return {
        "proposal_id": e.proposal_id,
        "scores": e.scores,
        "j_shgdp": e.j_shgdp,
        "hard_pass": e.hard_pass,
        "n_rg_bar": e.n_rg_bar,
        "n_sw_bar": e.n_sw_bar,
        "n_rg_star": e.n_rg_star,
        "n_sw_star": e.n_sw_star,
        "log_n_paths_by_k": list(e.log_n_paths_by_k) if e.log_n_paths_by_k is not None else None,
        "log_n_paths_total": e.log_n_paths_total,
        "log_t_l": e.log_t_l,
        "log_s_h_by_k": list(e.log_s_h_by_k) if e.log_s_h_by_k is not None else None,
        "log_s_h": e.log_s_h,
        "source": e.source,
    }


def fingerprint_se2_list(se2_list: list[np.ndarray]) -> str:
    h = hashlib.sha1()
    for se2 in se2_list:
        h.update(np.round(np.asarray(se2), decimals=4).tobytes())
    return h.hexdigest()[:16]
