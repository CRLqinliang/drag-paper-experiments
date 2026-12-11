"""Exp.1 common-pool β ablation: family-aware (+β) vs grasp-only (−β) SoftDP.

Reuses the existing Exp.1 proposal pool's hard HG-DP metrics
(``j_shgdp``, ``n_sw_bar``, ``n_sw_star``, ``n_rg_*``) and re-scores the
same candidate geometries with both EBMs. SoftDP / HG-DP mode layout
``u=(g, beta)`` is unchanged; only the local cost differs (−β broadcasts
grasp-level cost across families).

Primary reports (K=3):
  - Spearman/Kendall of ``J_sdp`` vs ``J_shgdp`` and vs ``N_sw_bar``
  - Top-K hard-pass mean ``N_sw_bar``, ``N_sw_star``, ``J_shgdp`` (and N_rg)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.exp1_metrics import PoolEntry, g_k, h_k, top_k_indices
from experiment.protocol_v2.exp1_v2 import generate_unique_candidates
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.proposal import ProposalWeights, compute_j_pr
from experiment.protocol_v2.repair_v2 import RepairConfig
from experiment.protocol_v2.stats import bootstrap_ci

METHODS = ("ebm_softdp_plus_beta", "ebm_softdp_no_beta")
K_REPORT = 3


@dataclass(frozen=True)
class AblationEntry:
    proposal_id: str
    j_sdp_plus_beta: float
    j_sdp_no_beta: float
    j_pos_plus_beta: float
    j_pos_no_beta: float
    j_shgdp: float
    hard_pass: bool
    n_sw_bar: float | None
    n_rg_bar: float | None
    n_sw_star: int | None
    n_rg_star: int | None
    match_ok: bool
    j_sdp_plus_rel_err: float


def _spearman_kendall(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    if x.size < 2:
        return None, None
    try:
        from scipy.stats import kendalltau, spearmanr
    except ImportError:
        return None, None
    rho = float(spearmanr(x, y).statistic)
    tau = float(kendalltau(x, y).statistic)
    return rho, tau


def score_se2_list(
    unique_se2: list[np.ndarray],
    unique_svals: list[np.ndarray],
    unique_deltas: list[torch.Tensor],
    ctrl0: torch.Tensor,
    local_cost_fn,
    action_mat: torch.Tensor,
    weights: ProposalWeights,
) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for se2, s_vals, delta in zip(unique_se2, unique_svals, unique_deltas):
        p_bar = torch.as_tensor(se2, dtype=torch.float64)
        _, terms = compute_j_pr(p_bar, s_vals, local_cost_fn, action_mat, ctrl0, delta, weights)
        out.append({"j_sdp": float(terms.j_sdp), "j_pos": float(terms.j_pos)})
    return out


def rescore_task_against_pool(
    *,
    task_id: str,
    pool_entries: list[dict],
    grasp_by_id: dict,
    grasp_ids: list[int],
    initial_se2: np.ndarray,
    pos0: torch.Tensor,
    rot0: torch.Tensor,
    fa_rt_plus: Any,
    fa_rt_no: Any,
    grasp_feat_cpu: torch.Tensor,
    h_e_plus: float,
    t_e_plus: float,
    h_e_no: float,
    t_e_no: float,
    weights: ProposalWeights,
    cfg: RepairConfig,
    seed: int,
    n_random: int = 4,
    n_optimized: int = 4,
    random_perturb_std: float = 0.02,
    match_rel_tol: float = 0.05,
) -> list[AblationEntry]:
    """Regenerate Exp.1 candidates with +β Langevin, score with both EBMs,
    join hard metrics from the saved pool by index (validated via +β J_sdp).
    """
    unique_se2, unique_svals, unique_deltas, ctrl0 = generate_unique_candidates(
        grasp_ids, initial_se2, pos0, rot0,
        fa_rt_plus, grasp_feat_cpu, h_e_plus, t_e_plus, weights, cfg,
        n_random=n_random, n_optimized=n_optimized,
        random_perturb_std=random_perturb_std, seed=seed,
    )
    if len(unique_se2) != len(pool_entries):
        raise RuntimeError(
            f"{task_id}: regenerated {len(unique_se2)} unique proposals but "
            f"saved pool has {len(pool_entries)} entries — seed/config mismatch."
        )

    K = len(grasp_ids)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    A = action_matrix(mode_index, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64)
    cost_plus = make_local_cost_fn(
        fa_rt_plus, grasp_feat_cpu, grasp_ids, pos0, rot0, h_e_plus, t_e_plus,
    )
    cost_no = make_local_cost_fn(
        fa_rt_no, grasp_feat_cpu, grasp_ids, pos0, rot0, h_e_no, t_e_no,
    )
    scores_plus = score_se2_list(
        unique_se2, unique_svals, unique_deltas, ctrl0, cost_plus, A, weights,
    )
    scores_no = score_se2_list(
        unique_se2, unique_svals, unique_deltas, ctrl0, cost_no, A, weights,
    )

    entries: list[AblationEntry] = []
    for i, saved in enumerate(pool_entries):
        stored = float(saved["scores"]["ebm_softdp"])
        regen = float(scores_plus[i]["j_sdp"])
        denom = max(abs(stored), 1e-6)
        rel_err = abs(regen - stored) / denom
        entries.append(AblationEntry(
            proposal_id=str(saved.get("proposal_id", f"{task_id}_p{i}")),
            j_sdp_plus_beta=regen,
            j_sdp_no_beta=float(scores_no[i]["j_sdp"]),
            j_pos_plus_beta=float(scores_plus[i]["j_pos"]),
            j_pos_no_beta=float(scores_no[i]["j_pos"]),
            j_shgdp=float(saved["j_shgdp"]),
            hard_pass=bool(saved["hard_pass"]),
            n_sw_bar=saved.get("n_sw_bar"),
            n_rg_bar=saved.get("n_rg_bar"),
            n_sw_star=saved.get("n_sw_star"),
            n_rg_star=saved.get("n_rg_star"),
            match_ok=bool(rel_err <= match_rel_tol),
            j_sdp_plus_rel_err=float(rel_err),
        ))
    return entries


def _as_pool_entry(e: AblationEntry, method: str) -> PoolEntry:
    score = e.j_sdp_plus_beta if method.endswith("plus_beta") else e.j_sdp_no_beta
    return PoolEntry(
        proposal_id=e.proposal_id,
        scores={method: score},
        j_shgdp=e.j_shgdp if e.hard_pass else float("inf"),
        hard_pass=e.hard_pass,
        n_rg_bar=e.n_rg_bar,
        n_sw_bar=e.n_sw_bar,
        n_rg_star=e.n_rg_star,
        n_sw_star=e.n_sw_star,
    )


def _topk_means(entries: Sequence[AblationEntry], method: str, k: int) -> dict[str, float]:
    pool = [_as_pool_entry(e, method) for e in entries]
    scores = np.array([p.scores[method] for p in pool], dtype=np.float64)
    idx = top_k_indices(scores, k)
    passed = [entries[int(i)] for i in idx if entries[int(i)].hard_pass]
    if not passed:
        return {
            "H_K": h_k(pool, method, k),
            "G_K": float("inf"),
            "mean_n_sw_bar": float("nan"),
            "mean_n_sw_star": float("nan"),
            "mean_n_rg_bar": float("nan"),
            "mean_n_rg_star": float("nan"),
            "n_passed_in_topk": 0,
        }

    def _mean(xs: list[float | None]) -> float:
        vals = [float(v) for v in xs if v is not None and np.isfinite(float(v))]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "H_K": h_k(pool, method, k),
        "G_K": g_k(pool, method, k),
        "mean_n_sw_bar": _mean([e.n_sw_bar for e in passed]),
        "mean_n_sw_star": _mean(
            [float(e.n_sw_star) if e.n_sw_star is not None else None for e in passed]
        ),
        "mean_n_rg_bar": _mean([e.n_rg_bar for e in passed]),
        "mean_n_rg_star": _mean(
            [float(e.n_rg_star) if e.n_rg_star is not None else None for e in passed]
        ),
        "n_passed_in_topk": len(passed),
    }


def aggregate_ablation(task_entries: dict[str, list[AblationEntry]], k: int = K_REPORT) -> dict:
    """Aggregate per-task ablation entries into the paper-facing summary."""
    methods = {
        "ebm_softdp_plus_beta": "j_sdp_plus_beta",
        "ebm_softdp_no_beta": "j_sdp_no_beta",
    }
    summary: dict[str, Any] = {"k": k, "n_tasks": len(task_entries), "methods": {}}

    match_fracs = []
    for tid, ents in task_entries.items():
        match_fracs.append(float(np.mean([1.0 if e.match_ok else 0.0 for e in ents])))
    summary["mean_pool_match_frac"] = float(np.mean(match_fracs)) if match_fracs else float("nan")
    summary["per_task_match_frac"] = {
        tid: float(np.mean([1.0 if e.match_ok else 0.0 for e in ents]))
        for tid, ents in task_entries.items()
    }

    for method, attr in methods.items():
        rhos_j, taus_j = [], []
        rhos_sw, taus_sw = [], []
        topk_rows = []
        for ents in task_entries.values():
            passed = [e for e in ents if e.hard_pass and e.n_sw_bar is not None]
            if len(passed) >= 2:
                sx = np.array([getattr(e, attr) for e in passed], dtype=np.float64)
                jy = np.array([e.j_shgdp for e in passed], dtype=np.float64)
                sw = np.array([float(e.n_sw_bar) for e in passed], dtype=np.float64)
                r, t = _spearman_kendall(sx, jy)
                if r is not None:
                    rhos_j.append(r)
                    taus_j.append(t)  # type: ignore[arg-type]
                r2, t2 = _spearman_kendall(sx, sw)
                if r2 is not None:
                    rhos_sw.append(r2)
                    taus_sw.append(t2)  # type: ignore[arg-type]
            topk_rows.append(_topk_means(ents, method, k))

        def _agg(xs: list[float]) -> dict:
            if not xs:
                return {"mean": None, "ci95": None, "n": 0}
            mean, ci = bootstrap_ci(xs)
            return {
                "mean": float(mean),
                "ci95": [float(ci[0]), float(ci[1])] if ci is not None else None,
                "n": len(xs),
            }

        def _mean_key(key: str) -> float:
            vals = [row[key] for row in topk_rows if np.isfinite(row[key])]
            return float(np.mean(vals)) if vals else float("nan")

        summary["methods"][method] = {
            "rho_vs_j_shgdp": _agg(rhos_j),
            "kappa_vs_j_shgdp": _agg(taus_j),
            "rho_vs_n_sw_bar": _agg(rhos_sw),
            "kappa_vs_n_sw_bar": _agg(taus_sw),
            "H_K_mean": _mean_key("H_K"),
            "G_K_mean": _mean_key("G_K"),
            "topk_mean_n_sw_bar": _mean_key("mean_n_sw_bar"),
            "topk_mean_n_sw_star": _mean_key("mean_n_sw_star"),
            "topk_mean_n_rg_bar": _mean_key("mean_n_rg_bar"),
            "topk_mean_n_rg_star": _mean_key("mean_n_rg_star"),
        }
    return summary


def write_ablation_tex(summary: dict, path: Path) -> None:
    methods = summary["methods"]
    k = summary["k"]

    def cell(method: str, key: str, fmt: str = ".3f", lower_better: bool = False) -> str:
        m = methods[method]
        if key.startswith("rho") or key.startswith("kappa"):
            block = m[key]
            if block["mean"] is None:
                return "--"
            mean = block["mean"]
            if not block.get("ci95"):
                return f"{mean:{fmt}}"
            lo, hi = block["ci95"]
            return (
                f"\\shortstack{{{mean:{fmt}}\\\\[-1pt]"
                f"{{\\tiny[{lo:{fmt}},\\,{hi:{fmt}}]}}}}"
            )
        val = m[key]
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            return "--"
        return f"{val:{fmt}}"

    rows = []
    for method, label in (
        ("ebm_softdp_plus_beta", r"$J_{\rm esdp}^{+\beta}$ (family-aware)"),
        ("ebm_softdp_no_beta", r"$J_{\rm esdp}^{-\beta}$ (grasp-only)"),
    ):
        rows.append(
            f"{label} & "
            f"{cell(method, 'rho_vs_j_shgdp')} & "
            f"{cell(method, 'rho_vs_n_sw_bar')} & "
            f"{cell(method, 'topk_mean_n_sw_bar', '.2f')} & "
            f"{cell(method, 'topk_mean_n_sw_star', '.2f')} & "
            f"{cell(method, 'topk_mean_n_rg_bar', '.2f')} & "
            f"{cell(method, 'G_K_mean', '.1f')} \\\\"
        )

    tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{Exp.~1 common-pool ablation: family-aware ($+\\beta$) vs grasp-only ($-\\beta$) SoftDP.
SoftDP/HG-DP mode layout is unchanged; $-\\beta$ broadcasts grasp-level cost across families.
$\\rho$ is Spearman (task-mean with bootstrap 95\\% CI). Top-$K$ means use hard-passed proposals in each score's top-$K$ ($K={k}$).}}
\\label{{tab:exp1_beta_ablation}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{lcccccc}}
\\toprule
\\textbf{{Score}} &
$\\boldsymbol{{\\rho}}$ vs $J_{{\\rm shgdp}}$ $\\uparrow$ &
$\\boldsymbol{{\\rho}}$ vs $\\bar N_{{\\rm sw}}$ $\\uparrow$ &
Top-$K$ $\\bar N_{{\\rm sw}}$ $\\downarrow$ &
Top-$K$ $N_{{\\rm sw}}^\\star$ $\\downarrow$ &
Top-$K$ $\\bar N_{{\\rm rg}}$ $\\downarrow$ &
$\\boldsymbol{{G_K}}$ $\\downarrow$ \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    path.write_text(tex)


def dump_task_entries(path: Path, task_entries: dict[str, list[AblationEntry]]) -> None:
    payload = {
        tid: [asdict(e) for e in ents]
        for tid, ents in task_entries.items()
    }
    path.write_text(json.dumps(payload, indent=2))


def load_saved_pools(pools_path: Path) -> dict[str, list[dict]]:
    data = json.loads(pools_path.read_text())
    if isinstance(data, list):
        return {t["task_id"]: t["pool"] for t in data}
    raise ValueError(f"Unexpected pools JSON structure in {pools_path}")
