"""CMA-ES baselines on interior B-spline control offsets.

Hard optimization ranks by lexicographic ``(C*, J_shgdp)``; hard-fail is ``+inf``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
import os
from typing import Any, Callable, Sequence

import numpy as np
import torch

from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    assert_se2_in_ebm_domain,
    project_control_xy,
)
from new_experiment.core.bspline import resample_once
from new_experiment.core.hgdp import HgdpResult
from new_experiment.core.selection import Candidate, select_hard_output


@dataclass
class CmaesResult:
    best_se2: np.ndarray | None
    best_ctrl: np.ndarray | None
    best_hres: HgdpResult | None
    n_hgdp: int
    candidates: list[tuple[np.ndarray, np.ndarray, HgdpResult]]


@dataclass
class CmaesSurrogateCandidate:
    score: float
    se2: np.ndarray
    ctrl: np.ndarray
    j_dev: float = 0.0
    candidate_id: str = ""


@dataclass
class CmaesSurrogateResult:
    candidates: list[CmaesSurrogateCandidate]
    n_evals: int
    popsize: int
    n_updates: int = 0


@dataclass
class CmaesHardOracleCandidate:
    generation: int
    index: int
    candidate_id: str
    ctrl: np.ndarray
    se2: np.ndarray
    j_dev: float
    hres: HgdpResult
    j_shgdp_fitness: float
    finite: bool
    runtime_s: float
    anatomy: dict[str, Any] | None = None


@dataclass
class CmaesHardOracleResult:
    candidates: list[CmaesHardOracleCandidate]
    n_hgdp: int
    popsize: int
    n_generations: int
    n_updates: int
    n_all_inf_generations: int
    sigma0: float
    generation_elapsed_s: list[float] = field(default_factory=list)


def effective_cma_seed(seed: int) -> int:
    """pycma interprets zero as random. New campaigns fix it explicitly."""
    return int(os.environ.get("DRAG_CMA_SEED_ZERO", "0")) if int(seed) == 0 else int(seed)


def _scalar_hard(h: HgdpResult) -> float:
    if not h.hard_pass:
        return 1e6
    return float(h.j_shgdp)


def j_shgdp_fitness(h: HgdpResult) -> float:
    """Logged ``J_shgdp``; hard-fail is ``+inf``."""
    if not bool(h.hard_pass):
        return float("inf")
    return float(h.j_shgdp)


def lex_hard_key(h: HgdpResult) -> tuple[float, float]:
    """Lexicographic ``(C*, J_shgdp)``; hard-fail is ``(+inf, +inf)``."""
    if not bool(h.hard_pass):
        return (float("inf"), float("inf"))
    return (float(h.c_star), float(h.j_shgdp))


def rank_j_shgdp_fitness(values: Sequence[float]) -> list[float]:
    """Minimize ranks: finite ``J_shgdp`` ordered ascending; all ``+inf`` tied worst."""
    vals = [float(v) for v in values]
    finite_idx = [i for i, v in enumerate(vals) if math.isfinite(v)]
    ranks = [0.0] * len(vals)
    if not finite_idx:
        return ranks
    order = sorted(finite_idx, key=lambda i: vals[i])
    for rank, i in enumerate(order):
        ranks[i] = float(rank)
    worst = float(len(finite_idx))
    for i, v in enumerate(vals):
        if not math.isfinite(v):
            ranks[i] = worst
    return ranks


def rank_lex_fitness(keys: Sequence[tuple[float, float]]) -> list[float]:
    """Minimize ranks by ``(C*, J)``; non-finite keys tied worst."""
    pairs = [(float(c), float(j)) for c, j in keys]
    finite_idx = [i for i, (c, j) in enumerate(pairs) if math.isfinite(c) and math.isfinite(j)]
    ranks = [0.0] * len(pairs)
    if not finite_idx:
        return ranks
    order = sorted(finite_idx, key=lambda i: pairs[i])
    for rank, i in enumerate(order):
        ranks[i] = float(rank)
    worst = float(len(finite_idx))
    for i, (c, j) in enumerate(pairs):
        if not (math.isfinite(c) and math.isfinite(j)):
            ranks[i] = worst
    return ranks


def sigma0_e05_from_scales_plan(
    scales_plan: Sequence[tuple[float, int]],
    *,
    rms_scale: float,
    base_sigma: float = 0.3,
) -> float:
    """E05 hard-oracle ``sigma0`` from frozen multiscale init plan."""
    total = 0
    acc = 0.0
    for scale, n in scales_plan:
        ni = int(n)
        if ni < 0:
            raise ValueError(f"scales_plan count must be non-negative, got {n}")
        total += ni
        acc += float(ni) * float(scale) ** 2
    if total != 10:
        raise ValueError(f"E05 scales_plan must sum to 10 chains, got {total}")
    if float(rms_scale) <= 0.0 or float(base_sigma) <= 0.0:
        raise ValueError("rms_scale and base_sigma must be positive")
    return float(base_sigma) * float(rms_scale) * float(math.sqrt(acc / 10.0))


def _run_cma(dim: int, budget: int, seed: int, sigma0: float, objective: Callable[[np.ndarray], float]) -> int:
    import cma

    budget_i = max(1, int(budget))
    default_popsize = 4 + int(3 * np.log(max(dim, 2)))
    popsize = max(4, min(default_popsize, budget_i))
    opts = {
        "seed": effective_cma_seed(seed),
        "popsize": popsize,
        "verbose": -9,
        "verb_log": 0,
        "verb_disp": 0,
    }
    es = cma.CMAEvolutionStrategy(dim * [0.0], float(sigma0), opts)
    n_eval = 0
    while not es.stop() and n_eval + popsize <= budget_i:
        xs = es.ask()
        vals = [objective(x) for x in xs]
        n_eval += len(xs)
        es.tell(xs, vals)
    remaining = budget_i - n_eval
    if remaining > 0 and not es.stop():
        for x in es.ask()[:remaining]:
            objective(x)
            n_eval += 1
    return popsize


def run_cmaes_surrogate(
    ctrl0: np.ndarray | torch.Tensor,
    *,
    interior_mask: np.ndarray,
    score_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    budget: int,
    seed: int,
    sigma0: float,
    opt_scale_xy: float,
    opt_scale_theta: float,
) -> CmaesSurrogateResult:
    """Generate proposals by minimizing a cheap surrogate with CMA-ES."""
    ctrl0_np = np.asarray(ctrl0, dtype=np.float64)
    n_int = int(interior_mask.sum())
    if n_int <= 0:
        raise ValueError("interior_mask selects no free controls")
    scale = np.array([opt_scale_xy, opt_scale_xy, opt_scale_theta], dtype=np.float64)
    dim = n_int * 3
    candidates: list[CmaesSurrogateCandidate] = []

    def _objective(x: np.ndarray) -> float:
        delta = np.asarray(x, dtype=np.float64).reshape(n_int, 3) * scale[None, :]
        ctrl = ctrl0_np.copy()
        ctrl[interior_mask] = ctrl0_np[interior_mask] + delta
        ctrl = project_control_xy(ctrl, free_mask=interior_mask, bounds=EBM_HARD_BOUNDS)
        score, se2 = score_fn(ctrl)
        assert_se2_in_ebm_domain(se2, name="cmaes_surrogate_se2")
        candidates.append(CmaesSurrogateCandidate(
            float(score), np.asarray(se2), ctrl, candidate_id=f"cma_s_{len(candidates)}",
        ))
        return float(score)

    popsize = _run_cma(dim, budget, seed, sigma0, _objective)
    return CmaesSurrogateResult(candidates, len(candidates), popsize)


def run_cmaes_surrogate_fixed110(
    ctrl0: np.ndarray | torch.Tensor,
    *,
    interior_mask: np.ndarray,
    score_fn: Callable[[np.ndarray], tuple[float, float, np.ndarray]] | None = None,
    score_batch_fn: Callable[
        [list[np.ndarray]], list[tuple[float, float, np.ndarray]]
    ] | None = None,
    seed: int,
    sigma0: float,
    opt_scale_xy: float,
    opt_scale_theta: float,
    popsize: int = 10,
    n_updates: int = 10,
    before_generation: Callable[[int], None] | None = None,
) -> CmaesSurrogateResult:
    """Fixed E04 CMA: popsize×(1+n_updates)=110 soft evals, no restart.

    Prefer ``score_batch_fn(ctrls)`` so one generation can share a single
    EBM forward across the population; otherwise falls back to ``score_fn``.
    """
    import cma

    if score_fn is None and score_batch_fn is None:
        raise ValueError("score_fn or score_batch_fn required")
    ctrl0_np = np.asarray(ctrl0, dtype=np.float64)
    n_int = int(interior_mask.sum())
    if n_int <= 0:
        raise ValueError("interior_mask selects no free controls")
    if int(popsize) < 2 or int(n_updates) < 0:
        raise ValueError("popsize/n_updates invalid")
    scale = np.array([opt_scale_xy, opt_scale_xy, opt_scale_theta], dtype=np.float64)
    dim = n_int * 3
    candidates: list[CmaesSurrogateCandidate] = []
    opts = {
        "seed": effective_cma_seed(seed),
        "popsize": int(popsize),
        "verbose": -9,
        "verb_log": 0,
        "verb_disp": 0,
    }
    es = cma.CMAEvolutionStrategy(dim * [0.0], float(sigma0), opts)

    def _decode(x: np.ndarray) -> np.ndarray:
        delta = np.asarray(x, dtype=np.float64).reshape(n_int, 3) * scale[None, :]
        ctrl = ctrl0_np.copy()
        ctrl[interior_mask] = ctrl0_np[interior_mask] + delta
        return project_control_xy(ctrl, free_mask=interior_mask, bounds=EBM_HARD_BOUNDS)

    for gen in range(int(n_updates) + 1):
        if before_generation is not None:
            before_generation(int(gen))
        xs = es.ask()
        if len(xs) != int(popsize):
            raise RuntimeError(f"CMA ask size {len(xs)} != popsize {popsize}")
        ctrls = [_decode(x) for x in xs]
        if score_batch_fn is not None:
            scored = score_batch_fn(ctrls)
        else:
            scored = [score_fn(ctrl) for ctrl in ctrls]
        if len(scored) != len(ctrls):
            raise RuntimeError("score_batch_fn size mismatch")
        vals = []
        for ctrl, (score, j_dev, se2) in zip(ctrls, scored):
            assert_se2_in_ebm_domain(se2, name="cmaes_surrogate_fixed_se2")
            cid = f"cma_g{gen}_{len(vals)}"
            candidates.append(CmaesSurrogateCandidate(
                float(score), np.asarray(se2, dtype=np.float64), ctrl,
                j_dev=float(j_dev), candidate_id=cid,
            ))
            vals.append(float(score))
        es.tell(xs, vals)
    want = int(popsize) * (int(n_updates) + 1)
    if len(candidates) != want:
        raise RuntimeError(f"CMA fixed evals {len(candidates)} != {want}")
    return CmaesSurrogateResult(candidates, len(candidates), int(popsize), n_updates=int(n_updates))


def run_cmaes_hard_oracle_rank(
    ctrl0: np.ndarray | torch.Tensor,
    *,
    interior_mask: np.ndarray,
    verify_fn: Callable[[np.ndarray], HgdpResult | tuple[HgdpResult, dict[str, Any] | None]],
    resample_kwargs: dict,
    degree: int,
    seed: int,
    sigma0: float,
    opt_scale_xy: float,
    opt_scale_theta: float,
    j_dev_fn: Callable[[np.ndarray], float] | None = None,
    ctrl_project_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    verify_many_fn: Callable[[list[np.ndarray]], list] | None = None,
    popsize: int = 10,
    n_generations: int = 11,
) -> CmaesHardOracleResult:
    """Fixed-budget hard CMA: fitness = lex ``(C*, J_shgdp)`` ranks; hard-fail = ``+inf``.

    ``popsize * n_generations`` HG-DP evaluations (default 10×11=110). No restart.
    If a generation is all ``+inf``, skip ``tell`` so mean/covariance/sigma stay fixed.
    """
    import cma

    ctrl0_np = np.asarray(ctrl0, dtype=np.float64)
    n_int = int(interior_mask.sum())
    if n_int <= 0:
        raise ValueError("interior_mask selects no free controls")
    if int(popsize) < 2 or int(n_generations) < 1:
        raise ValueError("popsize/n_generations invalid")
    if float(sigma0) <= 0.0:
        raise ValueError("sigma0 must be positive")
    scale = np.array([opt_scale_xy, opt_scale_xy, opt_scale_theta], dtype=np.float64)
    dim = n_int * 3
    candidates: list[CmaesHardOracleCandidate] = []
    n_all_inf = 0
    n_updates = 0
    opts = {
        "seed": effective_cma_seed(seed),
        "popsize": int(popsize),
        "verbose": -9,
        "verb_log": 0,
        "verb_disp": 0,
    }
    search_t0 = time.perf_counter()
    es = cma.CMAEvolutionStrategy(dim * [0.0], float(sigma0), opts)

    def _decode(x: np.ndarray) -> np.ndarray:
        delta = np.asarray(x, dtype=np.float64).reshape(n_int, 3) * scale[None, :]
        ctrl = ctrl0_np.copy()
        ctrl[interior_mask] = ctrl0_np[interior_mask] + delta
        ctrl = project_control_xy(ctrl, free_mask=interior_mask, bounds=EBM_HARD_BOUNDS)
        if ctrl_project_fn is not None:
            ctrl = np.asarray(ctrl_project_fn(ctrl), dtype=np.float64)
            ctrl = project_control_xy(ctrl, free_mask=interior_mask, bounds=EBM_HARD_BOUNDS)
        return ctrl

    generation_elapsed_s = []
    for gen in range(int(n_generations)):
        xs = es.ask()
        if len(xs) != int(popsize):
            raise RuntimeError(f"CMA ask size {len(xs)} != popsize {popsize}")
        fitness: list[tuple[float, float]] = []
        ctrls: list[np.ndarray] = []
        se2s: list[np.ndarray] = []
        for x in xs:
            ctrl = _decode(x)
            se2 = resample_once(ctrl, **resample_kwargs, degree=degree).se2
            assert_se2_in_ebm_domain(se2, name="cmaes_hard_oracle_se2")
            ctrls.append(ctrl)
            se2s.append(se2)
        t0 = time.perf_counter()
        outs = list(verify_many_fn(se2s) if verify_many_fn is not None else (verify_fn(s) for s in se2s))
        dt = (time.perf_counter() - t0) / max(len(se2s), 1)
        if len(outs) != len(se2s):
            raise RuntimeError(f"hard-oracle verify count {len(outs)} != {len(se2s)}")
        for idx, (ctrl, se2, out) in enumerate(zip(ctrls, se2s, outs)):
            if isinstance(out, tuple):
                h, anatomy = out[0], out[1]
            else:
                h, anatomy = out, None
            fit = j_shgdp_fitness(h)
            key = lex_hard_key(h)
            j_dev = float(j_dev_fn(ctrl)) if j_dev_fn is not None else 0.0
            cid = f"cma_hard_g{gen}_{idx}"
            candidates.append(CmaesHardOracleCandidate(
                generation=int(gen),
                index=int(idx),
                candidate_id=cid,
                ctrl=np.asarray(ctrl, dtype=np.float64),
                se2=np.asarray(se2, dtype=np.float64),
                j_dev=j_dev,
                hres=h,
                j_shgdp_fitness=float(fit),
                finite=bool(math.isfinite(fit)),
                runtime_s=float(dt),
                anatomy=anatomy,
            ))
            fitness.append(key)
        if all(not (math.isfinite(c) and math.isfinite(j)) for c, j in fitness):
            n_all_inf += 1
            generation_elapsed_s.append(time.perf_counter() - search_t0)
            continue
        es.tell(xs, rank_lex_fitness(fitness))
        n_updates += 1
        generation_elapsed_s.append(time.perf_counter() - search_t0)

    want = int(popsize) * int(n_generations)
    if len(candidates) != want:
        raise RuntimeError(f"hard-oracle CMA evals {len(candidates)} != {want}")
    return CmaesHardOracleResult(
        candidates=candidates,
        n_hgdp=len(candidates),
        popsize=int(popsize),
        n_generations=int(n_generations),
        n_updates=int(n_updates),
        n_all_inf_generations=int(n_all_inf),
        sigma0=float(sigma0),
        generation_elapsed_s=generation_elapsed_s,
    )


def run_cmaes(
    ctrl0: np.ndarray | torch.Tensor,
    *,
    interior_mask: np.ndarray,
    verify_fn: Callable[[np.ndarray], HgdpResult],
    resample_kwargs: dict,
    degree: int,
    budget: int,
    seed: int,
    sigma0: float = 0.05,
    opt_scale_xy: float = 0.05,
    opt_scale_theta: float = 0.3,
    tau0_hres: HgdpResult | None = None,
    tau0_dev: float = 0.0,
    use_dev: bool = True,
) -> CmaesResult:
    """Optimize interior deltas with CMA-ES under a hard HG-DP budget."""
    ctrl0_np = np.asarray(ctrl0, dtype=np.float64)
    n_int = int(interior_mask.sum())
    if n_int <= 0:
        raise ValueError("interior_mask selects no free controls")
    scale = np.array([opt_scale_xy, opt_scale_xy, opt_scale_theta], dtype=np.float64)
    dim = n_int * 3
    evaluated: list[tuple[np.ndarray, np.ndarray, HgdpResult]] = []

    def _decode(x: np.ndarray) -> np.ndarray:
        delta = np.asarray(x, dtype=np.float64).reshape(n_int, 3) * scale[None, :]
        ctrl = ctrl0_np.copy()
        ctrl[interior_mask] = ctrl0_np[interior_mask] + delta
        return project_control_xy(ctrl, free_mask=interior_mask, bounds=EBM_HARD_BOUNDS)

    def _objective(x: np.ndarray) -> float:
        ctrl = _decode(x)
        se2 = resample_once(ctrl, **resample_kwargs, degree=degree).se2
        assert_se2_in_ebm_domain(se2, name="cmaes_se2")
        h = verify_fn(se2)
        evaluated.append((se2, ctrl, h))
        return _scalar_hard(h)

    _run_cma(dim, budget, seed, sigma0, _objective)

    if not evaluated:
        return CmaesResult(None, None, None, 0, [])

    omega = []
    for i, (se2, ctrl, h) in enumerate(evaluated):
        if not h.hard_pass:
            continue
        d_dev = float(np.sum((ctrl[interior_mask] - ctrl0_np[interior_mask]) ** 2)) if use_dev else 0.0
        omega.append(Candidate(
            candidate_id=f"cma_{i}",
            j_shgdp=float(h.j_shgdp),
            dev=d_dev,
            hard_pass=True,
            c_star=float(h.c_star),
        ))
    tau0 = None
    if tau0_hres is not None and tau0_hres.hard_pass:
        tau0 = Candidate(
            candidate_id="tau0",
            j_shgdp=float(tau0_hres.j_shgdp),
            dev=float(tau0_dev) if use_dev else 0.0,
            hard_pass=True,
            is_initial=True,
            c_star=float(tau0_hres.c_star),
        )
    sel = select_hard_output(omega, tau0)
    if sel.selected is None:
        best_i = int(np.argmin([_scalar_hard(h) for _, _, h in evaluated]))
        se2, ctrl, h = evaluated[best_i]
        return CmaesResult(se2, ctrl, h, len(evaluated), evaluated)
    if sel.selected.candidate_id == "tau0" and tau0_hres is not None:
        return CmaesResult(None, ctrl0_np, tau0_hres, len(evaluated), evaluated)
    idx = int(sel.selected.candidate_id.split("_")[1])
    se2, ctrl, h = evaluated[idx]
    return CmaesResult(se2, ctrl, h, len(evaluated), evaluated)
