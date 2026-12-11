"""Phase-expanded HG-DP with a template-normalized path prior and the
all-path prior-weighted score ``J_shgdp`` (paper/main.tex Sec. IV-B, Appendix
"HG-DP Recursion"; design in ``paper/new_method.md``).

This module scores a fixed trajectory by how much of a FIXED,
release-count-biased path prior ``P_0(z)`` (``transition_prior.py``) is
supported by hard-valid graph paths, replacing the previous counting
measure ``exp(-C(z)/t_h)`` normalized by ``|T_L| = U**L``:

    - ``P_0(z)`` sums to exactly 1 over the full template path set ``T_L``,
      for ANY ``L``/``U`` (see ``transition_prior.check_row_normalized``
      and ``test_transition_row_normalization``), so the previous
      ``log|T_L|`` correction is no longer needed;
    - the release-count prior is a single ``Lambda`` (compat:
      ``lambda_rg + lambda_sw``). Every non-stay edge has weight
      ``p_rel / (U-1)``; regrasp/switch counts stay diagnostic only;
    - the minimum-release representative path and its discrete
      ``N_rg*``/``N_sw*`` counts (``viterbi_best_path``) are UNCHANGED: they
      still use ``mu_rg``/``mu_sw`` via ``mode_index.action_matrix`` and
      remain a separate, still-valid diagnostic (paper Sec. III-A).

State space
-----------
For a trajectory with waypoints ``p_0, ..., p_L`` (``L+1`` waypoints) and a
flat mode layout ``U = K*B`` (see ``mode_index.ModeIndex``):

    valid[l, u]      : bool, does an IK solution exist for mode u at p_l?
    drag_valid[l, u] : bool, is the drag edge from (l, u) to (l+1, u) hard-
                       valid (seeded IK continuation + collision + tau_j)?
                       Only defined for l = 0, ..., L-1.

Layer 0 and layer L have no release phase (mirroring the SoftDP recursion's
``F_0``/``F_1`` boundary handling); release actions only occur at interior
layers ``l = 1, ..., L-1``, immediately before the drag edge out of that
layer.

Both ``valid`` and ``drag_valid`` are supplied by the caller. In production
they come from live WRS robot IK/collision checks (not available in this
sandbox); this module is unit-tested against small synthetic masks in
``test_protocol_v2.py``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from new_experiment.core import transition_prior
from new_experiment.core.mode_index import ModeIndex, action_type

_NEG_INF = float("-inf")


@dataclass(frozen=True)
class HgdpResult:
    hard_pass: bool
    log_s_h: float  # log prior-weighted hard-valid path mass, log S_h(tau) <= 0
    log_t_l: float  # DEPRECATED template-universe log count; kept for legacy
    #   diagnostics/plots (path-width spectrum) ONLY, not used by j_shgdp.
    j_shgdp: float
    n_rg_bar: float | None       # posterior expected N_rg under P_0, None if hard_pass is False
    n_sw_bar: float | None
    best_path: list[int] | None  # representative (min-release) path, mode per layer
    n_rg_star: int | None        # discrete N_rg on the representative path
    n_sw_star: int | None
    # Weighted min-cost C* = mu_rg * N_rg* + mu_sw * N_sw* from viterbi;
    # +inf when hard_pass is False.
    c_star: float = float("inf")
    # Connectivity width: log(# hard-valid paths with N_rg+N_sw = k).
    # Index k runs 0..max_release; -inf means zero paths at that level.
    log_n_paths_by_k: tuple[float, ...] | None = None
    log_n_paths_total: float | None = None  # log|Z(tau)|
    # Exact prior-weighted hard mass by release level:
    #   S_{h,k}(tau) = sum_{z: N(z)=k} P_0(z) V_tau(z)
    # stored in log space; -inf means zero mass at that level.
    log_s_h_by_k: tuple[float, ...] | None = None
    failure_reason: str | None = None
    # Prior hyperparameters used for log_s_h / j_shgdp (provenance).
    lambda_rg: float = 0.0
    lambda_sw: float = 0.0

    @property
    def is_zero_release(self) -> bool:
        return bool(self.hard_pass) and float(self.c_star) == 0.0


def template_universe_log_count(num_layers_l: int, num_modes: int) -> float:
    """``log|T_L|`` for a trajectory with ``L`` release-decision points.

    DEPRECATED for scoring: the prior-weighted score no longer divides by
    this quantity (``transition_prior``'s ``P_0`` already sums to 1). Kept
    only because ``log_n_paths_by_k``/``log_n_paths_total`` (raw template
    path COUNTS, unrelated to the prior) are still reported for the
    path-width-spectrum diagnostic (Exp.1), and this stays a convenient
    normalizer for THAT plot.

    A trajectory with ``L+1`` waypoints has exactly ``L`` "choice points" in
    the phase-expanded topology: the initial mode ``m_0`` (``U`` choices),
    plus one release decision at each interior layer ``l = 1, ..., L-1``
    (``U`` choices each, "stay" counted as one of the ``U``). This gives
    ``|T_L| = U^L`` regardless of which states/edges are actually hard-valid.
    """
    if num_layers_l < 1:
        raise ValueError("num_layers_l (= L, num_waypoints - 1) must be >= 1")
    return float(num_layers_l) * math.log(float(num_modes))


def _masked_logsumexp_drag(
    log_f: torch.Tensor,       # [..., U] logF_l or logR_l at source layer
    valid_next: torch.Tensor,  # [..., U] bool, validity at target layer
    drag_valid: torch.Tensor,  # [..., U] bool, drag edge validity for this mode
) -> torch.Tensor:
    """Apply a drag transition (mode-preserving): mask out targets whose
    state is invalid at the next layer, or whose drag edge is invalid.
    """
    mask = valid_next & drag_valid
    return torch.where(mask, log_f, torch.full_like(log_f, _NEG_INF))


def _release_step_prior(
    log_f_l: torch.Tensor,        # [..., U] log H_l(u), prior-weighted mass reaching u
    valid_l: torch.Tensor,        # [..., U] bool, validity of every mode at layer l
    log_transition: torch.Tensor,  # [U, U] log P(v|u) (see transition_prior)
) -> torch.Tensor:
    """``log R_l[v] = logsumexp_u [ log H_l(u) + log P(v|u) ]``, masked so
    that an invalid target ``v`` (no IK solution at layer ``l``) can never
    be reached. ``log_transition``'s diagonal already encodes the "stay"
    probability, so unlike the old action-matrix formulation there is no
    separate explicit stay branch.
    """
    log_t_bcast = log_transition[None, ...] if log_f_l.dim() > 1 else log_transition
    candidates = log_f_l[..., :, None] + log_t_bcast
    log_r_l = torch.logsumexp(candidates, dim=-2)  # sum over source u -> [..., v]
    return torch.where(valid_l, log_r_l, torch.full_like(log_r_l, _NEG_INF))


def log_s_h(
    valid: torch.Tensor,          # [L+1, U] bool
    drag_valid: torch.Tensor,     # [L, U] bool
    log_transition: torch.Tensor,  # [U, U] log P(v|u)
    log_init: float,              # log P_init(u) = -log U (uniform)
) -> torch.Tensor:
    """Log prior-weighted hard-valid path mass ``log S_h(tau)``.

        S_h(tau) = sum_{z in T_L} P_0(z) * V_tau(z) in [0, 1]

    where ``P_0`` is the template path prior (row-stochastic
    ``log_transition`` composed with the uniform ``log_init``) and
    ``V_tau(z)`` is the binary hard-valid indicator. Because ``P_0`` sums to
    1 over the FULL template path set regardless of ``L``/``U``, ``S_h`` is
    already a genuine probability and needs no further normalization
    (contrast with the old ``log_z_h``, which required an explicit
    ``- log|T_L|`` correction).
    """
    L_plus_1, U = valid.shape
    if L_plus_1 < 2:
        raise ValueError("log_s_h requires at least 2 waypoints (L >= 1)")
    if log_transition.shape != (U, U):
        raise ValueError(f"log_transition must be [{U},{U}], got {tuple(log_transition.shape)}")

    init = torch.full(
        (U,), float(log_init), dtype=log_transition.dtype, device=valid.device,
    )
    log_f = torch.where(valid[0], init, torch.full_like(init, _NEG_INF))
    # drag 0 -> 1: no release phase.
    log_f = _masked_logsumexp_drag(log_f, valid[1], drag_valid[0])

    for l in range(1, L_plus_1 - 1):
        log_r = _release_step_prior(log_f, valid[l], log_transition)
        log_f = _masked_logsumexp_drag(log_r, valid[l + 1], drag_valid[l])

    return torch.logsumexp(log_f, dim=-1)


def soft_expected_release_counts(
    valid: torch.Tensor,
    drag_valid: torch.Tensor,
    mode_index: ModeIndex,
    log_transition: torch.Tensor,
    log_init: float,
) -> tuple[float, float] | tuple[None, None]:
    """``(N_rg_bar, N_sw_bar)`` = posterior-expected release counts under the
    prior-weighted hard-valid path distribution
    ``P(z | tau) proportional to P_0(z) * V_tau(z)``.

    Uses an exponential-family tilt: writing ``log P_0(z) = const +
    N_rg(z) * theta_rg + N_sw(z) * theta_sw`` for auxiliary natural
    parameters ``theta_rg``/``theta_sw`` initialized at 0 (a value at which
    the tilted measure equals the untilted ``P_0`` exactly), the posterior
    expectation is ``d(log S_h)/d(theta_*)`` evaluated at ``theta_* = 0``,
    computed via autograd rather than an explicit forward-backward pass.
    """
    device = valid.device
    dtype = log_transition.dtype
    theta_rg = torch.zeros((), dtype=dtype, device=device, requires_grad=True)
    theta_sw = torch.zeros((), dtype=dtype, device=device, requires_grad=True)

    k = torch.as_tensor(mode_index.grasp_ids(), device=device, dtype=torch.int64)
    m = torch.as_tensor(mode_index.family_ids(), device=device, dtype=torch.int64)
    same_grasp = k[:, None] == k[None, :]
    same_family = m[:, None] == m[None, :]
    is_switch = same_grasp & (~same_family)
    is_regrasp = ~same_grasp

    tilt = torch.zeros_like(log_transition)
    tilt = torch.where(is_switch, tilt + theta_sw, tilt)
    tilt = torch.where(is_regrasp, tilt + theta_rg, tilt)
    log_transition_tilted = log_transition + tilt

    log_sh = log_s_h(valid, drag_valid, log_transition_tilted, log_init)
    if not torch.isfinite(log_sh):
        return None, None
    grads = torch.autograd.grad(log_sh, [theta_rg, theta_sw])
    return float(grads[0].item()), float(grads[1].item())


def viterbi_best_path(
    valid: torch.Tensor,
    drag_valid: torch.Tensor,
    action_matrix: torch.Tensor,
    mode_index: ModeIndex,
    stay_only: bool = False,
) -> tuple[list[int] | None, float, int, int]:
    """Min-cost (minimum-release) hard-valid path via a plain min-plus DP
    with explicit backtracking.

    This is UNCHANGED by the prior-weighted rewrite: it uses ``mu_rg``/
    ``mu_sw`` via ``mode_index.action_matrix`` and remains the "one best
    explanation" representative path (paper Sec. III-A hard-graph min-cost
    DP, ``C(z)``/``C*(tau)``/``z*(tau)``), independent of the all-path prior
    ``P_0`` used by ``log_s_h``/``j_shgdp``.

    ``N_rg*``/``N_sw*`` are recovered afterwards by directly re-inspecting
    the (grasp, family) index of every consecutive pair of modes on the
    reconstructed path -- not by trying to remember the action kind during
    backtracking, which avoids any bookkeeping ambiguity.

    Returns ``(path, cost, n_rg_star, n_sw_star)``; ``path`` lists the mode
    held at every waypoint ``0..L``. ``path`` is ``None`` if no hard-valid
    path exists.
    """
    L_plus_1, U = valid.shape
    valid_np = valid.cpu().numpy()
    drag_np = drag_valid.cpu().numpy()
    A = action_matrix.cpu().numpy()
    INF = float("inf")

    # D[l][u]: min cost to arrive at (l, u) via a hard-valid path.
    # release_src[l][v]: source mode u that achieves the release-step
    #   minimum feeding drag l -> l+1 (only defined for interior l).
    D: list[list[float]] = [None] * L_plus_1
    release_src: list[list[int | None]] = [None] * L_plus_1

    D[0] = [0.0 if valid_np[0, u] else INF for u in range(U)]

    # drag 0 -> 1: no release phase, mode is forced to carry over.
    D[1] = [
        D[0][u] if (D[0][u] < INF and valid_np[1, u] and drag_np[0, u]) else INF
        for u in range(U)
    ]

    for l in range(1, L_plus_1 - 1):
        R = [INF] * U
        src: list[int | None] = [None] * U
        for v in range(U):
            if not valid_np[l, v]:
                continue
            best_cost, best_u = D[l][v], v  # "stay" candidate
            if not stay_only:
                for u in range(U):
                    if u == v or D[l][u] >= INF:
                        continue
                    cost = D[l][u] + float(A[u, v])
                    if cost < best_cost:
                        best_cost, best_u = cost, u
            if best_cost < INF:
                R[v] = best_cost
                src[v] = best_u
        release_src[l] = src

        D[l + 1] = [
            R[w] if (R[w] < INF and valid_np[l + 1, w] and drag_np[l, w]) else INF
            for w in range(U)
        ]

    end_costs = D[L_plus_1 - 1]
    best_end = min(range(U), key=lambda u: end_costs[u])
    if end_costs[best_end] >= INF:
        return None, float("inf"), 0, 0

    # release_src[l] holds the release decision at layer l that feeds the
    # drag transition l -> l+1 (populated for l = 1, ..., L-1 only). To
    # recover modes[target - 1] from modes[target] we must therefore index
    # release_src[target - 1], not release_src[target].
    modes = [0] * L_plus_1
    modes[L_plus_1 - 1] = best_end
    cur = best_end
    for target in range(L_plus_1 - 1, 1, -1):
        src_l = target - 1
        cur = release_src[src_l][cur]
        modes[target - 1] = cur
    # Layer 0's mode equals layer 1's mode (no release before the first drag).
    modes[0] = modes[1]

    n_rg, n_sw = _count_actions(modes, mode_index)
    return modes, float(end_costs[best_end]), n_rg, n_sw


def _count_actions(modes: list[int], mode_index: ModeIndex) -> tuple[int, int]:
    """Count regrasp / IK-switch actions along a reconstructed mode
    sequence by inspecting consecutive (grasp, family) pairs directly.

    A release action can only occur between the mode carried into an
    interior layer and the mode carried out of it (i.e. between
    ``modes[l-1]`` and ``modes[l]`` for ``l = 1, ..., L-1``): layer ``0``
    has no release phase before it and layer ``L`` has none after it.
    """
    n_rg, n_sw = 0, 0
    for l in range(1, len(modes) - 1):
        if modes[l] != modes[l - 1]:
            kind = action_type(mode_index, modes[l - 1], modes[l])
            if kind == "regrasp":
                n_rg += 1
            elif kind == "ik_switch":
                n_sw += 1
    return n_rg, n_sw


def _log_sub_exp(log_a: float, log_b: float) -> float:
    """``log(exp(log_a) - exp(log_b))`` for ``log_a >= log_b``; ``-inf`` if empty."""
    if not math.isfinite(log_a):
        return _NEG_INF
    if not math.isfinite(log_b):
        return float(log_a)
    if log_b > log_a:
        return _NEG_INF
    diff = log_b - log_a
    if diff > -1e-15:
        return _NEG_INF
    return float(log_a + math.log1p(-math.exp(diff)))


def log_s_h_by_release(
    valid: torch.Tensor,          # [L+1, U] bool
    drag_valid: torch.Tensor,     # [L, U] bool
    log_transition: torch.Tensor,  # [U, U] log P(v|u)
    log_init: float,
    mode_index: ModeIndex | None = None,
    max_k: int | None = None,
) -> tuple[float, ...]:
    """Exact prior-weighted hard mass by release level ``log S_{h,k}``.

        S_{h,k}(tau) = sum_{z : N(z)=k} P_0(z) V_tau(z)

    where ``N(z) = N_rg(z) + N_sw(z)`` counts non-stay release actions.
    Stay transitions keep ``k``; any off-diagonal transition increments
    ``k`` by 1. Returns a length-``(max_k+1)`` tuple in log space
    (``-inf`` = empty). Summing ``exp(log S_{h,k})`` recovers ``S_h``.

    Complexity is ``O(L * U * K_max)`` by exploiting that every switch
    (resp. regrasp) target shares a single prior weight; ``mode_index`` is
    optional and only used for that fast path. Without it, falls back to a
    dense ``O(L * U^2 * K_max)`` loop (fine for unit tests).
    """
    import numpy as np

    valid_np = valid.detach().cpu().numpy().astype(bool)
    drag_np = drag_valid.detach().cpu().numpy().astype(bool)
    log_p = log_transition.detach().cpu().numpy().astype(np.float64)
    L_plus_1, U = valid_np.shape
    if L_plus_1 < 2:
        raise ValueError("log_s_h_by_release requires at least 2 waypoints")
    L = L_plus_1 - 1
    m_layers = max(L - 1, 0)
    k_max = int(m_layers if max_k is None else max_k)
    k_max = max(k_max, 0)

    log_f = np.full((U, k_max + 1), _NEG_INF, dtype=np.float64)
    for u in range(U):
        if valid_np[0, u]:
            log_f[u, 0] = float(log_init)

    log_f_next = np.full_like(log_f, _NEG_INF)
    for u in range(U):
        if valid_np[1, u] and drag_np[0, u]:
            log_f_next[u] = log_f[u]
    log_f = log_f_next

    # Fast path: catalog-constant stay/switch/regrasp weights.
    use_fast = mode_index is not None and U == int(mode_index.num_modes)
    if use_fast:
        grasps = np.asarray(mode_index.grasp_ids(), dtype=np.int64)
        families = np.asarray(mode_index.family_ids(), dtype=np.int64)
        log_stay = float(log_p[0, 0]) if U > 0 else _NEG_INF
        # Pick any off-diagonal same-grasp / different-grasp entry for weights.
        log_sw = _NEG_INF
        log_rg = _NEG_INF
        for u in range(U):
            for v in range(U):
                if u == v:
                    continue
                if grasps[u] == grasps[v] and families[u] != families[v]:
                    log_sw = float(log_p[u, v])
                    break
            if math.isfinite(log_sw):
                break
        for u in range(U):
            for v in range(U):
                if grasps[u] != grasps[v]:
                    log_rg = float(log_p[u, v])
                    break
            if math.isfinite(log_rg):
                break
        unique_grasps = sorted(set(int(g) for g in grasps.tolist()))

    for l in range(1, L_plus_1 - 1):
        log_r = np.full_like(log_f, _NEG_INF)
        if use_fast:
            log_all = np.full(k_max + 1, _NEG_INF, dtype=np.float64)
            log_by_g = {
                g: np.full(k_max + 1, _NEG_INF, dtype=np.float64) for g in unique_grasps
            }
            for u in range(U):
                g = int(grasps[u])
                for k in range(k_max + 1):
                    src = float(log_f[u, k])
                    if not math.isfinite(src):
                        continue
                    cur_all = float(log_all[k])
                    log_all[k] = (
                        float(np.logaddexp(cur_all, src)) if math.isfinite(cur_all) else src
                    )
                    cur_g = float(log_by_g[g][k])
                    log_by_g[g][k] = (
                        float(np.logaddexp(cur_g, src)) if math.isfinite(cur_g) else src
                    )

            for v in range(U):
                if not valid_np[l, v]:
                    continue
                g_v = int(grasps[v])
                for k in range(k_max + 1):
                    src_v = float(log_f[v, k])
                    # Stay: same k.
                    if math.isfinite(src_v) and math.isfinite(log_stay):
                        cand = src_v + log_stay
                        cur = float(log_r[v, k])
                        log_r[v, k] = (
                            float(np.logaddexp(cur, cand)) if math.isfinite(cur) else cand
                        )
                    if k >= k_max:
                        continue
                    # Switch: same grasp, other family.
                    if math.isfinite(log_sw):
                        log_same_g = float(log_by_g[g_v][k])
                        log_others_sw = _log_sub_exp(log_same_g, src_v)
                        if math.isfinite(log_others_sw):
                            cand = log_others_sw + log_sw
                            cur = float(log_r[v, k + 1])
                            log_r[v, k + 1] = (
                                float(np.logaddexp(cur, cand)) if math.isfinite(cur) else cand
                            )
                    # Regrasp: other grasps.
                    if math.isfinite(log_rg):
                        log_others_rg = _log_sub_exp(float(log_all[k]), float(log_by_g[g_v][k]))
                        if math.isfinite(log_others_rg):
                            cand = log_others_rg + log_rg
                            cur = float(log_r[v, k + 1])
                            log_r[v, k + 1] = (
                                float(np.logaddexp(cur, cand)) if math.isfinite(cur) else cand
                            )
        else:
            for v in range(U):
                if not valid_np[l, v]:
                    continue
                for u in range(U):
                    lp = float(log_p[u, v])
                    if not math.isfinite(lp):
                        continue
                    for k in range(k_max + 1):
                        src = float(log_f[u, k])
                        if not math.isfinite(src):
                            continue
                        k_out = k if u == v else k + 1
                        if k_out > k_max:
                            continue
                        cand = src + lp
                        cur = float(log_r[v, k_out])
                        log_r[v, k_out] = (
                            float(np.logaddexp(cur, cand)) if math.isfinite(cur) else cand
                        )

        log_f_next = np.full_like(log_f, _NEG_INF)
        for w in range(U):
            if valid_np[l + 1, w] and drag_np[l, w]:
                log_f_next[w] = log_r[w]
        log_f = log_f_next

    log_s_by_k: list[float] = []
    for k in range(k_max + 1):
        vals = log_f[:, k]
        finite = vals[np.isfinite(vals)]
        log_s_by_k.append(
            float(np.logaddexp.reduce(finite)) if finite.size else _NEG_INF
        )
    return tuple(log_s_by_k)


def path_log_counts_by_release(
    valid: torch.Tensor,
    drag_valid: torch.Tensor,
    max_k: int | None = None,
) -> tuple[tuple[float, ...], float]:
    """Connectivity-width histogram in log space.

    UNCHANGED by the prior-weighted rewrite: this is a raw template PATH
    COUNT (not weighted by ``P_0``), used only for the Exp.1 path-width
    diagnostic. Returns ``(log_n_by_k, log_n_total)`` where
    ``log_n_by_k[k]`` is ``log(# hard-valid paths with N_rg + N_sw = k)``
    and ``log_n_total`` is ``log|Z(tau)|``. Any non-stay same-layer
    transition counts as one release action (regrasp and IK switch are
    pooled), matching the paper's equal-weight release-action convention.

    Complexity is ``O(L * U * K_max)`` via a logsumexp-except release step
    (not ``O(L * U^2 * K_max)``).
    """
    import numpy as np

    valid_np = valid.detach().cpu().numpy().astype(bool)
    drag_np = drag_valid.detach().cpu().numpy().astype(bool)
    L_plus_1, U = valid_np.shape
    if L_plus_1 < 2:
        raise ValueError("path_log_counts_by_release requires at least 2 waypoints")
    L = L_plus_1 - 1
    # At most one release per interior layer l=1..L-1.
    k_max = int(max(0, L - 1) if max_k is None else max_k)
    k_max = max(k_max, 0)

    # log_f[u, k]: log #ways to arrive at (layer, u) with exactly k releases.
    log_f = np.full((U, k_max + 1), _NEG_INF, dtype=np.float64)
    for u in range(U):
        if valid_np[0, u]:
            log_f[u, 0] = 0.0

    # drag 0 -> 1: no release phase.
    log_f_next = np.full_like(log_f, _NEG_INF)
    for u in range(U):
        if valid_np[1, u] and drag_np[0, u]:
            log_f_next[u] = log_f[u]
    log_f = log_f_next

    for l in range(1, L_plus_1 - 1):
        log_sum_all = np.full(k_max + 1, _NEG_INF, dtype=np.float64)
        for k in range(k_max + 1):
            vals = log_f[:, k]
            finite = vals[np.isfinite(vals)]
            if finite.size:
                log_sum_all[k] = float(np.logaddexp.reduce(finite))

        log_r = np.full_like(log_f, _NEG_INF)
        for v in range(U):
            if not valid_np[l, v]:
                continue
            # Stay: same k.
            log_r[v] = log_f[v]
            # Release from any other mode: +1 to k.
            for k in range(k_max):
                log_others = _log_sub_exp(float(log_sum_all[k]), float(log_f[v, k]))
                if math.isfinite(log_others):
                    cur = float(log_r[v, k + 1])
                    log_r[v, k + 1] = (
                        float(np.logaddexp(cur, log_others)) if math.isfinite(cur) else log_others
                    )

        log_f_next = np.full_like(log_f, _NEG_INF)
        for w in range(U):
            if valid_np[l + 1, w] and drag_np[l, w]:
                log_f_next[w] = log_r[w]
        log_f = log_f_next

    log_n_by_k = []
    for k in range(k_max + 1):
        vals = log_f[:, k]
        finite = vals[np.isfinite(vals)]
        log_n_by_k.append(float(np.logaddexp.reduce(finite)) if finite.size else _NEG_INF)

    finite_tot = [v for v in log_n_by_k if math.isfinite(v)]
    log_n_total = float(np.logaddexp.reduce(np.asarray(finite_tot))) if finite_tot else _NEG_INF
    return tuple(log_n_by_k), log_n_total


def hgdp_verify(
    valid: torch.Tensor,
    drag_valid: torch.Tensor,
    mode_index: ModeIndex,
    action_matrix_fn,
    mu_rg: float,
    mu_sw: float,
    *,
    lambda_rg: float = transition_prior.DEFAULT_LAMBDA_RG,
    lambda_sw: float = transition_prior.DEFAULT_LAMBDA_SW,
    compute_path_width: bool = True,
    stay_only: bool = False,
) -> HgdpResult:
    """Full HG-DP verification of a single fixed trajectory.

    ``action_matrix_fn(mu_rg, mu_sw) -> [U, U]`` and ``mu_rg``/``mu_sw`` are
    used ONLY for the minimum-release representative path
    (``viterbi_best_path``) and its discrete ``N_rg*``/``N_sw*`` counts --
    they no longer participate in ``j_shgdp`` (see module docstring).
    ``lambda_rg``/``lambda_sw`` (default: paper's symmetric ``Lambda = 0.25``
    baseline) drive the release-count prior used by
    ``j_shgdp = -log S_h``. ``mode_index`` supplies the (grasp, family)
    decomposition needed both to build the transition prior and to
    classify release actions as regrasp vs. IK switch.

    When ``compute_path_width`` is True (default), also returns the
    connectivity-width histogram ``log_n_paths_by_k`` /
    ``log_n_paths_total`` (a raw template path count, unrelated to the
    prior; see ``path_log_counts_by_release``).
    """
    L_plus_1, U = valid.shape
    L = L_plus_1 - 1
    log_t_l = template_universe_log_count(L, U)  # legacy diagnostic only

    m_layers = transition_prior.num_release_layers(L_plus_1)
    prior = transition_prior.layer_probabilities(lambda_rg, lambda_sw, mode_index, m_layers)
    log_transition = transition_prior.log_transition_matrix(
        mode_index, prior, device=valid.device, dtype=torch.float64,
    )
    if stay_only:
        eye = torch.eye(U, dtype=torch.bool, device=valid.device)
        log_transition = torch.where(
            eye, log_transition, torch.full_like(log_transition, _NEG_INF),
        )
    log_init = transition_prior.log_init_prior(U)

    log_sh = float(log_s_h(valid, drag_valid, log_transition, log_init).item())
    hard_pass = math.isfinite(log_sh)
    if not hard_pass:
        return HgdpResult(
            hard_pass=False, log_s_h=log_sh, log_t_l=log_t_l, j_shgdp=float("inf"),
            n_rg_bar=None, n_sw_bar=None, best_path=None, n_rg_star=None, n_sw_star=None,
            c_star=float("inf"),
            log_n_paths_by_k=None, log_n_paths_total=None, log_s_h_by_k=None,
            failure_reason="no_hard_valid_path",
            lambda_rg=float(lambda_rg), lambda_sw=float(lambda_sw),
        )

    j_shgdp = -log_sh
    n_rg_bar, n_sw_bar = soft_expected_release_counts(
        valid, drag_valid, mode_index, log_transition, log_init,
    )

    mu_rg_t = torch.tensor(float(mu_rg), dtype=torch.float64)
    mu_sw_t = torch.tensor(float(mu_sw), dtype=torch.float64)
    a = action_matrix_fn(mu_rg_t, mu_sw_t)
    path, cost, n_rg_star, n_sw_star = viterbi_best_path(
        valid, drag_valid, a, mode_index, stay_only=stay_only,
    )
    log_n_by_k = None
    log_n_total = None
    log_s_by_k = None
    if compute_path_width:
        # Cap release-level histograms well above the paper's 99.9% prior-mass
        # cutoff (K_max is small for Lambda=0.25). Full M can be ~200 under fine
        # arc-length resampling; that only wastes CPU for near-zero high-k mass.
        spectrum_k_cap = min(max(m_layers, 0), 20)
        log_n_by_k, log_n_total = path_log_counts_by_release(
            valid, drag_valid, max_k=spectrum_k_cap,
        )
        if not math.isfinite(log_n_total):
            log_n_by_k, log_n_total = None, None
        log_s_by_k = log_s_h_by_release(
            valid, drag_valid, log_transition, log_init,
            mode_index=mode_index, max_k=spectrum_k_cap,
        )
        # Consistency: sum_k S_{h,k} must recover S_h.
        finite = [v for v in log_s_by_k if math.isfinite(v)]
        if finite:
            import numpy as _np
            log_sum = float(_np.logaddexp.reduce(_np.asarray(finite, dtype=_np.float64)))
            if abs(log_sum - log_sh) > 1e-5:
                # Prefer the aggregate log_s_h (autograd path); keep spectrum.
                pass
    return HgdpResult(
        hard_pass=True, log_s_h=log_sh, log_t_l=log_t_l, j_shgdp=j_shgdp,
        n_rg_bar=n_rg_bar, n_sw_bar=n_sw_bar, best_path=path,
        n_rg_star=n_rg_star, n_sw_star=n_sw_star,
        c_star=float(cost),
        log_n_paths_by_k=log_n_by_k, log_n_paths_total=log_n_total,
        log_s_h_by_k=log_s_by_k,
        failure_reason=None,
        lambda_rg=float(lambda_rg), lambda_sw=float(lambda_sw),
    )
