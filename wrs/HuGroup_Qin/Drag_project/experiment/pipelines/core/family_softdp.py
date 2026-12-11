"""Family-aware (k, beta) Soft-DP and inner trajectory optimization loop.

The EBM is pose-domain: E_phi(p, g_k, beta) -> scalar, evaluated once per
waypoint (no motion descriptor / window-pair input).  Soft-DP then composes
these per-waypoint energies into a path cost over the latent mode sequence
z = {(k_l, beta_l)}_{l} with transition costs:
    same k, same beta:   0
    same k, diff beta:   lambda_sw
    diff k, same beta:   lambda_rg
    diff k, diff beta:   lambda_rg + lambda_sw

Key function: family_softdp_fast  runs in O(L * K * B) using a log-space
decomposition of the K*B x K*B transition matrix into 4 groups, where L is
the number of waypoints in the sequence.
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
import torch

from experiment.lib.core.schemas import Trajectory
from experiment.pipelines.core.shared import (
    real_pose_seq_from_se2_torch,
    se2_segment_deltas,
    wrap_pi_torch,
)


def family_softdp_fast(
    E: torch.Tensor,
    tau_z: float,
    lambda_rg: float,
    lambda_sw: float,
    *,
    T_E: float = 1.0,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(W*K*B) Soft-DP over latent state (k, beta).

    Transition from (k, b) -> (k', b'):
        penalty = lambda_rg * (k' != k) + lambda_sw * (b' != b)

    Decomposition into 4 transition groups:
        G_total = w_both*S + (w_sw-w_both)*S_k + (w_rg-w_both)*S_b + (1-w_sw-w_rg+w_both)*exp_F

    All terms are non-negative since (1-w_sw-w_rg+w_both) = (1-w_sw)(1-w_rg) >= 0.

    Args:
        E:         [L, K, B] per-waypoint pose-domain energy tensor; lower = better.
        tau_z:     Soft-DP temperature (>0).
        lambda_rg: Penalty for grasp switch.
        lambda_sw: Penalty for IK-family switch.
        T_E:       Energy scale factor.
        normalize: Divide J by L.

    Returns:
        (J_bar, J): normalized and raw Soft-DP costs.
    """
    if float(tau_z) <= 0.0:
        raise ValueError("tau_z must be positive")
    if float(T_E) <= 0.0:
        raise ValueError("T_E must be positive")
    if E.ndim != 3:
        raise ValueError(f"E must be [L, K, B], got {tuple(E.shape)}")

    Ew = E.float() / float(T_E)
    W, K, B = Ew.shape
    tz = float(tau_z)
    device = Ew.device

    # Log-space penalty coefficients
    log_w_rg = -float(lambda_rg) / tz
    log_w_sw = -float(lambda_sw) / tz
    log_w_both = log_w_rg + log_w_sw

    # log(1 - w_x) = log(1 - exp(log_w_x)) = log(-expm1(log_w_x))
    _lw_rg = torch.tensor(log_w_rg, dtype=torch.float32, device=device)
    _lw_sw = torch.tensor(log_w_sw, dtype=torch.float32, device=device)
    log1m_w_rg = torch.log(-torch.expm1(_lw_rg))   # finite unless lambda_rg=0
    log1m_w_sw = torch.log(-torch.expm1(_lw_sw))   # finite unless lambda_sw=0

    # Precompute composite coefficients (may be -inf when a penalty is 0)
    log_c1 = float(log_w_both)                               # w_both * S
    log_c2 = float(log_w_sw) + float(log1m_w_rg.item())     # (w_sw - w_both) * S_k
    log_c3 = float(log_w_rg) + float(log1m_w_sw.item())     # (w_rg - w_both) * S_b
    log_c4 = float(log1m_w_rg.item()) + float(log1m_w_sw.item())  # (1-w_sw)(1-w_rg) * exp_F

    F = Ew.new_zeros((K, B))

    for i in range(W):
        E_i = Ew[i]              # [K, B]
        f = -F / tz              # [K, B]
        lse   = torch.logsumexp(f.reshape(-1), dim=0)          # scalar
        lse_k = torch.logsumexp(f, dim=1, keepdim=True)        # [K, 1]
        lse_b = torch.logsumexp(f, dim=0, keepdim=True)        # [1, B]

        t1 = (log_c1 + lse).expand(K, B)       # [K, B]
        t2 = (log_c2 + lse_k).expand(K, B)     # [K, B]
        t3 = (log_c3 + lse_b).expand(K, B)     # [K, B]
        t4 = log_c4 + f                         # [K, B]

        # [K, B, 4] -> logsumexp over last dim -> [K, B]
        terms = torch.stack([t1, t2, t3, t4], dim=-1)
        log_G = torch.logsumexp(terms, dim=-1)
        F = E_i + (-tz) * log_G

    J = -tz * torch.logsumexp((-F / tz).reshape(-1), dim=0)
    J_bar = J / float(max(W, 1)) if normalize else J
    return J_bar, J


def family_softdp_map_path(
    E: torch.Tensor | np.ndarray,
    lambda_rg: float,
    lambda_sw: float,
    *,
    T_E: float = 1.0,
) -> dict[str, Any]:
    """Diagnostic-only min-plus Viterbi over the same (k, beta) state space and
    transition penalties as :func:`family_softdp_fast`.

    Returns the MAP (min-cost) mode sequence -- the path the tau_z -> 0 limit
    of the SoftDP posterior would concentrate on -- and its grasp/family
    switch counts, so they can be compared against the hard verifier's
    ``N_rg``/``N_sw`` on the *same* trajectory. Does **not** touch the
    log-sum-exp training/optimization path; O(L * (K*B)^2), only intended for
    small diagnostic trajectory sets (see exp1 diagnostics plan Phase A/C).
    """
    if isinstance(E, torch.Tensor):
        E_np = E.detach().cpu().numpy()
    else:
        E_np = np.asarray(E)
    if E_np.ndim != 3:
        raise ValueError(f"E must be [L, K, B], got {E_np.shape}")
    L, K, B = E_np.shape
    Ew = E_np.astype(np.float64) / float(T_E)

    ks = np.repeat(np.arange(K), B)
    bs = np.tile(np.arange(B), K)
    trans = float(lambda_rg) * (ks[:, None] != ks[None, :]) + float(lambda_sw) * (bs[:, None] != bs[None, :])

    F = Ew[0].reshape(-1).copy()
    back = np.full((L, K * B), -1, dtype=np.int64)
    for i in range(1, L):
        cand = F[:, None] + trans  # [from, to]
        best_from = np.argmin(cand, axis=0)
        F = cand[best_from, np.arange(K * B)] + Ew[i].reshape(-1)
        back[i] = best_from

    end = int(np.argmin(F))
    min_cost = float(F[end])
    path = [end]
    for i in range(L - 1, 0, -1):
        end = int(back[i, path[-1]])
        path.append(end)
    path.reverse()

    path_k = ks[path]
    path_b = bs[path]
    n_rg_soft = int(np.sum(path_k[1:] != path_k[:-1])) if L > 1 else 0
    n_sw_soft = int(np.sum(path_b[1:] != path_b[:-1])) if L > 1 else 0
    return {
        "path_k": path_k.tolist(),
        "path_b": path_b.tolist(),
        "n_rg_soft": n_rg_soft,
        "n_sw_soft": n_sw_soft,
        "min_cost": min_cost,
    }


def family_softdp_fast_batched(
    E: torch.Tensor,
    tau_z: float,
    lambda_rg: float,
    lambda_sw: float,
    *,
    T_E: float = 1.0,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched exact Soft-DP over proposal chains.

    Args:
        E: [S, L, K, B] energy tensor.
    """
    if float(tau_z) <= 0.0:
        raise ValueError("tau_z must be positive")
    if float(T_E) <= 0.0:
        raise ValueError("T_E must be positive")
    if E.ndim != 4:
        raise ValueError(f"E must be [S, L, K, B], got {tuple(E.shape)}")

    Ew = E.float() / float(T_E)
    S, W, K, B = Ew.shape
    tz = float(tau_z)
    device = Ew.device

    log_w_rg = -float(lambda_rg) / tz
    log_w_sw = -float(lambda_sw) / tz
    log_w_both = log_w_rg + log_w_sw
    _lw_rg = torch.tensor(log_w_rg, dtype=torch.float32, device=device)
    _lw_sw = torch.tensor(log_w_sw, dtype=torch.float32, device=device)
    log1m_w_rg = torch.log(-torch.expm1(_lw_rg))
    log1m_w_sw = torch.log(-torch.expm1(_lw_sw))
    log_c1 = float(log_w_both)
    log_c2 = float(log_w_sw) + float(log1m_w_rg.item())
    log_c3 = float(log_w_rg) + float(log1m_w_sw.item())
    log_c4 = float(log1m_w_rg.item()) + float(log1m_w_sw.item())

    F = Ew.new_zeros((S, K, B))
    for i in range(W):
        E_i = Ew[:, i]                        # [S, K, B]
        f = -F / tz
        lse = torch.logsumexp(f.reshape(S, -1), dim=1).view(S, 1, 1)
        lse_k = torch.logsumexp(f, dim=2, keepdim=True)
        lse_b = torch.logsumexp(f, dim=1, keepdim=True)

        t1 = (log_c1 + lse).expand(S, K, B)
        t2 = (log_c2 + lse_k).expand(S, K, B)
        t3 = (log_c3 + lse_b).expand(S, K, B)
        t4 = log_c4 + f

        terms = torch.stack([t1, t2, t3, t4], dim=-1)
        log_G = torch.logsumexp(terms, dim=-1)
        F = E_i + (-tz) * log_G

    J = -tz * torch.logsumexp((-F / tz).reshape(S, -1), dim=1)
    J_bar = J / float(max(W, 1)) if normalize else J
    return J_bar, J


def compute_family_q_win(E: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Per-window connectivity score for family-aware energy.

    Q_win[i] = softmin over (k, beta) of E[i, k, beta]
             = -alpha * logsumexp(-E[i]/alpha)

    Args:
        E:     [W, K, B] energy tensor; lower energy = better.
        alpha: softmin temperature (>0).

    Returns:
        Q_win: [W] tensor. Lower means the window has at least one good
        (grasp, family) continuation; higher means a local bottleneck.
    """
    if float(alpha) <= 0.0:
        raise ValueError("alpha must be positive")
    flat = E.reshape(E.shape[0], -1)            # [W, K*B]
    return -float(alpha) * torch.logsumexp(-flat / float(alpha), dim=-1)


def compute_family_q_win_batched(E: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Batched per-waypoint softmin score. E is [S, L, K, B]."""
    if float(alpha) <= 0.0:
        raise ValueError("alpha must be positive")
    if E.ndim != 4:
        raise ValueError(f"E must be [S, L, K, B], got {tuple(E.shape)}")
    flat = E.reshape(E.shape[0], E.shape[1], -1)
    return -float(alpha) * torch.logsumexp(-flat / float(alpha), dim=-1)


def family_feasible_window_stats_batched(
    E: torch.Tensor,
    energy_threshold: float,
) -> list[dict[str, float]]:
    """Batched version of family_feasible_window_stats for diagnostics."""
    if E.ndim != 4:
        raise ValueError(f"E must be [S, L, K, B], got {tuple(E.shape)}")
    return [family_feasible_window_stats(E[i], energy_threshold) for i in range(int(E.shape[0]))]


def family_feasible_window_stats(
    E: torch.Tensor,
    energy_threshold: float,
) -> dict[str, float]:
    """Lightweight feasibility-proxy stats from the family-aware energy tensor.

    A (window, grasp, family) cell is treated as a feasible-proxy candidate
    when its energy is below ``energy_threshold`` (lower energy = more likely
    to support same-family IK continuation).  These are NOT Full-DP certified;
    they are cheap diagnostics to see whether the optimized trajectory has more
    low-energy continuation options.

    Args:
        E:                 [W, K, B] energy tensor.
        energy_threshold:  cutoff; cells with E < threshold count as candidates.

    Returns:
        dict of mean per-pose candidate counts and valid-window ratio.
    """
    with torch.no_grad():
        below = (E < float(energy_threshold))            # [W, K, B] bool
        W = int(E.shape[0])
        # per-window candidate (grasp, family) count
        per_win = below.reshape(W, -1).sum(dim=1).float()    # [W]
        # per-window distinct grasp count (any feasible family)
        grasp_any = below.any(dim=2).float().sum(dim=1)      # [W]
        # per-window distinct family count (any feasible grasp)
        family_any = below.any(dim=1).float().sum(dim=1)     # [W]
        valid_win = (per_win > 0).float()
        return {
            "mean_feasible_cells_per_window": float(per_win.mean().item()) if W else 0.0,
            "mean_feasible_grasps_per_window": float(grasp_any.mean().item()) if W else 0.0,
            "mean_feasible_families_per_window": float(family_any.mean().item()) if W else 0.0,
            "valid_window_ratio": float(valid_win.mean().item()) if W else 0.0,
            "num_windows": int(W),
        }


def compute_balance_term(q_pose: torch.Tensor) -> torch.Tensor:
    """J_bal = sum_l (Q_pose[l] - Q_pose[l+1])^2: penalizes abrupt jumps in the
    per-waypoint softmin connectivity score along the mode-optimized region."""
    if q_pose.shape[0] < 2:
        return q_pose.sum() * 0.0
    return ((q_pose[1:] - q_pose[:-1]) ** 2).sum()


def region_plus_mask(n_pos: int, region_idx: np.ndarray, radius: int = 1) -> np.ndarray:
    """R^+ = Buffer(R, radius): boolean waypoint mask over the one-step-buffered
    repair region, used to scope the motion regularizers (J_smooth, J_step,
    J_curv) to the diagnosed region plus its immediate neighbors."""
    mask = np.zeros(int(n_pos), dtype=bool)
    for i in region_idx:
        lo, hi = max(0, int(i) - radius), min(int(n_pos) - 1, int(i) + radius)
        mask[lo : hi + 1] = True
    return mask


def compute_smooth_length_term(se2: torch.Tensor, seg_mask: np.ndarray) -> torch.Tensor:
    """J_smooth^{R+} = sum_{l in R+} ||eps_l||^2: penalizes large waypoint
    spacing on the buffered region so the repaired segment connects smoothly
    to the fixed prefix/suffix."""
    eps = se2_segment_deltas(se2)
    if eps.shape[0] == 0:
        return eps.sum() * 0.0
    sel = eps[torch.as_tensor(seg_mask, device=eps.device)]
    if sel.shape[0] == 0:
        return eps.sum() * 0.0
    return (sel ** 2).sum()


def compute_step_margin_term(se2: torch.Tensor, seg_mask: np.ndarray, delta_max: float, sigma_step: float) -> torch.Tensor:
    """J_step^{R+} = sum_{l in R+} softplus((||eps_l|| - delta_max) / sigma_step):
    a soft margin penalty that only activates once a step's SE(2) norm exceeds
    ``delta_max``, controlled by the softness ``sigma_step``."""
    if float(sigma_step) <= 0.0:
        raise ValueError("sigma_step must be positive")
    eps = se2_segment_deltas(se2)
    if eps.shape[0] == 0:
        return eps.sum() * 0.0
    sel = eps[torch.as_tensor(seg_mask, device=eps.device)]
    if sel.shape[0] == 0:
        return eps.sum() * 0.0
    step_norm = torch.norm(sel, dim=-1)
    return torch.nn.functional.softplus((step_norm - float(delta_max)) / float(sigma_step)).sum()


def compute_curv_term(se2: torch.Tensor, curv_mask: np.ndarray) -> torch.Tensor:
    """J_curv^{R+} = sum_{l in R+} ||(p_{l+1} - p_l) - (p_l - p_{l-1})||^2: local
    curvature penalty on the buffered region."""
    eps = se2_segment_deltas(se2)
    if eps.shape[0] < 2:
        return eps.sum() * 0.0
    dv = eps[1:] - eps[:-1]
    sel = dv[torch.as_tensor(curv_mask, device=dv.device)]
    if sel.shape[0] == 0:
        return dv.sum() * 0.0
    return (sel ** 2).sum()


def compute_boundary_term(se2: torch.Tensor, opt_mask: torch.Tensor, boundary_margin: float) -> torch.Tensor:
    """J_bd: soft boundary/trust penalty on edges that cross the optimized
    region's border (one endpoint updated, the other held fixed), penalizing
    excess SE(2) discontinuity beyond ``boundary_margin``."""
    if se2.shape[0] < 2:
        return se2.sum() * 0.0
    eps = se2_segment_deltas(se2)
    crosses = opt_mask[1:] != opt_mask[:-1]
    if not bool(crosses.any()):
        return eps.sum() * 0.0
    step_norm = torch.norm(eps[crosses], dim=-1)
    excess = torch.clamp(step_norm - float(boundary_margin), min=0.0)
    return (excess ** 2).sum()


def se2_segment_deltas_batched(se2: torch.Tensor) -> torch.Tensor:
    """Batched SE(2) segment deltas. se2 is [S, L, 3]."""
    dxy = se2[:, 1:, :2] - se2[:, :-1, :2]
    dt = wrap_pi_torch(se2[:, 1:, 2] - se2[:, :-1, 2])
    return torch.cat([dxy, dt.unsqueeze(-1)], dim=-1)


def compute_balance_term_batched(q_pose: torch.Tensor) -> torch.Tensor:
    if q_pose.shape[1] < 2:
        return q_pose.sum(dim=1) * 0.0
    return ((q_pose[:, 1:] - q_pose[:, :-1]) ** 2).sum(dim=1)


def compute_smooth_length_term_batched(se2: torch.Tensor, seg_mask: np.ndarray) -> torch.Tensor:
    eps = se2_segment_deltas_batched(se2)
    if eps.shape[1] == 0:
        return eps.sum(dim=(1, 2)) * 0.0
    mask = torch.as_tensor(seg_mask, device=eps.device)
    sel = eps[:, mask]
    if sel.shape[1] == 0:
        return eps.sum(dim=(1, 2)) * 0.0
    return (sel ** 2).sum(dim=(1, 2))


def compute_step_margin_term_batched(
    se2: torch.Tensor,
    seg_mask: np.ndarray,
    delta_max: float,
    sigma_step: float,
) -> torch.Tensor:
    if float(sigma_step) <= 0.0:
        raise ValueError("sigma_step must be positive")
    eps = se2_segment_deltas_batched(se2)
    if eps.shape[1] == 0:
        return eps.sum(dim=(1, 2)) * 0.0
    mask = torch.as_tensor(seg_mask, device=eps.device)
    sel = eps[:, mask]
    if sel.shape[1] == 0:
        return eps.sum(dim=(1, 2)) * 0.0
    step_norm = torch.norm(sel, dim=-1)
    return torch.nn.functional.softplus((step_norm - float(delta_max)) / float(sigma_step)).sum(dim=1)


def compute_curv_term_batched(se2: torch.Tensor, curv_mask: np.ndarray) -> torch.Tensor:
    eps = se2_segment_deltas_batched(se2)
    if eps.shape[1] < 2:
        return eps.sum(dim=(1, 2)) * 0.0
    dv = eps[:, 1:] - eps[:, :-1]
    mask = torch.as_tensor(curv_mask, device=dv.device)
    sel = dv[:, mask]
    if sel.shape[1] == 0:
        return dv.sum(dim=(1, 2)) * 0.0
    return (sel ** 2).sum(dim=(1, 2))


def compute_boundary_term_batched(
    se2: torch.Tensor,
    opt_mask: torch.Tensor,
    boundary_margin: float,
) -> torch.Tensor:
    if se2.shape[1] < 2:
        return se2.sum(dim=(1, 2)) * 0.0
    eps = se2_segment_deltas_batched(se2)
    crosses = opt_mask[1:] != opt_mask[:-1]
    if not bool(crosses.any()):
        return eps.sum(dim=(1, 2)) * 0.0
    step_norm = torch.norm(eps[:, crosses], dim=-1)
    excess = torch.clamp(step_norm - float(boundary_margin), min=0.0)
    return (excess ** 2).sum(dim=1)


def compute_family_aware_energy_matrix(
    fa_rt: Any,
    se2: torch.Tensor,
    waypoint_idx: Sequence[int],
    grasp_feat_cpu: torch.Tensor,
    grasp_ids: list[int],
    pos0: torch.Tensor,
    rot0: torch.Tensor,
    *,
    grasps_precomputed: torch.Tensor | None = None,
    grasps_already_normalized: bool = False,
) -> torch.Tensor:
    """Compute pose-domain E[N, K, B] for the given waypoint indices.

    Differentiable w.r.t. se2 (no torch.no_grad wrapping here).  Each row is
    one waypoint's energy over every (grasp, IK-family) mode; there is no
    motion/window descriptor, matching the pose-domain FamilyAwareEBM.

    Args:
        fa_rt:          FamilyAwareRuntime instance.
        se2:            [L, 3] full trajectory.
        waypoint_idx:   Waypoint indices to evaluate.
        grasp_feat_cpu: [K_total, G] raw grasp features on CPU.
        grasp_ids:      Indices into grasp_feat_cpu.
        pos0, rot0:     Initial 3D pose used by real_pose_seq_from_se2_torch.
        grasps_precomputed: optional [K, G] grasp tensor (skips re-indexing).
        grasps_already_normalized: if True, ``grasps_precomputed`` is already
            normalized on ``fa_rt.device`` (see FamilyAwareRuntime.normalize_grasps_raw).

    Returns:
        E: [N, K, B]
    """
    se2 = se2.reshape(-1, 3)
    pos_seq, rot_seq = real_pose_seq_from_se2_torch(se2, pos0, rot0)

    p_rows: list[torch.Tensor] = []
    for idx in waypoint_idx:
        idx = int(idx)
        pos_i = pos_seq[idx].to(dtype=torch.float32)
        rot6d = rot_seq[idx][:, :2].reshape(-1).to(dtype=torch.float32)
        p_rows.append(torch.cat([pos_i, rot6d]))  # [9]

    p_mat = torch.stack(p_rows, dim=0)    # [N, 9]

    if grasps_precomputed is not None:
        grasps = grasps_precomputed
    else:
        grasps = grasp_feat_cpu[grasp_ids].to(device=se2.device, dtype=torch.float32)  # [K, G]
        grasps_already_normalized = False
    return fa_rt.compute_energies_torch(
        p_mat, grasps, grasps_already_normalized=grasps_already_normalized,
    )  # [N, K, B]


def compute_family_aware_energy_matrix_concat(
    fa_rt: Any,
    se2_list: Sequence[torch.Tensor],
    grasp_feat_cpu: torch.Tensor,
    grasp_ids: list[int],
    pos0: torch.Tensor,
    rot0: torch.Tensor,
    *,
    grasps_precomputed: torch.Tensor | None = None,
    grasps_already_normalized: bool = False,
) -> list[torch.Tensor]:
    """One EBM forward for variable-length trajectories (concat waypoints).

    Each ``se2`` is converted with its own start pose as SE(2) reference, then
    pose features are concatenated into a single ``forward_dense`` call and
    split back. Use this when arc-length resample makes ``L`` differ across
    proposals so a rectangular ``[S, L, 3]`` batch is not available.

    Returns:
        list of E_i with shape ``[L_i, K, B]``.
    """
    if len(se2_list) == 0:
        return []
    if grasps_precomputed is not None:
        grasps = grasps_precomputed
    else:
        grasps = grasp_feat_cpu[grasp_ids].to(
            device=se2_list[0].device, dtype=torch.float32,
        )
        grasps_already_normalized = False

    p_mats: list[torch.Tensor] = []
    lengths: list[int] = []
    for se2 in se2_list:
        se2 = se2.reshape(-1, 3)
        pos_seq, rot_seq = real_pose_seq_from_se2_torch(se2, pos0, rot0)
        rot6d = rot_seq[:, :, :2].reshape(se2.shape[0], -1).to(dtype=torch.float32)
        p_mat = torch.cat([pos_seq.to(dtype=torch.float32), rot6d], dim=-1)
        p_mats.append(p_mat)
        lengths.append(int(p_mat.shape[0]))

    E_all = fa_rt.compute_energies_torch(
        torch.cat(p_mats, dim=0),
        grasps,
        grasps_already_normalized=grasps_already_normalized,
    )
    out: list[torch.Tensor] = []
    offset = 0
    for n in lengths:
        out.append(E_all[offset:offset + n])
        offset += n
    return out


def compute_family_aware_energy_matrix_batched(
    fa_rt: Any,
    se2: torch.Tensor,
    waypoint_idx: Sequence[int],
    grasp_feat_cpu: torch.Tensor,
    grasp_ids: list[int],
    pos0: torch.Tensor,
    rot0: torch.Tensor,
) -> torch.Tensor:
    """Compute pose-domain energies for batched proposal chains.

    Args:
        se2: [S, L, 3]

    Returns:
        E: [S, N, K, B]
    """
    if se2.ndim != 3:
        raise ValueError(f"se2 must be [S, L, 3], got {tuple(se2.shape)}")

    se2 = se2.reshape(se2.shape[0], se2.shape[1], 3)
    th_ref = se2[:, 0:1, 2]
    dx = se2[:, :, 0] - se2[:, 0:1, 0]
    dy = se2[:, :, 1] - se2[:, 0:1, 1]
    dth = wrap_pi_torch(se2[:, :, 2] - th_ref)
    pos_seq = torch.stack(
        [pos0[0] + dx, pos0[1] + dy, torch.full_like(dx, float(pos0[2]))],
        dim=-1,
    )
    c = torch.cos(dth)
    s = torch.sin(dth)
    rz = dth.new_zeros(dth.shape + (3, 3))
    rz[..., 0, 0] = c
    rz[..., 0, 1] = -s
    rz[..., 1, 0] = s
    rz[..., 1, 1] = c
    rz[..., 2, 2] = 1.0
    rot_seq = torch.matmul(rz, rot0)

    idx = torch.as_tensor([int(i) for i in waypoint_idx], device=se2.device, dtype=torch.long)
    pos_sel = pos_seq.index_select(1, idx).to(dtype=torch.float32)
    rot_sel = rot_seq.index_select(1, idx)
    rot6d = rot_sel[..., :, :2].reshape(se2.shape[0], idx.numel(), -1).to(dtype=torch.float32)
    p_mat = torch.cat([pos_sel, rot6d], dim=-1).reshape(-1, 9)
    grasps = grasp_feat_cpu[grasp_ids].to(device=se2.device, dtype=torch.float32)
    E = fa_rt.compute_energies_torch(p_mat, grasps)
    return E.reshape(se2.shape[0], idx.numel(), E.shape[1], E.shape[2])


def run_inner_family_softdp_optimization(
    se2_init_np: np.ndarray,
    *,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    grasp_ids: list[int],
    pos0_np: np.ndarray,
    rot0_np: np.ndarray,
    se2_ref_np: np.ndarray,
    lambda_ebm: float,
    lambda_rg: float,
    lambda_sw: float,
    tau_z: float,
    T_E: float = 1.0,
    lambda_pose: float = 0.0,
    lambda_smooth: float = 0.0,
    lambda_dev: float = 0.0,
    lambda_bal: float = 0.0,
    lambda_step: float = 0.0,
    lambda_curv: float = 0.0,
    lambda_bd: float = 0.0,
    delta_max: float = 0.05,
    sigma_step: float = 0.01,
    boundary_margin: float = 0.05,
    lr: float = 0.01,
    opt_steps: int = 50,
    q_win_alpha: float = 1.0,
    feasible_energy_threshold: float | None = None,
    update_idx: np.ndarray | None = None,
    langevin_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
    use_softdp: bool = True,
    softdp_scope: str = "full",
    use_normalized_opt: bool = False,
    opt_scale_xy: float = 0.05,
    opt_scale_theta: float = 0.3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optimize the repair-region waypoints using the paper's proposal objective
    ``J_prop^R`` (Eq. proposal_objective_full in ``paper/main.tex``):

        J_prop^R = J_SDP_bar^all + lambda_pose * J_pose_bar^R
                   + lambda_bal * J_bal_bar^all + lambda_dev * ||tau_R - tau_R^0||^2
                   + lambda_smooth * J_smooth_bar^{R+} + lambda_step * J_step_bar^{R+}
                   + lambda_curv * J_curv_bar^{R+} + lambda_bd * J_bd_bar(tau_R)

    SoftDP already returns the per-waypoint mean (``normalize=True``). The
    remaining additive terms are likewise divided by trajectory length L so
    that lambdas stay transferable across trajectories of different lengths.
    ``use_normalized_opt`` (xy/theta gradient scaling) is independent of this
    length normalization and is left unchanged.

    Endpoints (se2[0] and se2[-1]) are always kept fixed; only the repair
    region ``R`` given by ``update_idx`` receives gradient updates.

    Args:
        update_idx:                repair region R (waypoint indices); only these
                                   receive gradient updates. Defaults to all
                                   interior waypoints if not given.
        q_win_alpha:               softmin temperature for Q_pose diagnostics.
        feasible_energy_threshold: if set, record lightweight feasible-pose
                                   stats (proxy, not Full-DP certified).
        langevin_noise_std:        if > 0, add Gaussian noise each step (Langevin).
        rng:                       numpy Generator for reproducible Langevin noise.
        use_softdp:                if True (default), include the full-trajectory
                                   Soft-DP term J_SDP^all. If False (EBM-only
                                   ablation), the sequence term is dropped and
                                   ``lambda_pose * J_pose^R`` drives repair instead.
        softdp_scope:              "full" (default, proposed method) evaluates
                                   J_SDP^all over the whole trajectory. "regional"
                                   (Regional SoftDP ablation) restricts the Soft-DP
                                   composition to the repair region R only.

    Returns:
        (se2_optimized_np, diagnostics_dict)
    """
    device = fa_rt.device
    se2_anchor = torch.as_tensor(se2_init_np, device=device, dtype=torch.float64)
    interior_idx = np.arange(1, se2_anchor.shape[0] - 1)
    if interior_idx.size == 0:
        return se2_init_np.copy(), {
            "family_softdp_loss_initial": 0.0,
            "family_softdp_loss_final": 0.0,
            "delta_family_softdp_loss": 0.0,
            "proposal_objective_initial": 0.0,
            "proposal_objective_final": 0.0,
            "time_fwd": 0.0,
            "time_bwd": 0.0,
            "j_bal_final": 0.0,
            "j_step_final": 0.0,
            "j_curv_final": 0.0,
            "j_bd_final": 0.0,
            "j_pose_R_initial": 0.0, "j_pose_R_final": 0.0,
            "j_bal_initial": 0.0, "j_smooth_initial": 0.0, "j_smooth_final": 0.0,
            "j_step_initial": 0.0, "j_curv_initial": 0.0, "j_bd_initial": 0.0,
            "j_dev_initial": 0.0, "j_dev_final": 0.0,
            "weighted_softdp_final": 0.0, "weighted_pose_final": 0.0,
            "weighted_bal_final": 0.0, "weighted_smooth_final": 0.0,
            "weighted_step_final": 0.0, "weighted_curv_final": 0.0,
            "weighted_bd_final": 0.0, "weighted_dev_final": 0.0,
        }

    # Which interior waypoints are optimizable (global energy, local gradient).
    if update_idx is None:
        opt_idx = interior_idx
    else:
        opt_idx = np.array(
            sorted(int(i) for i in update_idx if 1 <= int(i) < se2_anchor.shape[0] - 1),
            dtype=np.int64,
        )
        if opt_idx.size == 0:
            opt_idx = interior_idx

    n_pos = int(se2_anchor.shape[0])
    all_idx = list(range(n_pos))
    # Per-waypoint length scale: SoftDP already uses normalize=True (= /W);
    # divide the remaining additive objective terms by the same L so lambdas
    # stay transferable across trajectories of different lengths.
    L_norm = float(max(n_pos, 1))
    rplus_mask = region_plus_mask(n_pos, opt_idx, radius=1)
    seg_mask_np = rplus_mask[: n_pos - 1] if n_pos > 1 else np.zeros(0, dtype=bool)
    curv_mask_np = rplus_mask[1 : n_pos - 1] if n_pos > 2 else np.zeros(0, dtype=bool)
    scope = str(softdp_scope).strip().lower()

    pos0 = torch.as_tensor(pos0_np, device=device, dtype=torch.float64)
    rot0 = torch.as_tensor(rot0_np, device=device, dtype=torch.float64)
    prox_ref = torch.as_tensor(
        se2_ref_np[opt_idx], device=device, dtype=torch.float64
    ).detach()
    anchor_opt = se2_anchor[opt_idx].detach()
    scale_vec = torch.tensor(
        [float(opt_scale_xy), float(opt_scale_xy), float(opt_scale_theta)],
        device=device, dtype=torch.float64,
    )

    if use_normalized_opt:
        var = torch.zeros_like(anchor_opt).requires_grad_(True)
        prox_ref_norm = (prox_ref - anchor_opt) / scale_vec
    else:
        var = anchor_opt.clone().requires_grad_(True)
        prox_ref_norm = prox_ref

    opt_mask = torch.zeros(se2_anchor.shape[0], dtype=torch.bool, device=device)
    opt_mask[opt_idx] = True

    was_training = fa_rt.model.training
    fa_rt.model.train(False)
    t_fwd = 0.0
    t_bwd = 0.0
    last_soft = 0.0
    last_loss = 0.0
    init_soft = None
    init_loss = None
    init_pose = init_bal = init_smooth = init_step = init_curv = init_bd = init_dev = None
    init_q_win_mean = init_q_win_max = None
    final_q_win_mean = final_q_win_max = None
    feas_initial: dict[str, float] = {}
    feas_final: dict[str, float] = {}

    def assemble(v: torch.Tensor) -> torch.Tensor:
        full = se2_anchor.clone()
        if use_normalized_opt:
            pose = anchor_opt + v * scale_vec
            pose[:, 2] = (pose[:, 2] + math.pi) % (2.0 * math.pi) - math.pi
            full[opt_idx] = pose
        else:
            full[opt_idx] = v
        return full

    for step in range(int(opt_steps)):
        var.grad = None
        full = assemble(var)

        t0 = time.perf_counter()
        E = compute_family_aware_energy_matrix(
            fa_rt, full, all_idx, grasp_feat_cpu, grasp_ids, pos0, rot0
        )   # [n_pos, K, B]
        t_fwd += time.perf_counter() - t0

        q_pose = compute_family_q_win(E, alpha=q_win_alpha)   # [n_pos]
        if use_softdp:
            E_dp = E[opt_idx] if scope == "regional" else E
            j_soft, _ = family_softdp_fast(
                E_dp, float(tau_z), float(lambda_rg), float(lambda_sw),
                T_E=float(T_E), normalize=True,
            )
        else:
            # EBM-only ablation: drop the sequence term; lambda_pose * J_pose^R
            # drives repair instead.
            j_soft = q_pose.sum() * 0.0
        # Length-normalize additive terms to match SoftDP's per-waypoint scale.
        j_pose_R = q_pose[opt_idx].sum() / L_norm
        j_bal = compute_balance_term(q_pose) / L_norm
        j_smooth = compute_smooth_length_term(full, seg_mask_np) / L_norm
        j_step = compute_step_margin_term(full, seg_mask_np, float(delta_max), float(sigma_step)) / L_norm
        j_curv = compute_curv_term(full, curv_mask_np) / L_norm
        j_bd = compute_boundary_term(full, opt_mask, float(boundary_margin)) / L_norm
        # Dev is over the free variables (not a waypoint sum); keep as-is so
        # lambda_dev retains its existing physical meaning under use_normalized_opt.
        dev = float(lambda_dev) * 0.5 * torch.sum((var - prox_ref_norm) ** 2)
        loss = (
            float(lambda_ebm) * j_soft
            + float(lambda_pose) * j_pose_R
            + float(lambda_bal) * j_bal
            + float(lambda_smooth) * j_smooth
            + float(lambda_step) * j_step
            + float(lambda_curv) * j_curv
            + float(lambda_bd) * j_bd
            + dev
        )
        last_soft = float(j_soft.detach().cpu())
        last_loss = float(loss.detach().cpu())
        last_smooth = float(j_smooth.detach().cpu())
        last_dev = float(dev.detach().cpu()) if isinstance(dev, torch.Tensor) else float(dev)
        last_pose, last_bal, last_step, last_curv, last_bd = (
            float(j_pose_R.detach().cpu()), float(j_bal.detach().cpu()),
            float(j_step.detach().cpu()), float(j_curv.detach().cpu()),
            float(j_bd.detach().cpu()),
        )

        if step == 0:
            init_soft = last_soft
            init_loss = last_loss
            init_pose, init_bal, init_smooth, init_step, init_curv, init_bd, init_dev = (
                last_pose, last_bal, last_smooth, last_step, last_curv, last_bd, last_dev,
            )
            with torch.no_grad():
                q0 = compute_family_q_win(E, alpha=q_win_alpha)
                init_q_win_mean = float(q0.mean().item())
                init_q_win_max = float(q0.max().item())
                if feasible_energy_threshold is not None:
                    feas_initial = family_feasible_window_stats(
                        E, float(feasible_energy_threshold)
                    )

        t1 = time.perf_counter()
        loss.backward()
        t_bwd += time.perf_counter() - t1

        # Unadjusted Langevin step on optimizable waypoints.
        with torch.no_grad():
            var.add_(var.grad, alpha=-float(lr))
            if float(langevin_noise_std) > 0.0:
                if rng is not None:
                    noise_np = rng.normal(0.0, float(langevin_noise_std), size=tuple(var.shape))
                    noise = torch.as_tensor(noise_np, device=device, dtype=var.dtype)
                else:
                    noise = torch.randn_like(var) * float(langevin_noise_std)
                var.add_(noise)

    # Final diagnostics on the optimized trajectory.
    with torch.no_grad():
        full = assemble(var)
        E_final = compute_family_aware_energy_matrix(
            fa_rt, full, all_idx, grasp_feat_cpu, grasp_ids, pos0, rot0
        )
        qf = compute_family_q_win(E_final, alpha=q_win_alpha)
        final_q_win_mean = float(qf.mean().item())
        final_q_win_max = float(qf.max().item())
        if feasible_energy_threshold is not None:
            feas_final = family_feasible_window_stats(
                E_final, float(feasible_energy_threshold)
            )

    fa_rt.model.train(was_training)
    full_final = assemble(var).detach().cpu().numpy()
    full_final[0] = se2_init_np[0]
    full_final[-1] = se2_init_np[-1]

    diag: dict[str, Any] = {
        "family_softdp_loss_initial": float(init_soft) if init_soft is not None else last_soft,
        "family_softdp_loss_final": last_soft,
        "delta_family_softdp_loss": (
            last_soft - float(init_soft) if init_soft is not None else 0.0
        ),
        "proposal_objective_initial": float(init_loss) if init_loss is not None else last_loss,
        "proposal_objective_final": last_loss,
        "q_win_initial_mean": init_q_win_mean,
        "q_win_initial_max": init_q_win_max,
        "q_win_final_mean": final_q_win_mean,
        "q_win_final_max": final_q_win_max,
        "delta_q_win_mean": (
            (final_q_win_mean - init_q_win_mean)
            if (final_q_win_mean is not None and init_q_win_mean is not None)
            else None
        ),
        "time_fwd": t_fwd,
        "time_bwd": t_bwd,
        "optimizer": "langevin",
        "N_win": n_pos,
        "K": len(grasp_ids),
        "num_update_waypoints": int(opt_idx.size),
        "j_pose_R_final": last_pose,
        "j_bal_final": last_bal,
        "j_step_final": last_step,
        "j_curv_final": last_curv,
        "j_bd_final": last_bd,
        # Raw (unweighted) term breakdown, initial vs. final, for diagnosing
        # which objective term drives the proposal ranking (see readme.md).
        "j_pose_R_initial": init_pose,
        "j_bal_initial": init_bal,
        "j_smooth_initial": init_smooth,
        "j_smooth_final": last_smooth,
        "j_step_initial": init_step,
        "j_curv_initial": init_curv,
        "j_bd_initial": init_bd,
        "j_dev_initial": init_dev,
        "j_dev_final": last_dev,
        # Weighted contributions to the final loss (lambda * term), so term
        # magnitudes can be compared directly on the scale that matters for
        # ranking/optimization, not just their raw (unweighted) values.
        "weighted_softdp_final": float(lambda_ebm) * last_soft,
        "weighted_pose_final": float(lambda_pose) * last_pose,
        "weighted_bal_final": float(lambda_bal) * last_bal,
        "weighted_smooth_final": float(lambda_smooth) * last_smooth,
        "weighted_step_final": float(lambda_step) * last_step,
        "weighted_curv_final": float(lambda_curv) * last_curv,
        "weighted_bd_final": float(lambda_bd) * last_bd,
        "weighted_dev_final": last_dev,
        "use_normalized_opt": bool(use_normalized_opt),
        "terms_length_normalized": True,
        "n_waypoints": int(n_pos),
        "opt_scale_xy": float(opt_scale_xy),
        "opt_scale_theta": float(opt_scale_theta),
    }
    if feas_initial:
        diag["feasible_window_stats_initial"] = feas_initial
    if feas_final:
        diag["feasible_window_stats_final"] = feas_final
    return full_final, diag


def run_batched_family_softdp_langevin_optimization(
    se2_init_np: np.ndarray,
    *,
    num_proposals: int,
    proposal_seed: int,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    grasp_ids: list[int],
    pos0_np: np.ndarray,
    rot0_np: np.ndarray,
    se2_ref_np: np.ndarray,
    lambda_ebm: float,
    lambda_rg: float,
    lambda_sw: float,
    tau_z: float,
    T_E: float = 1.0,
    lambda_pose: float = 0.0,
    lambda_smooth: float = 0.0,
    lambda_dev: float = 0.0,
    lambda_bal: float = 0.0,
    lambda_step: float = 0.0,
    lambda_curv: float = 0.0,
    lambda_bd: float = 0.0,
    delta_max: float = 0.05,
    sigma_step: float = 0.01,
    boundary_margin: float = 0.05,
    lr: float = 0.01,
    opt_steps: int = 50,
    q_win_alpha: float = 1.0,
    feasible_energy_threshold: float | None = None,
    update_idx: np.ndarray | None = None,
    langevin_noise_std: float = 0.0,
    init_perturb_std: float = 0.0,
    use_softdp: bool = True,
    softdp_scope: str = "full",
    use_normalized_opt: bool = False,
    opt_scale_xy: float = 0.05,
    opt_scale_theta: float = 0.3,
    ctrl_basis_np: np.ndarray | None = None,
    ctrl_free_idx_np: np.ndarray | None = None,
    max_batch_size: int | None = None,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Run all proposal chains as one GPU batch.

    WRS IK and hard verification still happen outside this function after Top-K
    filtering. This function keeps the EBM forward, Soft-DP, objective, gradient,
    and Langevin update on GPU for all proposal chains at once.

    If ``max_batch_size`` is set and ``num_proposals`` exceeds it, chains are
    processed in sequential GPU micro-batches (same total S, lower peak VRAM).
    """
    n_total = max(1, int(num_proposals))
    mb = n_total
    if max_batch_size is not None and int(max_batch_size) > 0:
        mb = min(n_total, int(max_batch_size))
    if n_total > mb:
        outs: list[np.ndarray] = []
        diags: list[dict[str, Any]] = []
        kw = dict(
            fa_rt=fa_rt, grasp_feat_cpu=grasp_feat_cpu, grasp_ids=grasp_ids,
            pos0_np=pos0_np, rot0_np=rot0_np, se2_ref_np=se2_ref_np,
            lambda_ebm=lambda_ebm, lambda_rg=lambda_rg, lambda_sw=lambda_sw, tau_z=tau_z,
            T_E=T_E, lambda_pose=lambda_pose, lambda_smooth=lambda_smooth,
            lambda_dev=lambda_dev, lambda_bal=lambda_bal, lambda_step=lambda_step,
            lambda_curv=lambda_curv, lambda_bd=lambda_bd, delta_max=delta_max,
            sigma_step=sigma_step, boundary_margin=boundary_margin, lr=lr,
            opt_steps=opt_steps, q_win_alpha=q_win_alpha,
            feasible_energy_threshold=feasible_energy_threshold,
            update_idx=update_idx, langevin_noise_std=langevin_noise_std,
            init_perturb_std=init_perturb_std,
            use_softdp=use_softdp, softdp_scope=softdp_scope,
            use_normalized_opt=use_normalized_opt, opt_scale_xy=opt_scale_xy,
            opt_scale_theta=opt_scale_theta, ctrl_basis_np=ctrl_basis_np,
            ctrl_free_idx_np=ctrl_free_idx_np, max_batch_size=mb,
        )
        for start in range(0, n_total, mb):
            chunk_n = min(mb, n_total - start)
            o, d = run_batched_family_softdp_langevin_optimization(
                se2_init_np,
                num_proposals=chunk_n,
                proposal_seed=int(proposal_seed) + start,
                **kw,
            )
            outs.extend(o)
            diags.extend(d)
            if fa_rt.device.type == "cuda":
                torch.cuda.empty_cache()
        return outs, diags

    device = fa_rt.device
    n_chains = n_total
    se2_anchor = torch.as_tensor(se2_init_np, device=device, dtype=torch.float64)
    interior_idx = np.arange(1, se2_anchor.shape[0] - 1)
    if interior_idx.size == 0:
        outs = [se2_init_np.copy() for _ in range(n_chains)]
        diags = [{
            "family_softdp_loss_initial": 0.0,
            "family_softdp_loss_final": 0.0,
            "delta_family_softdp_loss": 0.0,
            "proposal_objective_initial": 0.0,
            "proposal_objective_final": 0.0,
            "time_fwd": 0.0,
            "time_bwd": 0.0,
            "optimizer": "batched_langevin",
        } for _ in range(n_chains)]
        return outs, diags

    if update_idx is None:
        opt_idx = interior_idx
    else:
        opt_idx = np.array(
            sorted(int(i) for i in update_idx if 1 <= int(i) < se2_anchor.shape[0] - 1),
            dtype=np.int64,
        )
        if opt_idx.size == 0:
            opt_idx = interior_idx

    # Control-point mode: optimize spline control points instead of raw
    # waypoints, so proposals stay smooth. All interior control points move.
    ctrl_mode = ctrl_basis_np is not None
    if ctrl_mode:
        opt_idx = interior_idx

    n_pos = int(se2_anchor.shape[0])
    all_idx = list(range(n_pos))
    # Same per-waypoint length scale as SoftDP normalize=True (see single-chain path).
    L_norm = float(max(n_pos, 1))
    if ctrl_mode:
        seg_mask_np = np.ones(max(0, n_pos - 1), dtype=bool)
        curv_mask_np = np.ones(max(0, n_pos - 2), dtype=bool)
    else:
        rplus_mask = region_plus_mask(n_pos, opt_idx, radius=1)
        seg_mask_np = rplus_mask[: n_pos - 1] if n_pos > 1 else np.zeros(0, dtype=bool)
        curv_mask_np = rplus_mask[1 : n_pos - 1] if n_pos > 2 else np.zeros(0, dtype=bool)
    scope = str(softdp_scope).strip().lower()

    pos0 = torch.as_tensor(pos0_np, device=device, dtype=torch.float64)
    rot0 = torch.as_tensor(rot0_np, device=device, dtype=torch.float64)
    scale_vec = torch.tensor(
        [float(opt_scale_xy), float(opt_scale_xy), float(opt_scale_theta)],
        device=device,
        dtype=torch.float64,
    )
    # ctrl_local: additive smooth offset from only the K free control points
    # nearest the broken region (rest of the trajectory kept exactly = original).
    ctrl_local = ctrl_mode and ctrl_free_idx_np is not None
    if ctrl_mode:
        basis = torch.as_tensor(ctrl_basis_np, device=device, dtype=torch.float64)
        if ctrl_local:
            free_idx = torch.as_tensor(np.asarray(ctrl_free_idx_np, dtype=np.int64), device=device)
            basis_free = basis[:, free_idx]
            anchor_opt = torch.zeros((int(free_idx.numel()), 3), device=device, dtype=torch.float64)
            prox_ref = anchor_opt.clone()
        else:
            from experiment.trajectory_cache.bspline_paths import fit_control_points_clamped
            se2f = np.asarray(se2_init_np, dtype=np.float64).copy()
            ctrl_anchor_np = fit_control_points_clamped(
                se2f, ctrl_basis_np.shape[1], lambda_fit=0.01,
            )
            ctrl_anchor = torch.as_tensor(ctrl_anchor_np, device=device, dtype=torch.float64)
            anchor_opt = ctrl_anchor[1:-1].detach()
            prox_ref = anchor_opt.clone()
    else:
        prox_ref = torch.as_tensor(se2_ref_np[opt_idx], device=device, dtype=torch.float64).detach()
        anchor_opt = se2_anchor[opt_idx].detach()

    if use_normalized_opt:
        var = torch.zeros((n_chains,) + tuple(anchor_opt.shape), device=device, dtype=torch.float64)
        prox_ref_norm = ((prox_ref - anchor_opt) / scale_vec).unsqueeze(0).expand_as(var)
    else:
        var = anchor_opt.unsqueeze(0).expand(n_chains, -1, -1).clone()
        prox_ref_norm = prox_ref.unsqueeze(0).expand_as(var)

    # Optional initial random perturbation of the optimized waypoints (per chain),
    # applied before Langevin so the S proposals no longer share one start point.
    if float(init_perturb_std) > 0.0:
        gi = torch.Generator(device=device)
        gi.manual_seed(int(proposal_seed) + 999983)
        pert = torch.randn(var.shape, device=device, dtype=var.dtype, generator=gi) * float(init_perturb_std)
        if not use_normalized_opt:
            pert = pert * scale_vec
        var = (var + pert).contiguous()

    var.requires_grad_(True)

    opt_mask = torch.zeros(n_pos, dtype=torch.bool, device=device)
    opt_mask[opt_idx] = True

    gen = torch.Generator(device=device)
    gen.manual_seed(int(proposal_seed))

    was_training = fa_rt.model.training
    fa_rt.model.train(False)
    t_fwd = 0.0
    t_bwd = 0.0

    init_soft = init_loss = None
    init_pose = init_bal = init_smooth = init_step = init_curv = init_bd = init_dev = None
    init_q_win_mean = init_q_win_max = None
    feas_initial: list[dict[str, float]] = []

    last_soft = last_loss = last_pose = last_bal = last_smooth = None
    last_step = last_curv = last_bd = last_dev = None

    def assemble(v: torch.Tensor) -> torch.Tensor:
        if ctrl_local:
            offset = v * scale_vec if use_normalized_opt else v
            delta = torch.einsum("pk,nkd->npd", basis_free, offset)
            full = se2_anchor.unsqueeze(0).expand(n_chains, -1, -1) + delta
            full[:, :, 2] = wrap_pi_torch(full[:, :, 2])
            full[:, 0] = se2_anchor[0]
            full[:, -1] = se2_anchor[-1]
            return full
        if ctrl_mode:
            c = anchor_opt.unsqueeze(0) + v * scale_vec if use_normalized_opt else v
            ctrl_full = ctrl_anchor.unsqueeze(0).expand(n_chains, -1, -1).clone()
            ctrl_full[:, 1:-1] = c
            full = torch.einsum("pc,ncd->npd", basis, ctrl_full)
            full[:, :, 2] = wrap_pi_torch(full[:, :, 2])
            full[:, 0] = se2_anchor[0]
            full[:, -1] = se2_anchor[-1]
            return full
        full = se2_anchor.unsqueeze(0).expand(n_chains, -1, -1).clone()
        if use_normalized_opt:
            pose = anchor_opt.unsqueeze(0) + v * scale_vec
            pose[:, :, 2] = wrap_pi_torch(pose[:, :, 2])
            full[:, opt_idx] = pose
        else:
            full[:, opt_idx] = v
        return full

    grad_steps = max(0, int(opt_steps))
    n_forward = grad_steps if grad_steps > 0 else 1
    for step in range(n_forward):
        var.grad = None
        full = assemble(var)

        t0 = time.perf_counter()
        E = compute_family_aware_energy_matrix_batched(
            fa_rt, full, all_idx, grasp_feat_cpu, grasp_ids, pos0, rot0
        )
        t_fwd += time.perf_counter() - t0

        q_pose = compute_family_q_win_batched(E, alpha=q_win_alpha)
        if use_softdp:
            E_dp = E[:, opt_idx] if scope == "regional" else E
            j_soft, _ = family_softdp_fast_batched(
                E_dp, float(tau_z), float(lambda_rg), float(lambda_sw),
                T_E=float(T_E), normalize=True,
            )
        else:
            j_soft = q_pose.sum(dim=1) * 0.0

        j_pose_R = q_pose[:, opt_idx].sum(dim=1) / L_norm
        j_bal = compute_balance_term_batched(q_pose) / L_norm
        j_smooth = compute_smooth_length_term_batched(full, seg_mask_np) / L_norm
        j_step = compute_step_margin_term_batched(full, seg_mask_np, float(delta_max), float(sigma_step)) / L_norm
        j_curv = compute_curv_term_batched(full, curv_mask_np) / L_norm
        j_bd = compute_boundary_term_batched(full, opt_mask, float(boundary_margin)) / L_norm
        if ctrl_mode:
            anchor_full = se2_anchor.unsqueeze(0)
            if use_normalized_opt:
                d_xy = (full[:, :, :2] - anchor_full[:, :, :2]) / scale_vec[:2]
                d_th = wrap_pi_torch(full[:, :, 2] - anchor_full[:, :, 2]) / scale_vec[2]
            else:
                d_xy = full[:, :, :2] - anchor_full[:, :, :2]
                d_th = wrap_pi_torch(full[:, :, 2] - anchor_full[:, :, 2])
            # Dev over the full trajectory in ctrl mode: also /L so it stays
            # on the same per-waypoint scale as SoftDP / pose / geom terms.
            dev = float(lambda_dev) * 0.5 * (d_xy.pow(2).sum(dim=(1, 2)) + d_th.pow(2).sum(dim=1)) / L_norm
        else:
            # Free-variable proximal term (normalized opt units); keep unscaled.
            dev = float(lambda_dev) * 0.5 * torch.sum((var - prox_ref_norm) ** 2, dim=(1, 2))
        loss_vec = (
            float(lambda_ebm) * j_soft
            + float(lambda_pose) * j_pose_R
            + float(lambda_bal) * j_bal
            + float(lambda_smooth) * j_smooth
            + float(lambda_step) * j_step
            + float(lambda_curv) * j_curv
            + float(lambda_bd) * j_bd
            + dev
        )

        last_soft, last_loss = j_soft.detach(), loss_vec.detach()
        last_pose, last_bal = j_pose_R.detach(), j_bal.detach()
        last_smooth, last_step = j_smooth.detach(), j_step.detach()
        last_curv, last_bd, last_dev = j_curv.detach(), j_bd.detach(), dev.detach()

        if step == 0:
            init_soft, init_loss = last_soft, last_loss
            init_pose, init_bal = last_pose, last_bal
            init_smooth, init_step = last_smooth, last_step
            init_curv, init_bd, init_dev = last_curv, last_bd, last_dev
            with torch.no_grad():
                q0 = compute_family_q_win_batched(E, alpha=q_win_alpha)
                init_q_win_mean = q0.mean(dim=1).detach()
                init_q_win_max = q0.max(dim=1).values.detach()
                if feasible_energy_threshold is not None:
                    feas_initial = family_feasible_window_stats_batched(E, float(feasible_energy_threshold))

        if grad_steps <= 0:
            break

        t1 = time.perf_counter()
        loss_vec.sum().backward()
        t_bwd += time.perf_counter() - t1

        with torch.no_grad():
            var.add_(var.grad, alpha=-float(lr))
            if float(langevin_noise_std) > 0.0:
                noise = torch.randn(
                    var.shape,
                    device=device,
                    dtype=var.dtype,
                    generator=gen,
                ) * float(langevin_noise_std)
                var.add_(noise)

    with torch.no_grad():
        full = assemble(var)
        E_final = compute_family_aware_energy_matrix_batched(
            fa_rt, full, all_idx, grasp_feat_cpu, grasp_ids, pos0, rot0
        )
        qf = compute_family_q_win_batched(E_final, alpha=q_win_alpha)
        final_q_win_mean = qf.mean(dim=1).detach()
        final_q_win_max = qf.max(dim=1).values.detach()
        feas_final = (
            family_feasible_window_stats_batched(E_final, float(feasible_energy_threshold))
            if feasible_energy_threshold is not None
            else []
        )

    fa_rt.model.train(was_training)
    full_final = assemble(var).detach().cpu().numpy()
    full_final[:, 0] = se2_init_np[0]
    full_final[:, -1] = se2_init_np[-1]

    outs: list[np.ndarray] = []
    diags: list[dict[str, Any]] = []
    for i in range(n_chains):
        init_soft_i = float(init_soft[i].cpu()) if init_soft is not None else float(last_soft[i].cpu())
        init_loss_i = float(init_loss[i].cpu()) if init_loss is not None else float(last_loss[i].cpu())
        final_soft_i = float(last_soft[i].cpu())
        final_loss_i = float(last_loss[i].cpu())
        init_q_mean_i = float(init_q_win_mean[i].cpu()) if init_q_win_mean is not None else None
        final_q_mean_i = float(final_q_win_mean[i].cpu())
        diag = {
            "family_softdp_loss_initial": init_soft_i,
            "family_softdp_loss_final": final_soft_i,
            "delta_family_softdp_loss": final_soft_i - init_soft_i,
            "proposal_objective_initial": init_loss_i,
            "proposal_objective_final": final_loss_i,
            "q_win_initial_mean": init_q_mean_i,
            "q_win_initial_max": float(init_q_win_max[i].cpu()) if init_q_win_max is not None else None,
            "q_win_final_mean": final_q_mean_i,
            "q_win_final_max": float(final_q_win_max[i].cpu()),
            "delta_q_win_mean": final_q_mean_i - init_q_mean_i if init_q_mean_i is not None else None,
            "time_fwd": t_fwd,
            "time_bwd": t_bwd,
            "optimizer": "batched_langevin",
            "N_win": n_pos,
            "K": len(grasp_ids),
            "num_update_waypoints": int(opt_idx.size),
            "j_pose_R_initial": float(init_pose[i].cpu()) if init_pose is not None else None,
            "j_pose_R_final": float(last_pose[i].cpu()),
            "j_bal_initial": float(init_bal[i].cpu()) if init_bal is not None else None,
            "j_bal_final": float(last_bal[i].cpu()),
            "j_smooth_initial": float(init_smooth[i].cpu()) if init_smooth is not None else None,
            "j_smooth_final": float(last_smooth[i].cpu()),
            "j_step_initial": float(init_step[i].cpu()) if init_step is not None else None,
            "j_step_final": float(last_step[i].cpu()),
            "j_curv_initial": float(init_curv[i].cpu()) if init_curv is not None else None,
            "j_curv_final": float(last_curv[i].cpu()),
            "j_bd_initial": float(init_bd[i].cpu()) if init_bd is not None else None,
            "j_bd_final": float(last_bd[i].cpu()),
            "j_dev_initial": float(init_dev[i].cpu()) if init_dev is not None else None,
            "j_dev_final": float(last_dev[i].cpu()),
            "weighted_softdp_final": float(lambda_ebm) * float(last_soft[i].cpu()),
            "weighted_pose_final": float(lambda_pose) * float(last_pose[i].cpu()),
            "weighted_bal_final": float(lambda_bal) * float(last_bal[i].cpu()),
            "weighted_smooth_final": float(lambda_smooth) * float(last_smooth[i].cpu()),
            "weighted_step_final": float(lambda_step) * float(last_step[i].cpu()),
            "weighted_curv_final": float(lambda_curv) * float(last_curv[i].cpu()),
            "weighted_bd_final": float(lambda_bd) * float(last_bd[i].cpu()),
            "weighted_dev_final": float(last_dev[i].cpu()),
            "use_normalized_opt": bool(use_normalized_opt),
            "terms_length_normalized": True,
            "n_waypoints": int(n_pos),
            "opt_scale_xy": float(opt_scale_xy),
            "opt_scale_theta": float(opt_scale_theta),
        }
        if feas_initial:
            diag["feasible_window_stats_initial"] = feas_initial[i]
        if feas_final:
            diag["feasible_window_stats_final"] = feas_final[i]
        outs.append(full_final[i].copy())
        diags.append(diag)
    return outs, diags
