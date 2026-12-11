"""Bridge: a live, calibrated ``FamilyAwareRuntime`` checkpoint -> a
``LocalCostFn`` for ``experiment.protocol_v2.proposal.compute_j_pr``.

Reuses existing, already-tested infra rather than reimplementing pose/grasp
feature construction:

    - ``experiment.pipelines.core.family_softdp.compute_family_aware_energy_matrix``
      for the SE(2) -> SE(3) -> rho(T) -> E_phi(p, u) pipeline (this is the
      SAME function the legacy pipeline uses, so this bridge is guaranteed
      consistent with how the checkpoint was trained/exported).
    - ``family_aware_ebm.data.export_from_dpath._load_grasp_features`` for
      the ``pos3 + rot6d + ee_width`` grasp feature vector.
    - ``experiment.protocol_v2.ebm_cost.mode_cost`` for the calibrated
      ``c = softplus((E - h_e) / t_e)`` conversion (plan Sec. 2/"对齐原则").
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
from experiment.pipelines.core.family_softdp import (
    compute_family_aware_energy_matrix,
    compute_family_aware_energy_matrix_concat,
)
from new_experiment.core.ebm_cost import mode_cost

_FAMILY_AWARE_EBM_ROOT = Path(__file__).resolve().parents[2] / "family_aware_ebm"
if str(_FAMILY_AWARE_EBM_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_FAMILY_AWARE_EBM_ROOT.parent))


def load_grasp_features(grasp_pkl_path: str) -> np.ndarray:
    """``[K, 10]`` grasp feature array (pos3 + rot6d + ee_width), matching
    the EBM's training-time grasp representation exactly.
    """
    from family_aware_ebm.data.export_from_dpath import _load_grasp_features
    return _load_grasp_features(grasp_pkl_path)


def load_calibrated_runtime(checkpoint_path: str, device: torch.device | None = None):
    """Return ``(fa_rt, h_e, t_e)``; raises if the checkpoint has no
    calibration metadata (plan: never fall back to an uncalibrated
    default in a new-protocol experiment)."""
    from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint

    fa_rt = FamilyAwareRuntime.from_checkpoint(checkpoint_path, device)
    ckpt = load_checkpoint(checkpoint_path, fa_rt.device)
    cal = get_calibration(ckpt, required=True)
    return fa_rt, float(cal["h_e"]), float(cal["t_e"])


def make_local_cost_fn(
    fa_rt: FamilyAwareRuntime,
    grasp_feat_cpu: torch.Tensor,
    grasp_ids: list[int],
    pos0: torch.Tensor,
    rot0: torch.Tensor,
    h_e: float,
    t_e: float,
    *,
    gamma_e: float = 1.0,
):
    """Build a ``LocalCostFn`` (``p_bar[L+1, 3] -> c[L+1, U]``) for
    ``proposal.compute_j_pr``. ``p_bar`` here is treated as RAW planar
    ``(x, y, theta)`` (no B-spline yaw scaling by ``r_theta`` -- this bridge
    intentionally keeps optimization coordinates and EBM query coordinates
    decoupled; ``r_theta`` scaling, if desired, should be applied only to
    ``J_dev``/``J_geo``'s internal metric, not to the pose handed to the
    EBM/HG-DP, which must always see true SE(2) waypoints).

    Fixed grasp rows are selected and normalized ONCE when the closure is
    built so every Langevin/Adam step reuses the same device buffers.
    """
    grasps_norm = fa_rt.normalize_grasps_raw(grasp_feat_cpu[list(grasp_ids)])

    def _pack_from_E(
        E: torch.Tensor,
        p_bar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        L_plus_1 = E.shape[0]
        E_flat = E.reshape(L_plus_1, E.shape[1] * E.shape[2])
        c = mode_cost(E_flat, h_e, t_e, gamma_e=gamma_e)
        margin = (E_flat - float(h_e)) / float(t_e)
        return (
            c.to(device=p_bar.device, dtype=p_bar.dtype),
            margin.to(device=p_bar.device, dtype=p_bar.dtype),
        )

    def cost_and_margin(
        p_bar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # real_pose_seq_from_se2_torch requires se2's dtype to match
        # pos0/rot0 (float32); p_bar itself may be float64 (protocol_v2's
        # SoftDP/HG-DP path uses float64 throughout for numerical
        # stability) so we cast on the way in and cast the resulting
        # energies back to p_bar's dtype so gradients still flow correctly.
        #
        # Device: FamilyAwareRuntime.compute_energies_torch ALWAYS moves its
        # inputs to fa_rt.device and returns its output there too (so E, and
        # therefore c, live on fa_rt.device regardless of what device se2
        # was on) -- so c must be moved back to p_bar's device explicitly,
        # not just its dtype, or every caller elsewhere in protocol_v2 (whose
        # tensors are NOT necessarily on fa_rt.device) would silently break
        # the moment fa_rt is on a different device than p_bar (e.g. a GPU
        # checkpoint used with protocol_v2's CPU-default tensors). Device
        # transfer is differentiable, so gradients still flow correctly.
        se2 = p_bar.reshape(-1, 3).to(dtype=pos0.dtype)
        L_plus_1 = se2.shape[0]
        E = compute_family_aware_energy_matrix(
            fa_rt, se2, list(range(L_plus_1)), grasp_feat_cpu, grasp_ids, pos0, rot0,
            grasps_precomputed=grasps_norm, grasps_already_normalized=True,
        )  # [L+1, K, B]
        return _pack_from_E(E, p_bar)

    def cost_and_margin_batch(
        p_bars: list[torch.Tensor],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """One EBM forward for many variable-length trajectories."""
        if len(p_bars) == 0:
            return []
        if len(p_bars) == 1:
            return [cost_and_margin(p_bars[0])]
        se2_list = [p.reshape(-1, 3).to(dtype=pos0.dtype) for p in p_bars]
        E_list = compute_family_aware_energy_matrix_concat(
            fa_rt, se2_list, grasp_feat_cpu, grasp_ids, pos0, rot0,
            grasps_precomputed=grasps_norm, grasps_already_normalized=True,
        )
        return [_pack_from_E(E, p) for E, p in zip(E_list, p_bars)]

    def fn(p_bar: torch.Tensor) -> torch.Tensor:
        return cost_and_margin(p_bar)[0]

    def cost_batch(p_bars: list[torch.Tensor]) -> list[torch.Tensor]:
        return [c for c, _ in cost_and_margin_batch(p_bars)]

    fn.cost_and_margin = cost_and_margin
    fn.cost_and_margin_batch = cost_and_margin_batch
    fn.cost_batch = cost_batch
    return fn
