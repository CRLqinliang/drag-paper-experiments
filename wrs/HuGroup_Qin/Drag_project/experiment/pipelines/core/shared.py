"""Core shared helpers for pipeline experiments.

Merges:
- cli_common     (CLI parsing utilities)
- exp_core       (EBM energies, metrics, checkpoint threshold)
- trajectory/grasp/Q-list helpers
- Geometry / SE(2) / trajectory helpers
  (DP-specific functions live in core.full_dp)
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from copy import deepcopy
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import numpy as np
import torch

from experiment.hard_check.branch_dp import solve_global_grasp_family_dp
from experiment.hard_check.sequence_check import check_sequence_from_cached_branches
from experiment.lib.core.schemas import ExperimentConfig, Trajectory
from experiment.lib.io.exp1_precomputed import record_to_trajectory
from experiment.lib.metrics.classification import (
    classification_report_dict,
    confusion_matrix_2x2,
    roc_pr_auc,
    unsafe_rate,
)
from experiment.lib.metrics.trajectory_scores import MixtureWeights  # noqa: F401
from experiment.lib.models.ebm_adapter import EBMRuntime, get_optimal_threshold_from_checkpoint
from experiment.lib.trajectory.windowing import build_multiphase_windows

# ---------------------------------------------------------------------------
# cli_common
# ---------------------------------------------------------------------------

def parse_csv_int(s: str | None) -> list[int] | None:
    if not (s or "").strip():
        return None
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_float_list(s: str | None) -> list[float]:
    if not (s or "").strip():
        return []
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def parse_methods(
    s: str | None,
    *,
    allowed: frozenset[str],
    normalize: Callable[[str], str] | None = None,
) -> tuple[str, ...] | None:
    if not (s or "").strip():
        return None
    out: list[str] = []
    for x in s.split(","):
        t = x.strip()
        if not t:
            continue
        u = normalize(t) if normalize is not None else t
        if u not in allowed:
            raise SystemExit(f"未知 methods 项={t}（规范化后 {u}）；需在 {sorted(allowed)} 内")
        out.append(u)
    return tuple(out) if out else None


# ---------------------------------------------------------------------------
# exp_core
# ---------------------------------------------------------------------------

def ebm_energies_one_grasp_multiphase(
    rt: EBMRuntime,
    tau: Trajectory,
    H: int,
    phase_setting: str,
    grasp_id: int,
    batch_size: int,
) -> np.ndarray:
    windows = build_multiphase_windows(tau, int(H), phase_setting)
    if not windows:
        return np.zeros((0,), dtype=np.float64)
    m = int(rt.grasp_table.features.shape[0])
    gid = int(grasp_id)
    if not (0 <= gid < m):
        raise ValueError(f"grasp_id {gid} 越界，有效 [0, {m})")
    e_all = rt.evaluate_ebm_on_windows(windows, m, batch_size=int(batch_size))
    return np.asarray(e_all[:, gid], dtype=np.float64).flatten()


def metrics_block_for_y_pair(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    roc_pr_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.int64).flatten()
    tp, fp, fn, tn = confusion_matrix_2x2(y_true, y_pred)
    rep = classification_report_dict(y_true, y_pred)
    out: Dict[str, Any] = {
        "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "unsafe_rate": float(unsafe_rate(y_true, y_pred)),
    }
    for k in ("accuracy", "precision", "recall", "f1", "specificity", "fpr", "fnr"):
        if k in rep:
            out[k] = rep[k]
    if roc_pr_scores is not None:
        r = roc_pr_auc(y_true, np.asarray(roc_pr_scores, dtype=np.float64).flatten())
        out["roc_pr"] = r
    return out


def build_val_traj_summary(
    y_int: np.ndarray,
    e_np: np.ndarray,
    stats: List[dict],
    cls_thr: float,
    experiment_mode: str,
    y_source: str,
    h_meta: Optional[Dict[str, Any]] = None,
    per_sample: Optional[List[dict]] = None,
    win_y_int: Optional[np.ndarray] = None,
    win_e_np: Optional[np.ndarray] = None,
) -> tuple[dict, np.ndarray]:
    y_pred = (e_np <= cls_thr).astype(np.int64)
    base_roc = roc_pr_auc(y_int, -e_np)
    summary: Dict[str, Any] = {
        "experiment": "val_traj_cache",
        "mode": experiment_mode,
        "y_source": y_source,
        "n": int(len(y_int)),
        "cls_thr": float(cls_thr),
        "feasibility_rule": "E_max <= cls_thr",
        "roc_auc": float(base_roc["roc_auc"]),
        "pr_auc": float(base_roc["pr_auc"]),
        "metrics_traj": metrics_block_for_y_pair(y_int, y_pred, -e_np),
    }
    if win_y_int is not None and win_e_np is not None:
        win_pred = (win_e_np <= cls_thr).astype(np.int64)
        win_roc = roc_pr_auc(win_y_int, -win_e_np)
        summary["n_windows"] = int(len(win_y_int))
        summary["roc_auc_window"] = float(win_roc["roc_auc"])
        summary["pr_auc_window"] = float(win_roc["pr_auc"])
        summary["metrics_window"] = metrics_block_for_y_pair(win_y_int, win_pred, -win_e_np)
    if h_meta:
        summary["exp_windowing"] = h_meta
    summary["metrics"] = summary["metrics_traj"]
    return summary, y_pred


build_exp1_summary = build_val_traj_summary  # backward-compat alias


def load_threshold_from_checkpoint_path(checkpoint_path: str, rt: EBMRuntime, default_gamma: float) -> float:
    ck = torch.load(checkpoint_path, map_location=rt.device, weights_only=False)
    thr = get_optimal_threshold_from_checkpoint(ck)
    if thr is None:
        return float(default_gamma)
    return float(thr)


# ---------------------------------------------------------------------------
# trajectory/grasp/Q-list helpers
# ---------------------------------------------------------------------------

def gdata_from_grasps(grasps: dict, g: int) -> dict | None:
    if g in grasps:
        return grasps[g]
    s = str(g)
    if s in grasps:
        return grasps[s]
    return None


def trajectory_row_to_trajectory(tr: dict) -> Trajectory:
    rec = {
        "trajectory_id": tr.get("trajectory_id", "0"),
        "pos": tr["pos"],
        "rotmat": tr["rotmat"],
        "meta": dict(tr.get("meta", {})),
    }
    if "se2" in tr:
        rec["se2"] = tr["se2"]
    return record_to_trajectory(rec)


def mask_qlists(
    grasp_ids: Sequence[int],
    Qlists: dict,
    cand_per_t: List[Set[int]],
) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for gid in grasp_ids:
        g = int(gid)
        full = Qlists[g]
        masked = []
        for t in range(len(full)):
            if g in cand_per_t[t]:
                masked.append(np.asarray(full[t], dtype=np.float64))
            else:
                masked.append(np.zeros((0, 6), dtype=np.float64))
        out[int(g)] = masked
    return out


def full_candidates_per_pose(n_poses: int, grasp_ids: Sequence[int]) -> List[Set[int]]:
    gid_set = {int(g) for g in grasp_ids}
    return [set(gid_set) for _ in range(n_poses)]


def _nk_q_matrix(Q_arr: np.ndarray) -> int:
    Q_arr = np.asarray(Q_arr, dtype=np.float64)
    if Q_arr.size == 0:
        return 0
    if Q_arr.ndim == 1:
        return 1
    return int(Q_arr.shape[0])


def workload_from_candidates(
    Qlists: dict,
    cand_per_t: List[Set[int]],
) -> dict[str, Any]:
    n_poses = len(cand_per_t)
    n_pairs = 0
    q_rows = 0
    counts_per_pose: List[int] = []
    for t in range(n_poses):
        c = 0
        for g in cand_per_t[t]:
            g = int(g)
            nk = _nk_q_matrix(Qlists[g][t])
            n_pairs += 1
            q_rows += nk
            c += 1
        counts_per_pose.append(c)
    return {
        "n_ik_proxy": int(n_pairs),
        "q_workload_proxy": int(q_rows),
        "candidate_count_per_pose": counts_per_pose,
        "mean_candidate_per_pose": float(np.mean(counts_per_pose)) if counts_per_pose else 0.0,
    }


def run_dp_hard_for_trajectory(
    tr_row: dict,
    grasp_ids_ordered: Sequence[int],
    Qlists: dict[int, Any],
    cand_per_t: List[Set[int]],
    *,
    tau_joint: float,
    family_joints: tuple[int, ...],
) -> dict[str, Any]:
    cand_sets_for_mask = [{int(g) for g in s if int(g) in Qlists} for s in cand_per_t]
    t0 = time.perf_counter()
    Q_masked = mask_qlists(grasp_ids_ordered, Qlists, cand_sets_for_mask)
    gid_list_sorted = sorted(int(g) for g in grasp_ids_ordered)
    dp_out = solve_global_grasp_family_dp(
        Q_masked,
        gid_list_sorted,
        tau_joint=float(tau_joint),
        family_joints=family_joints,
    )
    t_dp = float(time.perf_counter() - t0)
    reachable = bool(dp_out.get("reachable"))
    gs = dp_out.get("grasp_seq")
    wl = workload_from_candidates(Qlists, cand_sets_for_mask)
    tr_for_check = {"trajectory_id": tr_row.get("trajectory_id"), "grasps": deepcopy(tr_row.get("grasps") or {})}
    th0 = time.perf_counter()
    hard = check_sequence_from_cached_branches(
        tr_for_check,
        np.asarray(gs if gs is not None else [], dtype=np.int64),
        family_joints=family_joints,
        tau_joint=tau_joint,
    )
    t_hc = float(time.perf_counter() - th0)
    return {
        "reachable": reachable,
        "dp_out": dp_out,
        "grasp_seq": gs,
        "hard_check": hard,
        "candidate_sets_for_dp": cand_sets_for_mask,
        "workload": wl,
        "time_dp_seconds": float(t_dp),
        "time_hard_seconds": float(t_hc),
    }


def build_qlists_union(tr_row: dict, pool: Set[int]) -> tuple[dict[int, Any], List[int]]:
    grasps_blob = tr_row.get("grasps") or {}
    Qlists: dict[int, Any] = {}
    for gid in sorted(pool):
        gd = gdata_from_grasps(grasps_blob, int(gid))
        if gd is not None and "Q" in gd:
            Qlists[int(gid)] = gd["Q"]
    grasp_ids_sorted = sorted(Qlists.keys())
    return Qlists, grasp_ids_sorted


# ---------------------------------------------------------------------------
# Geometry / SE(2) / trajectory helpers
# ---------------------------------------------------------------------------

def wrap_pi_torch(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + math.pi, 2.0 * math.pi) - math.pi


def rotmat_z_batched(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta)
    s = torch.sin(theta)
    z = theta.new_zeros(theta.shape + (3, 3))
    z[..., 0, 0] = c
    z[..., 0, 1] = -s
    z[..., 1, 0] = s
    z[..., 1, 1] = c
    z[..., 2, 2] = 1.0
    return z


def real_pose_seq_from_se2_torch(
    se2: torch.Tensor,
    pos0: torch.Tensor,
    rot0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    se2 = se2.reshape(-1, 3)
    th_ref = se2[0, 2]
    dx = se2[:, 0] - se2[0, 0]
    dy = se2[:, 1] - se2[0, 1]
    dth = wrap_pi_torch(se2[:, 2] - th_ref)
    pos = torch.stack(
        [pos0[0] + dx, pos0[1] + dy, torch.full_like(dx, float(pos0[2]))],
        dim=-1,
    )
    Rz = rotmat_z_batched(dth)
    rot = torch.matmul(Rz, rot0.unsqueeze(0))
    return pos.to(dtype=torch.float32), rot.to(dtype=torch.float32)


def se2_segment_deltas(se2: torch.Tensor) -> torch.Tensor:
    se2 = se2.reshape(-1, 3)
    dxy = se2[1:, :2] - se2[:-1, :2]
    dt = wrap_pi_torch(se2[1:, 2] - se2[:-1, 2])
    return torch.cat([dxy, dt.unsqueeze(-1)], dim=-1)


def geom_smooth_and_len_torch(se2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    eps = se2_segment_deltas(se2)
    if eps.shape[0] < 2:
        return eps.sum() * 0.0, eps.sum() * 0.0
    dv = eps[1:] - eps[:-1]
    j_smooth = (dv ** 2).sum()
    j_len = (eps ** 2).sum()
    return j_smooth, j_len


def window_pairs_from_trajectory(tau: Trajectory, H: int, phase_setting: str) -> list[tuple[int, int]]:
    wins = build_multiphase_windows(tau, int(H), str(phase_setting))
    return [(int(w.start_idx), int(w.end_idx)) for w in wins]


def se2_geom_numpy_from_pos_rot(pos: np.ndarray, rotmat: np.ndarray) -> np.ndarray:
    x = pos[:, 0]
    y = pos[:, 1]
    theta = np.arctan2(rotmat[:, 1, 0], rotmat[:, 0, 0]).astype(np.float64)
    return np.stack([x, y, theta], axis=-1)


def traj_cache_row_to_syn_row(
    tid: Any,
    pos: np.ndarray,
    rot: np.ndarray,
    grasp_q_map: dict[int, list[np.ndarray]],
) -> dict[str, Any]:
    out_grasps = {str(int(g)): {"Q": ql} for g, ql in grasp_q_map.items()}
    return {
        "trajectory_id": tid,
        "pos": np.asarray(pos, dtype=np.float64),
        "rotmat": np.asarray(rot, dtype=np.float64),
        "grasps": out_grasps,
    }


def recompute_qlists_wrs_timed(
    robot: Any,
    obj: Any,
    grasp_collection: Any,
    pos: np.ndarray,
    rot: np.ndarray,
    grasp_indices: Iterable[int],
) -> tuple[dict[int, list[np.ndarray]], float]:
    from experiment.trajectory_cache.builder import _collect_Q_all_poses
    pos = np.asarray(pos, dtype=np.float64)
    rot = np.asarray(rot, dtype=np.float64)
    gc = grasp_collection
    qm: dict[int, list[np.ndarray]] = {}
    t0 = time.perf_counter()
    for gid in grasp_indices:
        g = gc[int(gid)]
        qm[int(gid)] = _collect_Q_all_poses(robot, g, pos, rot, obj)
    return qm, float(time.perf_counter() - t0)


def soft_cost_numpy_full(
    tau: Trajectory,
    rt: EBMRuntime | None,
    grasp_seq_np: np.ndarray | None,
    *,
    H: int,
    phase_setting: str,
    pool: Iterable[int],
    lambda_E: float,
    lambda_smooth: float,
    lambda_len: float,
) -> tuple[float, float, float, float]:
    from experiment.lib.trajectory.se2_utils import wrap_pi as wrap_np
    se2_np = np.asarray(tau.se2, dtype=np.float64)
    eps_li = []
    for t in range(len(se2_np) - 1):
        p0, p1 = se2_np[t], se2_np[t + 1]
        ee = np.array(
            [p1[0] - p0[0], p1[1] - p0[1], wrap_np(p1[2] - p0[2])],
            dtype=np.float64,
        )
        eps_li.append(ee)
    eps_np = np.stack(eps_li, axis=0) if eps_li else np.zeros((0, 3))
    j_len = float(np.sum(eps_np ** 2))
    j_smooth = 0.0
    if eps_np.shape[0] >= 2:
        dv = eps_np[1:] - eps_np[:-1]
        j_smooth = float(np.sum(dv ** 2))
    sum_e = 0.0
    gs = grasp_seq_np
    ws = build_multiphase_windows(tau, int(H), str(phase_setting))
    pool_l = list({int(g) for g in pool})
    gid0 = int(pool_l[0]) if pool_l else None
    if rt is not None and ws and gs is not None and getattr(gs, "size", 0) > 0:
        for w in ws:
            feats = rt.energies_for_object_grasps(
                tau.pos[w.start_idx], tau.rotmat[w.start_idx],
                w.epsilon.astype(np.float32), [int(gs[int(w.start_idx)])],
            )
            sum_e += float(feats[0])
    elif rt is not None and ws and gid0 is not None:
        for w in ws:
            feats = rt.energies_for_object_grasps(
                tau.pos[w.start_idx], tau.rotmat[w.start_idx],
                w.epsilon.astype(np.float32), [gid0],
            )
            sum_e += float(feats[0])
    j_soft = float(lambda_E * sum_e + lambda_smooth * j_smooth + lambda_len * j_len)
    return float(sum_e), j_smooth, j_len, j_soft


def numpy_traj_row_from_se2(tid: str, se2: np.ndarray, tau0: Trajectory) -> tuple[np.ndarray, np.ndarray]:
    from experiment.lib.trajectory.se2_utils import real_pose_seq_from_se2
    pos, rot = real_pose_seq_from_se2(np.asarray(se2), tau0.pos[0].copy(), tau0.rotmat[0].copy())
    return np.asarray(pos, dtype=np.float64), np.asarray(rot, dtype=np.float64)


def traj_from_arrays(tid: str, pos: np.ndarray, rotmat: np.ndarray, meta_extra: dict | None = None) -> Trajectory:
    from experiment.lib.io.exp1_precomputed import record_to_trajectory as _rtt
    rec = {
        "trajectory_id": str(tid),
        "pos": pos,
        "rotmat": rotmat,
        "meta": dict(meta_extra or {}),
    }
    return _rtt(rec)


def deviation_from_se2(se2_a: Any, se2_b: Any) -> float:
    """D_dev = ||se2_a - se2_b||^2."""
    a = np.asarray(se2_a, dtype=np.float64)
    b = np.asarray(se2_b, dtype=np.float64)
    return float(np.sum((a - b) ** 2))
