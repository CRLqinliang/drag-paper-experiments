"""Self-contained, real-data-tested single-trajectory implementation of the
FULL j_shgdp_v1 pipeline (paper Algorithm 1): fit + resample -> verify tau^0
-> Langevin proposal search -> HG-DP on top-K -> lexicographic selection.

This is the reference pattern that ``bo_common.py``/``repair_common.py``/
``consistency.py``/``core_exp.py`` should be migrated to call into (see
``experiment/protocol_v2/README.md``, migration item 1). It is deliberately
NOT wired into those files -- this module runs standalone and has been
validated end-to-end against a live WRS robot on real cached trajectories,
without touching the legacy production code paths.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from experiment.hard_check.branch_dp import (
    _valid_q,
    family_indexed_Q,
    joint_linf_dist_periodic,
)
from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
from experiment.protocol_v2.bspline import (
    DBSReference,
    ResampledProposal,
    build_dbs_reference,
    evaluate_bspline_torch,
    fit_initial_spline,
    j_dev,
    resample_once,
)
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.hgdp import (
    HgdpResult,
    hgdp_verify,
    template_universe_log_count,
)
from experiment.protocol_v2.hgdp_from_qlists import QlistHgdpInputs, build_hgdp_inputs_from_qlists
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2 import transition_prior
from experiment.protocol_v2.proposal import (
    ComponentScales,
    LocalCostFn,
    ProposalResult,
    ProposalWeights,
    adam_search,
    compute_j_pr,
    langevin_search,
)
from experiment.protocol_v2.selection import (
    Candidate,
    SelectionResult,
    SelectionScales,
    select,
)

# Bumped for the prior-weighted all-path score (paper/new_method.md):
# J_shgdp/J_esdp now measure a template-normalized path PRIOR's supported
# mass (lambda_rg/lambda_sw) rather than a mu-weighted path COUNT normalized
# by |T_L| = U**L. Old ``j_shgdp_v6_ic_pareto`` (and earlier) *_best.json /
# calibration files / TaskContext caches must not be silently reused -- the
# score_kind changed, not just a numeric constant.
PROTOCOL_VERSION = "j_shgdp_prior_v8_analytic_branches"
SCORE_KIND = "prior"
TASK_CONTEXT_CACHE_VERSION = 3

# Exact-byte pose Q-list LRU. Disabled by default until WRS side-effect
# equivalence is confirmed for a given host (see plan gate-ik-cache).
USE_POSE_QLIST_CACHE = False
_POSE_QLIST_CACHE_MAX = 4096
_pose_qlist_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()

VerificationMode = Literal["fast_binary", "full_diagnostic"]


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return float("nan")


def _log_timing(label: str, elapsed_s: float, **extra: Any) -> None:
    extras = " ".join(f"{k}={v}" for k, v in extra.items())
    print(
        f"[repair_v2:timing] {label} {elapsed_s:.3f}s rss={_rss_mb():.0f}MB"
        + (f" {extras}" if extras else ""),
        flush=True,
    )


@dataclass(frozen=True)
class RepairConfig:
    weights: ProposalWeights
    S: int = 8
    K: int = 3
    opt_steps: int = 5
    lr: float = 0.02
    noise_std: float = 0.02
    n_ctrl: int = 8
    degree: int = 3
    resample_kwargs: dict = field(default_factory=lambda: dict(
        target_step_xy=0.01, target_step_theta=0.05, min_waypoints=20, max_waypoints=300,
    ))
    mu_rg: float = 1.0
    mu_sw: float = 1.0
    t_h: float = 0.5
    # -- prior-weighted all-path score additions (paper/new_method.md).
    # ``mu_rg``/``mu_sw`` above are now used ONLY for the minimum-release
    # representative path (Viterbi) diagnostic; ``lambda_rg``/``lambda_sw``
    # are the release-count PRIOR rate that drives J_shgdp/J_esdp. Default
    # (0.5, 0.5) is the paper's symmetric Lambda=1 baseline.
    lambda_rg: float = transition_prior.DEFAULT_LAMBDA_RG
    lambda_sw: float = transition_prior.DEFAULT_LAMBDA_SW
    tau_joint: float = 0.3
    family_joints: tuple[int, ...] = (0, 2, 4)
    b_pre: float = 0.05
    optimizer: str = "langevin"  # "langevin" | "adam"
    # -- j_shgdp_v2_normalized additions (plan Sec. 2/3); every default is a
    # no-op so any existing caller (repair_common.py, exp1_v2.py, the
    # ablation/counterfactual CLIs, ...) that only sets the fields above is
    # completely unaffected.
    scales: ComponentScales | None = None
    r_theta: float = 1.0
    grad_clip_norm: float | None = None
    noise_anneal_final_frac: float = 1.0
    apply_fp_projection: bool = False
    record_diagnostics: bool = False
    opt_scale_xy: float = 0.05
    opt_scale_theta: float = 0.3
    init_perturb_std: float = 0.1
    init_corr_length: float = 0.0
    # When False, skip top-K HG-DP verification (Stage-1 surrogate BO).
    # Selection then ranks proposals by surrogate proxies only.
    verify_topk: bool = True
    # Soft weight on J_cmp inside the FC verified score Q_FC.
    gamma_cmp: float = 0.1
    # Frozen scales for IC weight-consistent verified selection.
    selection_scales: SelectionScales | None = None
    # Offset added to per-chain Langevin seeds (paired ablation seeds).
    seed_offset: int = 0
    # Optional per-control free mask for cut-guided local restart.  When set,
    # only True entries (excluding endpoints) are optimized; default None keeps
    # the standard all-interior free mask.
    free_ctrl_mask: np.ndarray | None = None
    # Optional waypoint-layer mask for cut-conditioned bottleneck ``J_cut``.
    # When set, ``J_btl`` soft-max is restricted to True layers.
    # Prefer ``btl_s_window`` when waypoint counts vary under arc-length resample.
    btl_layer_mask: np.ndarray | None = None
    # Inclusive spline-parameter window for ``J_cut`` (preferred over layer mask).
    btl_s_window: tuple[float, float] | None = None


@dataclass
class RepairOutput:
    initial_result: HgdpResult
    initial_hard_pass: bool
    case: str
    proposal_results: list[ProposalResult]
    topk_results: list[HgdpResult]
    topk_dev: list[float]
    selection: SelectionResult
    initial_se2: np.ndarray
    selected_se2: np.ndarray | None = None


def _action_matrix_fn(mode_index: ModeIndex):
    def fn(mu_rg, mu_sw):
        return action_matrix(mode_index, mu_rg, mu_sw, dtype=torch.float64)
    return fn


def _pose_cache_key(grasp_id: int, pos: np.ndarray, rot: np.ndarray) -> tuple:
    """Exact float64-byte key -- no quantization (result-preserving)."""
    p = np.ascontiguousarray(np.asarray(pos, dtype=np.float64))
    r = np.ascontiguousarray(np.asarray(rot, dtype=np.float64))
    return (int(grasp_id), p.tobytes(), r.tobytes())


def _collect_q_at_pose(
    robot,
    obj_cmodel,
    grasp,
    grasp_id: int,
    pos: np.ndarray,
    rot: np.ndarray,
) -> np.ndarray:
    """Enumerate one pose, honoring the exact-pose LRU when enabled."""
    key = _pose_cache_key(int(grasp_id), pos, rot)
    if USE_POSE_QLIST_CACHE:
        cached = _pose_qlist_cache.get(key)
        if cached is not None:
            _pose_qlist_cache.move_to_end(key)
            return cached.copy()
    obj_cmodel.pos = np.asarray(pos, dtype=np.float64).copy()
    obj_cmodel.rotmat = np.asarray(rot, dtype=np.float64).copy()
    from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose
    q = np.asarray(
        collect_branches_at_pose(robot, grasp, pos, rot, obj_cmodel),
        dtype=np.float64,
    )
    if USE_POSE_QLIST_CACHE:
        _pose_qlist_cache[key] = q
        _pose_qlist_cache.move_to_end(key)
        while len(_pose_qlist_cache) > _POSE_QLIST_CACHE_MAX:
            _pose_qlist_cache.popitem(last=False)
    return q.copy()


def _collect_qlists(robot, obj_cmodel, grasp_by_id: dict, grasp_ids: list[int], pos: np.ndarray, rot: np.ndarray) -> dict:
    """Live WRS IK enumeration at every waypoint for every grasp -- the
    same call the legacy pipeline uses to build ``trajectory['grasps']``
    (``data_collection.feasiblegrasp4drag_family_aware.collect_branches_at_pose``,
    reused here via ``experiment.pipelines.core.shared.recompute_qlists_wrs_timed``'s
    inner helper).
    """
    from experiment.trajectory_cache.builder import _collect_Q_all_poses
    out = {}
    pos = np.asarray(pos, dtype=np.float64)
    rot = np.asarray(rot, dtype=np.float64)
    for gid in grasp_ids:
        grasp = grasp_by_id[int(gid)]
        if not USE_POSE_QLIST_CACHE:
            out[int(gid)] = {"Q": _collect_Q_all_poses(robot, grasp, pos, rot, obj_cmodel)}
            continue
        q_list: list[np.ndarray] = []
        for k in range(int(pos.shape[0])):
            key = _pose_cache_key(int(gid), pos[k], rot[k])
            cached = _pose_qlist_cache.get(key)
            if cached is not None:
                _pose_qlist_cache.move_to_end(key)
                q_list.append(cached.copy())
                continue
            # Fall back to one-pose enumeration for a cache miss.
            obj_cmodel.pos = pos[k].copy()
            obj_cmodel.rotmat = rot[k].copy()
            from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose
            q = collect_branches_at_pose(robot, grasp, pos[k], rot[k], obj_cmodel).astype(np.float64)
            _pose_qlist_cache[key] = q
            _pose_qlist_cache.move_to_end(key)
            while len(_pose_qlist_cache) > _POSE_QLIST_CACHE_MAX:
                _pose_qlist_cache.popitem(last=False)
            q_list.append(q.copy())
        out[int(gid)] = {"Q": q_list}
    return out


def _infeasible_hgdp_result(
    *,
    n_waypoints: int,
    n_modes: int,
    reason: str,
) -> HgdpResult:
    """Construct the binary-check failure result without running full HG-DP."""
    return HgdpResult(
        hard_pass=False,
        log_s_h=float("-inf"),
        log_t_l=template_universe_log_count(int(n_waypoints) - 1, int(n_modes)),
        j_shgdp=float("inf"),
        n_rg_bar=None,
        n_sw_bar=None,
        best_path=None,
        n_rg_star=None,
        n_sw_star=None,
        log_n_paths_by_k=None,
        log_n_paths_total=None,
        failure_reason=str(reason),
    )


def _cached_drag_valid_segment(
    family_q_current: list[np.ndarray],
    family_q_next: list[np.ndarray],
    *,
    tau_joint: float,
) -> np.ndarray:
    """Build one cached-R1 drag row for the fast binary checker."""
    if len(family_q_current) != len(family_q_next):
        raise ValueError("family_q_current/family_q_next length mismatch")
    drag_row = np.zeros(len(family_q_current) * 8, dtype=bool)
    for ki, (row_l, row_next) in enumerate(zip(family_q_current, family_q_next)):
        for m in range(8):
            if not (_valid_q(row_l[m]) and _valid_q(row_next[m])):
                continue
            if joint_linf_dist_periodic(row_l[m], row_next[m]) <= float(tau_joint):
                drag_row[ki * 8 + m] = True
    return drag_row


def verify_se2_fast_binary(
    robot,
    obj_cmodel,
    grasp_by_id: dict,
    grasp_ids: list[int],
    se2: np.ndarray,
    pos0: torch.Tensor,
    rot0: torch.Tensor,
    mode_index: ModeIndex,
    cfg: RepairConfig,
    drag_edge_mode: str = "seeded_live",
) -> HgdpResult:
    """Early-exit hard-pass check; compute the exact HG-DP score on success.

    Q-lists are generated waypoint-first.  The check returns immediately when
    a waypoint has no valid mode or when the hard-reachable frontier becomes
    empty on a drag segment.  A trajectory that reaches the final waypoint is
    passed to :func:`hgdp_verify`, so successful results retain the exact
    ``J_shgdp``/path statistics used by selection.

    This mode deliberately does *not* produce full-trajectory broken-region
    anatomy.  Call :func:`verify_se2_with_inputs` for that diagnostic contract.
    """
    se2 = np.asarray(se2, dtype=np.float64)
    n_pos = int(se2.shape[0])
    if n_pos < 2:
        raise ValueError("HG-DP verification requires at least two waypoints")
    if mode_index.num_grasps != len(grasp_ids) or mode_index.num_families != 8:
        raise ValueError("mode_index must match grasp_ids with 8 IK families")

    se2_t = torch.as_tensor(se2, dtype=torch.float32)
    pos_seq, rot_seq = real_pose_seq_from_se2_torch(se2_t, pos0, rot0)
    pos_np = pos_seq.detach().cpu().numpy().astype(np.float64)
    rot_np = rot_seq.detach().cpu().numpy().astype(np.float64)

    U = int(mode_index.num_modes)
    valid = np.zeros((n_pos, U), dtype=bool)
    drag_rows: list[np.ndarray] = []
    previous_family_q: list[np.ndarray] | None = None
    reachable: np.ndarray | None = None
    t_q = 0.0
    t_drag = 0.0

    for l in range(n_pos):
        layer_family_q: list[np.ndarray] = []
        q_start = time.perf_counter()
        for ki, gid in enumerate(grasp_ids):
            grasp = grasp_by_id[int(gid)]
            q = _collect_q_at_pose(
                robot, obj_cmodel, grasp, int(gid), pos_np[l], rot_np[l],
            )
            family_q = family_indexed_Q(q, cfg.family_joints)
            layer_family_q.append(family_q)
            for m in range(8):
                if _valid_q(family_q[m]):
                    valid[l, mode_index.mode_of(ki, m)] = True
        t_q += time.perf_counter() - q_start

        if not bool(valid[l].any()):
            reason = f"empty_valid_at_layer:{l}"
            _log_timing(
                "verify_fast_binary", t_q + t_drag,
                qlists_s=f"{t_q:.3f}", drag_s=f"{t_drag:.3f}",
                processed_pos=l + 1, n_pos=n_pos, early=reason,
            )
            return _infeasible_hgdp_result(
                n_waypoints=n_pos, n_modes=U, reason=reason,
            )

        if l == 0:
            reachable = valid[0].copy()
            previous_family_q = layer_family_q
            continue

        drag_start = time.perf_counter()
        if drag_edge_mode == "seeded_live":
            from experiment.protocol_v2.hgdp_seeded_continuation import (
                build_drag_valid_seeded_segment,
            )
            drag_row = build_drag_valid_seeded_segment(
                robot, obj_cmodel, grasp_by_id, grasp_ids,
                pos_np[l], rot_np[l], previous_family_q, layer_family_q,
                family_joints=cfg.family_joints,
                tau_joint=cfg.tau_joint,
                epsilon_q=0.05,
            )
        elif drag_edge_mode == "cached_r1":
            drag_row = _cached_drag_valid_segment(
                previous_family_q, layer_family_q, tau_joint=cfg.tau_joint,
            )
        else:
            raise ValueError(f"unknown drag_edge_mode: {drag_edge_mode!r}")
        t_drag += time.perf_counter() - drag_start
        drag_rows.append(drag_row)

        # Layer 0 has no release.  At every later source layer, any currently
        # reachable mode may release/switch to any valid mode (all action
        # costs are finite), before taking the mode-preserving drag edge.
        source = reachable if l == 1 else valid[l - 1]
        reachable = source & valid[l] & drag_row
        if not bool(reachable.any()):
            reason = f"unreachable_after_segment:{l - 1}"
            _log_timing(
                "verify_fast_binary", t_q + t_drag,
                qlists_s=f"{t_q:.3f}", drag_s=f"{t_drag:.3f}",
                processed_pos=l + 1, n_pos=n_pos, early=reason,
            )
            return _infeasible_hgdp_result(
                n_waypoints=n_pos, n_modes=U, reason=reason,
            )
        previous_family_q = layer_family_q

    inputs = QlistHgdpInputs(
        mode_index=mode_index,
        valid=torch.as_tensor(valid),
        drag_valid=torch.as_tensor(np.stack(drag_rows, axis=0)),
    )
    _log_timing(
        "verify_fast_binary", t_q + t_drag,
        qlists_s=f"{t_q:.3f}", drag_s=f"{t_drag:.3f}",
        processed_pos=n_pos, n_pos=n_pos, early="none",
    )
    return hgdp_verify(
        inputs.valid, inputs.drag_valid, mode_index, _action_matrix_fn(mode_index),
        mu_rg=cfg.mu_rg, mu_sw=cfg.mu_sw, t_h=cfg.t_h,
        lambda_rg=cfg.lambda_rg, lambda_sw=cfg.lambda_sw,
    )


def _build_hgdp_inputs_for_se2(
    robot, obj_cmodel, grasp_by_id: dict, grasp_ids: list[int],
    se2: np.ndarray, pos0: torch.Tensor, rot0: torch.Tensor,
    mode_index: ModeIndex, cfg: RepairConfig,
    drag_edge_mode: str = "seeded_live",
):
    """Collect Q-lists and build HG-DP ``valid``/``drag_valid`` tensors for one trajectory."""
    se2_t = torch.as_tensor(se2, dtype=torch.float32)
    pos_seq, rot_seq = real_pose_seq_from_se2_torch(se2_t, pos0, rot0)
    pos_np = pos_seq.detach().cpu().numpy().astype(np.float64)
    rot_np = rot_seq.detach().cpu().numpy().astype(np.float64)

    t0 = time.perf_counter()
    grasps_dict = _collect_qlists(robot, obj_cmodel, grasp_by_id, grasp_ids, pos_np, rot_np)
    t_q = time.perf_counter() - t0
    live_ctx = {
        "robot": robot, "obj_cmodel": obj_cmodel, "grasp_by_id": grasp_by_id,
        "pos": pos_np, "rotmat": rot_np,
    }
    t1 = time.perf_counter()
    inputs = build_hgdp_inputs_from_qlists(
        grasps_dict, grasp_ids, se2.shape[0],
        family_joints=cfg.family_joints, tau_joint=cfg.tau_joint,
        drag_edge_mode=drag_edge_mode, live_ctx=live_ctx, epsilon_q=0.05,
    )
    t_drag = time.perf_counter() - t1
    _log_timing(
        "verify_qlists_drag", t_q + t_drag,
        qlists_s=f"{t_q:.3f}", drag_s=f"{t_drag:.3f}", n_pos=se2.shape[0],
        n_grasps=len(grasp_ids), mode=drag_edge_mode,
    )
    return inputs


def verify_se2_with_inputs(
    robot, obj_cmodel, grasp_by_id: dict, grasp_ids: list[int],
    se2: np.ndarray, pos0: torch.Tensor, rot0: torch.Tensor,
    mode_index: ModeIndex, cfg: RepairConfig,
    drag_edge_mode: str = "seeded_live",
) -> tuple[HgdpResult, QlistHgdpInputs]:
    """Run HG-DP on one trajectory and return both the score and input masks."""
    inputs = _build_hgdp_inputs_for_se2(
        robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0,
        mode_index, cfg, drag_edge_mode=drag_edge_mode,
    )
    hres = hgdp_verify(
        inputs.valid, inputs.drag_valid, mode_index, _action_matrix_fn(mode_index),
        mu_rg=cfg.mu_rg, mu_sw=cfg.mu_sw, t_h=cfg.t_h,
        lambda_rg=cfg.lambda_rg, lambda_sw=cfg.lambda_sw,
    )
    return hres, inputs


def _verify_se2(
    robot, obj_cmodel, grasp_by_id: dict, grasp_ids: list[int],
    se2: np.ndarray, pos0: torch.Tensor, rot0: torch.Tensor,
    mode_index: ModeIndex, cfg: RepairConfig,
    drag_edge_mode: str = "seeded_live",
    check_mode: VerificationMode = "full_diagnostic",
) -> HgdpResult:
    if check_mode == "fast_binary":
        return verify_se2_fast_binary(
            robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0,
            mode_index, cfg, drag_edge_mode=drag_edge_mode,
        )
    if check_mode != "full_diagnostic":
        raise ValueError(f"unknown check_mode: {check_mode!r}")
    hres, _ = verify_se2_with_inputs(
        robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0,
        mode_index, cfg, drag_edge_mode=drag_edge_mode,
    )
    return hres


@dataclass
class TaskContext:
    """Everything about one calibration/test task that does NOT depend on
    the trial's ``ProposalWeights``/``noise_std`` -- the initial spline fit,
    its resample, its HG-DP verification, and the local-cost closure all
    only depend on the task's own (grasp_by_id, grasp_ids, initial_se2,
    pos0, rot0) plus the FIXED structural ``RepairConfig`` fields (n_ctrl,
    degree, resample_kwargs, mu_rg, mu_sw, t_h, lambda_rg, lambda_sw,
    tau_joint, family_joints).

    Precomputing this once per task (``precompute_task_context``) and
    passing it into ``repair_trajectory_v2`` for every BO trial avoids
    redundantly refitting/reverifying ``tau^0`` (an extra live HG-DP call)
    on every single trial x task combination (plan Sec. 4: "Cache each
    task's fitted tau0, initial HG-DP result, and normalization data so
    they are not recomputed in every trial").
    """

    task_id: str
    mode_index: ModeIndex
    action_matrix: torch.Tensor
    ctrl0: torch.Tensor
    resampled0: ResampledProposal
    initial_result: HgdpResult
    initial_hard_pass: bool
    local_cost_fn: LocalCostFn
    interior_mask: np.ndarray
    dbs_ref: DBSReference | None = None


def structural_config_fingerprint(
    cfg: RepairConfig,
    *,
    cache_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
) -> str:
    """Hash of TaskContext-structural fields plus cache/checkpoint fingerprints.

    Weights / noise / opt_steps are intentionally excluded -- they vary per
    trial and must not invalidate the numeric TaskContext cache.
    """
    def _file_fp(p: str | Path | None) -> str | None:
        if p is None:
            return None
        path = Path(p)
        try:
            st = path.stat()
        except OSError:
            return f"missing:{path.as_posix()}"
        return f"{path.resolve().as_posix()}:{st.st_size}:{st.st_mtime_ns}"

    payload = {
        "protocol": PROTOCOL_VERSION,
        "cache_version": TASK_CONTEXT_CACHE_VERSION,
        "n_ctrl": cfg.n_ctrl,
        "degree": cfg.degree,
        "resample_kwargs": cfg.resample_kwargs,
        "mu_rg": cfg.mu_rg,
        "mu_sw": cfg.mu_sw,
        "t_h": cfg.t_h,
        "lambda_rg": cfg.lambda_rg,
        "lambda_sw": cfg.lambda_sw,
        "tau_joint": cfg.tau_joint,
        "family_joints": list(cfg.family_joints),
        "b_pre": cfg.b_pre,
        "r_theta": cfg.r_theta,
        "trajectory_cache": _file_fp(cache_path),
        "checkpoint": _file_fp(checkpoint_path),
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def shared_context_cache_dir(out_dir: Path, case: str) -> Path:
    split = "feasible" if case.startswith("feasible") else "infeasible"
    return Path(out_dir).resolve().parent / "_shared_contexts" / split


def _hgdp_result_to_dict(res: HgdpResult) -> dict:
    return {
        "hard_pass": bool(res.hard_pass),
        "log_s_h": float(res.log_s_h),
        "log_t_l": float(res.log_t_l),
        "j_shgdp": float(res.j_shgdp),
        "n_rg_bar": None if res.n_rg_bar is None else float(res.n_rg_bar),
        "n_sw_bar": None if res.n_sw_bar is None else float(res.n_sw_bar),
        "best_path": None if res.best_path is None else list(res.best_path),
        "n_rg_star": res.n_rg_star,
        "n_sw_star": res.n_sw_star,
        "log_n_paths_by_k": None if res.log_n_paths_by_k is None else list(res.log_n_paths_by_k),
        "log_n_paths_total": None if res.log_n_paths_total is None else float(res.log_n_paths_total),
        "log_s_h_by_k": None if res.log_s_h_by_k is None else list(res.log_s_h_by_k),
        "failure_reason": res.failure_reason,
        "score_kind": SCORE_KIND,
        "lambda_rg": float(res.lambda_rg),
        "lambda_sw": float(res.lambda_sw),
    }


def _hgdp_result_from_dict(d: dict) -> HgdpResult:
    return HgdpResult(
        hard_pass=bool(d["hard_pass"]),
        log_s_h=float(d["log_s_h"]),
        log_t_l=float(d["log_t_l"]),
        j_shgdp=float(d["j_shgdp"]),
        n_rg_bar=None if d["n_rg_bar"] is None else float(d["n_rg_bar"]),
        n_sw_bar=None if d["n_sw_bar"] is None else float(d["n_sw_bar"]),
        best_path=None if d["best_path"] is None else list(d["best_path"]),
        n_rg_star=d.get("n_rg_star"),
        n_sw_star=d.get("n_sw_star"),
        log_n_paths_by_k=None if d.get("log_n_paths_by_k") is None else tuple(d["log_n_paths_by_k"]),
        log_n_paths_total=None if d.get("log_n_paths_total") is None else float(d["log_n_paths_total"]),
        log_s_h_by_k=None if d.get("log_s_h_by_k") is None else tuple(d["log_s_h_by_k"]),
        failure_reason=d.get("failure_reason"),
        lambda_rg=float(d.get("lambda_rg") or 0.0),
        lambda_sw=float(d.get("lambda_sw") or 0.0),
    )


def save_task_context_numeric(path: Path, ctx: TaskContext, fingerprint: str) -> None:
    """Persist numeric TaskContext artifacts (not local_cost_fn / WRS handles)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_version": TASK_CONTEXT_CACHE_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": fingerprint,
        "task_id": ctx.task_id,
        "num_grasps": ctx.mode_index.num_grasps,
        "num_families": ctx.mode_index.num_families,
        "action_matrix": ctx.action_matrix.detach().cpu(),
        "ctrl0": ctx.ctrl0.detach().cpu(),
        "resampled0_se2": np.asarray(ctx.resampled0.se2, dtype=np.float64),
        "resampled0_s": np.asarray(ctx.resampled0.s_values, dtype=np.float64),
        "initial_result": _hgdp_result_to_dict(ctx.initial_result),
        "initial_hard_pass": bool(ctx.initial_hard_pass),
        "interior_mask": np.asarray(ctx.interior_mask, dtype=bool),
        "dbs_ref": None if ctx.dbs_ref is None else {
            "s": np.asarray(ctx.dbs_ref.s, dtype=np.float64),
            "basis_np": np.asarray(ctx.dbs_ref.basis_np, dtype=np.float64),
            "p0": ctx.dbs_ref.p0.detach().cpu(),
            "w": ctx.dbs_ref.w.detach().cpu(),
            "ell0": ctx.dbs_ref.ell0.detach().cpu(),
            "r_theta": float(ctx.dbs_ref.r_theta),
            "degree": int(ctx.dbs_ref.degree),
            "n_quad": int(ctx.dbs_ref.n_quad),
        },
    }
    torch.save(payload, path)


def load_task_context_numeric(
    path: Path,
    *,
    fingerprint: str,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    grasp_ids: list[int],
    pos0: torch.Tensor,
    rot0: torch.Tensor,
    h_e: float,
    t_e: float,
) -> TaskContext | None:
    """Load numeric artifacts and rebuild ``local_cost_fn`` for the live runtime."""
    if not path.exists():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[repair_v2] context cache load failed ({path}): {exc}", flush=True)
        return None
    if (
        payload.get("cache_version") != TASK_CONTEXT_CACHE_VERSION
        or payload.get("protocol_version") != PROTOCOL_VERSION
        or payload.get("fingerprint") != fingerprint
    ):
        return None
    dbs_blob = payload.get("dbs_ref")
    dbs_ref = None
    if dbs_blob is not None:
        dbs_ref = DBSReference(
            s=np.asarray(dbs_blob["s"], dtype=np.float64),
            basis_np=np.asarray(dbs_blob["basis_np"], dtype=np.float64),
            p0=torch.as_tensor(dbs_blob["p0"], dtype=torch.float64),
            w=torch.as_tensor(dbs_blob["w"], dtype=torch.float64),
            ell0=torch.as_tensor(dbs_blob["ell0"], dtype=torch.float64),
            r_theta=float(dbs_blob["r_theta"]),
            degree=int(dbs_blob["degree"]),
            n_quad=int(dbs_blob["n_quad"]),
        )
    local_cost_fn = make_local_cost_fn(fa_rt, grasp_feat_cpu, grasp_ids, pos0, rot0, h_e, t_e)
    return TaskContext(
        task_id=str(payload["task_id"]),
        mode_index=ModeIndex(
            num_grasps=int(payload["num_grasps"]),
            num_families=int(payload["num_families"]),
        ),
        action_matrix=torch.as_tensor(payload["action_matrix"], dtype=torch.float64),
        ctrl0=torch.as_tensor(payload["ctrl0"], dtype=torch.float64),
        resampled0=ResampledProposal(
            se2=np.asarray(payload["resampled0_se2"], dtype=np.float64),
            s_values=np.asarray(payload["resampled0_s"], dtype=np.float64),
        ),
        initial_result=_hgdp_result_from_dict(payload["initial_result"]),
        initial_hard_pass=bool(payload["initial_hard_pass"]),
        local_cost_fn=local_cost_fn,
        interior_mask=np.asarray(payload["interior_mask"], dtype=bool),
        dbs_ref=dbs_ref,
    )


def precompute_task_context(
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
    cfg: RepairConfig,
    *,
    task_id: str = "",
) -> TaskContext:
    """Fit + resample-once + verify ``tau^0`` and build the local-cost
    closure ONCE for one task; the result is reusable across every BO trial
    (only ``cfg.weights``/``cfg.noise_std`` may legitimately vary between
    trials, and none of the fields cached here depend on those).
    """
    t0 = time.perf_counter()
    K = len(grasp_ids)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    A = action_matrix(mode_index, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64)

    c0 = fit_initial_spline(initial_se2, cfg.n_ctrl, degree=cfg.degree)
    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    resampled0 = resample_once(c0, **cfg.resample_kwargs, degree=cfg.degree)
    initial_result = _verify_se2(robot, obj_cmodel, grasp_by_id, grasp_ids, resampled0.se2, pos0, rot0, mode_index, cfg)

    local_cost_fn = make_local_cost_fn(fa_rt, grasp_feat_cpu, grasp_ids, pos0, rot0, h_e, t_e)
    interior_mask = np.zeros(cfg.n_ctrl, dtype=bool)
    interior_mask[1:-1] = True
    dbs_ref = build_dbs_reference(ctrl0, degree=cfg.degree, r_theta=cfg.r_theta)

    ctx = TaskContext(
        task_id=task_id, mode_index=mode_index, action_matrix=A, ctrl0=ctrl0, resampled0=resampled0,
        initial_result=initial_result, initial_hard_pass=initial_result.hard_pass,
        local_cost_fn=local_cost_fn, interior_mask=interior_mask, dbs_ref=dbs_ref,
    )
    _log_timing("precompute_task_context", time.perf_counter() - t0, task_id=task_id or "?")
    return ctx


def compute_calibration_scales(
    contexts: list[TaskContext],
    weights_for_scale: ProposalWeights,
    cfg: RepairConfig,
) -> ComponentScales:
    """Compute FIXED, calibration-set-wide robust scales for ``J_sdp``,
    ``J_pos``, and ``J_btl`` from every task's ``tau^0``.

    ``scale_dev`` uses ``cfg.b_pre``. ``scale_cmp`` is fixed at 1.0 because
    ``J_cmp`` is already a dimensionless relative excess (and is identically
    0 at ``tau^0``, so it cannot be calibrated from the reference).
    """
    raw_sdp: list[float] = []
    raw_pos: list[float] = []
    raw_btl: list[float] = []
    for ctx in contexts:
        n_int = int(ctx.interior_mask.sum())
        delta0 = torch.zeros(n_int, 3, dtype=ctx.ctrl0.dtype)
        p_bar0 = evaluate_bspline_torch(ctx.ctrl0, ctx.resampled0.s_values, degree=cfg.degree)
        _, terms = compute_j_pr(
            p_bar0, ctx.resampled0.s_values, ctx.local_cost_fn, ctx.action_matrix,
            ctx.ctrl0, delta0, weights_for_scale, tabletop_bounds=None,
            dbs_ref=ctx.dbs_ref, interior_free_mask=ctx.interior_mask,
            mode_index=ctx.mode_index, lambda_rg=cfg.lambda_rg, lambda_sw=cfg.lambda_sw,
        )
        if np.isfinite(terms.j_sdp):
            raw_sdp.append(terms.j_sdp)
        if np.isfinite(terms.j_pos):
            raw_pos.append(terms.j_pos)
        if np.isfinite(terms.j_btl):
            raw_btl.append(terms.j_btl)

    def _robust_scale(values: list[float]) -> float:
        if not values:
            return 1.0
        return float(np.median(np.abs(np.asarray(values, dtype=np.float64))))

    return ComponentScales(
        scale_sdp=_robust_scale(raw_sdp), scale_pos=_robust_scale(raw_pos),
        scale_btl=_robust_scale(raw_btl), scale_dev=float(cfg.b_pre), scale_cmp=1.0,
    )


def repair_trajectory_v2(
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
    preference: str,
    cfg: RepairConfig,
    *,
    precomputed: TaskContext | None = None,
) -> RepairOutput:
    """Run the full pipeline for one initial trajectory and one preference
    ("preserve" | "connectivity"), returning every intermediate artifact
    (not just the final selection) for inspection/debugging.

    ``precomputed`` (optional, default ``None``): a ``TaskContext`` built by
    ``precompute_task_context`` for this exact
    (grasp_by_id, grasp_ids, initial_se2, pos0, rot0) task under a
    STRUCTURALLY equivalent ``cfg`` (same n_ctrl/degree/resample_kwargs/
    mu_rg/mu_sw/t_h/lambda_rg/lambda_sw/tau_joint/family_joints -- only
    ``weights``/``noise_std`` may differ). When given, the initial spline fit/resample/HG-DP
    verification and the local-cost closure are REUSED instead of being
    recomputed, which is the majority of one call's WRS/EBM cost when this
    function is invoked repeatedly for many BO trials on the same
    calibration set. When ``None`` (the previous, still-supported
    behavior), everything is computed fresh exactly as before.
    """
    t_all = time.perf_counter()
    if precomputed is not None:
        mode_index = precomputed.mode_index
        A = precomputed.action_matrix
        ctrl0 = precomputed.ctrl0
        resampled0 = precomputed.resampled0
        initial_result = precomputed.initial_result
        local_cost_fn = precomputed.local_cost_fn
        interior_mask = precomputed.interior_mask
        dbs_ref = precomputed.dbs_ref
        if dbs_ref is None:
            dbs_ref = build_dbs_reference(ctrl0, degree=cfg.degree, r_theta=cfg.r_theta)
    else:
        K = len(grasp_ids)
        mode_index = ModeIndex(num_grasps=K, num_families=8)
        A = action_matrix(mode_index, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64)

        c0 = fit_initial_spline(initial_se2, cfg.n_ctrl, degree=cfg.degree)
        ctrl0 = torch.as_tensor(c0, dtype=torch.float64)

        resampled0 = resample_once(c0, **cfg.resample_kwargs, degree=cfg.degree)
        initial_result = _verify_se2(robot, obj_cmodel, grasp_by_id, grasp_ids, resampled0.se2, pos0, rot0, mode_index, cfg)

        local_cost_fn = make_local_cost_fn(fa_rt, grasp_feat_cpu, grasp_ids, pos0, rot0, h_e, t_e)
        interior_mask = np.zeros(cfg.n_ctrl, dtype=bool)
        interior_mask[1:-1] = True
        dbs_ref = build_dbs_reference(ctrl0, degree=cfg.degree, r_theta=cfg.r_theta)

    if cfg.free_ctrl_mask is not None:
        override = np.asarray(cfg.free_ctrl_mask, dtype=bool).reshape(-1)
        if int(override.shape[0]) != int(cfg.n_ctrl):
            raise ValueError(
                f"free_ctrl_mask length {override.shape[0]} != n_ctrl={cfg.n_ctrl}"
            )
        interior_mask = override.copy()
        interior_mask[0] = False
        interior_mask[-1] = False
        if not bool(interior_mask.any()):
            mid = int(cfg.n_ctrl) // 2
            if 0 < mid < int(cfg.n_ctrl) - 1:
                interior_mask[mid] = True

    initial_hard_pass = initial_result.hard_pass
    case = f"{'feasible' if initial_hard_pass else 'infeasible'}_{preference}"

    search_fn = langevin_search if cfg.optimizer == "langevin" else adam_search
    search_kwargs = dict(
        control_points0=ctrl0, interior_free_mask=interior_mask,
        local_cost_fn=local_cost_fn, action_matrix=A, weights=cfg.weights,
        num_steps=cfg.opt_steps, lr=cfg.lr, resample_kwargs=cfg.resample_kwargs, degree=cfg.degree,
        scales=cfg.scales, r_theta=cfg.r_theta,
        opt_scale_xy=cfg.opt_scale_xy, opt_scale_theta=cfg.opt_scale_theta,
        dbs_ref=dbs_ref,
        mode_index=mode_index, mu_rg=cfg.mu_rg, mu_sw=cfg.mu_sw,
        lambda_rg=cfg.lambda_rg, lambda_sw=cfg.lambda_sw,
        btl_layer_mask=cfg.btl_layer_mask,
        btl_s_window=cfg.btl_s_window,
    )
    if cfg.optimizer == "langevin":
        search_kwargs["noise_std"] = cfg.noise_std
        search_kwargs["grad_clip_norm"] = cfg.grad_clip_norm
        search_kwargs["anneal_final_frac"] = cfg.noise_anneal_final_frac
        search_kwargs["record_diagnostics"] = cfg.record_diagnostics
        search_kwargs["init_perturb_std"] = cfg.init_perturb_std
        search_kwargs["init_corr_length"] = cfg.init_corr_length
        # FP-only post-update Dev <= B_pre projection (plan Sec. 3): applied
        # based on the trajectory's ACTUAL resulting case, not the caller's
        # intended split label -- a task selected for the infeasible
        # calibration split can still turn out initial_hard_pass=True under
        # the current verifier (a known, documented j_shgdp_v1 quirk), in
        # which case it is genuinely feasible_preserve and should get the
        # same projection any other feasible_preserve task would.
        if cfg.apply_fp_projection and case == "feasible_preserve":
            search_kwargs["dev_budget"] = cfg.b_pre

    t_search = time.perf_counter()
    proposals: list[ProposalResult] = []
    for i in range(cfg.S):
        proposals.append(search_fn(seed=int(cfg.seed_offset) + i, **search_kwargs))
    _log_timing("langevin_search_S", time.perf_counter() - t_search, S=cfg.S, opt_steps=cfg.opt_steps)

    proposals.sort(key=lambda r: r.j_pr)
    topk = proposals[: cfg.K]

    # Deduplicate byte-identical se2 among top-K (exact reuse of HG-DP).
    topk_results: list[HgdpResult] = []
    se2_to_result: dict[bytes, HgdpResult] = {}
    t_topk = time.perf_counter()
    if cfg.verify_topk:
        for p in topk:
            key = np.ascontiguousarray(np.asarray(p.se2, dtype=np.float64)).tobytes()
            cached = se2_to_result.get(key)
            if cached is not None:
                topk_results.append(cached)
                continue
            res = _verify_se2(
                robot, obj_cmodel, grasp_by_id, grasp_ids,
                p.se2, pos0, rot0, mode_index, cfg,
                check_mode="fast_binary",
            )
            se2_to_result[key] = res
            topk_results.append(res)
        _log_timing("topk_verify", time.perf_counter() - t_topk, K=len(topk), unique=len(se2_to_result))
    else:
        # Stage-1 surrogate BO: skip proposal HG-DP. Fill stub results so
        # callers can still inspect top-K geometry / proposal terms.
        for _p in topk:
            topk_results.append(HgdpResult(
                hard_pass=False,
                log_s_h=float("-inf"),
                log_t_l=0.0,
                j_shgdp=float("inf"),
                n_rg_bar=None,
                n_sw_bar=None,
                best_path=None,
                n_rg_star=None,
                n_sw_star=None,
                failure_reason="verify_topk_disabled",
            ))
        _log_timing("topk_verify_skipped", time.perf_counter() - t_topk, K=len(topk))

    # Reuse D_BS / J_cmp already computed inside Langevin's ProposalTerms.
    topk_dev: list[float] = [float(p.terms.j_dev) for p in topk]
    topk_cmp: list[float] = [float(p.terms.j_cmp) for p in topk]

    if cfg.verify_topk:
        hard_passed_candidates = [
            Candidate(
                f"p{i}",
                j_shgdp=res.j_shgdp,
                dev=dev,
                hard_pass=res.hard_pass,
                j_cmp=cmp,
            )
            for i, (res, dev, cmp) in enumerate(zip(topk_results, topk_dev, topk_cmp))
        ]
        initial_candidate = Candidate(
            "tau0", j_shgdp=initial_result.j_shgdp, dev=0.0,
            hard_pass=initial_hard_pass, is_initial=True, j_cmp=0.0,
        )
        sel_scales = cfg.selection_scales
        if sel_scales is None and case == "infeasible_connectivity":
            # Prefer BO fixed scales when available; otherwise fall back to
            # component scales / Preserve budget so IC selection stays defined.
            j_scale = float(cfg.scales.scale_sdp) if cfg.scales is not None else 1.0
            d_scale = float(cfg.scales.scale_dev) if cfg.scales is not None else float(cfg.b_pre)
            c_scale = float(cfg.scales.scale_cmp) if cfg.scales is not None else 1.0
            sel_scales = SelectionScales(j_scale=j_scale, dev_scale=d_scale, cmp_scale=c_scale)
        sel = select(
            case, hard_passed_candidates, initial_candidate,
            initial_hard_pass=initial_hard_pass, b_pre=cfg.b_pre,
            gamma_cmp=cfg.gamma_cmp,
            lambda_dev=float(cfg.weights.lambda_dev),
            lambda_cmp=float(cfg.weights.lambda_cmp),
            selection_scales=sel_scales,
        )
    else:
        # Surrogate-only: select the lowest-J_pr proposal (already sorted).
        best = topk[0] if topk else None
        if best is None:
            sel = SelectionResult(None, "no_proposals")
        else:
            sel = SelectionResult(
                Candidate(
                    "p0",
                    j_shgdp=float("inf"),
                    dev=float(best.terms.j_dev),
                    hard_pass=False,
                    j_cmp=float(best.terms.j_cmp),
                ),
                None,
            )

    selected_se2: np.ndarray | None = None
    if sel.ok and sel.selected is not None:
        if sel.selected.is_initial or sel.selected.candidate_id == "tau0":
            selected_se2 = np.asarray(resampled0.se2, dtype=np.float64)
        elif sel.selected.candidate_id.startswith("p"):
            idx = int(sel.selected.candidate_id[1:])
            if 0 <= idx < len(topk):
                selected_se2 = np.asarray(topk[idx].se2, dtype=np.float64)

    _log_timing("repair_trajectory_v2", time.perf_counter() - t_all, case=case)
    return RepairOutput(
        initial_result=initial_result, initial_hard_pass=initial_hard_pass, case=case,
        proposal_results=proposals, topk_results=topk_results, topk_dev=topk_dev, selection=sel,
        initial_se2=np.asarray(resampled0.se2, dtype=np.float64),
        selected_se2=selected_se2,
    )
