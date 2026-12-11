"""HG-DP discretization sensitivity (paper Appendix ``sec:appendix_discretization``).

Full ``(alpha, tau_j)`` grid on fixed continuous B-splines (default: initial
shortest-path fit only). Re-resample + HG-DP only; no EBM / Langevin.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from new_experiment.core.bspline import resample_once
from new_experiment.core.hgdp import HgdpResult
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import RepairConfig, _verify_se2

NOMINAL_RESAMPLE_BASE = dict(
    target_step_xy=0.01,
    target_step_theta=0.05,
    min_waypoints=20,
    max_waypoints=300,
)
NOMINAL_TAU_JOINT = 0.3
NOMINAL_ALPHA = 1.0
NOMINAL_TAU_JOINT_DEG = float(np.degrees(NOMINAL_TAU_JOINT))  # ~17.19

ALPHA_VALUES = (0.5, 0.75, 1.0, 1.25, 1.5)
TAU_JOINT_DEG_VALUES = (10.0, 12.5, 15.0, 17.5, 20.0)


@dataclass(frozen=True)
class SensitivitySetting:
    alpha: float
    tau_joint: float
    tau_joint_deg: float
    label: str
    setting_id: str


@dataclass(frozen=True)
class ProposalOutcome:
    proposal_idx: int
    hard_pass: bool
    j_shgdp: float | None
    n_rg_bar: float | None
    n_sw_bar: float | None
    n_rg_star: int | None
    n_sw_star: int | None
    n_waypoints: int
    verify_time_sec: float


def default_settings() -> list[SensitivitySetting]:
    """Full ``alpha × tau_j`` grid (25 cells)."""
    settings: list[SensitivitySetting] = []
    for alpha in ALPHA_VALUES:
        for tau_deg in TAU_JOINT_DEG_VALUES:
            tau_rad = math.radians(tau_deg)
            settings.append(SensitivitySetting(
                alpha=float(alpha),
                tau_joint=tau_rad,
                tau_joint_deg=float(tau_deg),
                label=rf"$\alpha={alpha:g},\tau_{{\rm j}}={tau_deg:g}^\circ$",
                setting_id=f"a{alpha:g}_t{tau_deg:g}",
            ))
    return settings


def collect_sensitivity_controls(
    initial_se2: np.ndarray,
    *,
    n_ctrl: int = 8,
    degree: int = 3,
    n_random: int = 0,
    random_perturb_std: float = 0.02,
    seed: int = 0,
) -> list[np.ndarray]:
    """Fixed continuous B-splines for discretization sensitivity.

    Default ``n_random=0`` keeps only the initial shortest-path fit (one
    curve per task). Optional random interior perturbations are available
    for diagnostics but are not used in the paper protocol.
    """
    import hashlib
    from new_experiment.core.bspline import fit_initial_spline

    def _ctrl_hash(ctrl: np.ndarray) -> str:
        return hashlib.sha1(np.round(np.asarray(ctrl), decimals=6).tobytes()).hexdigest()[:16]

    c0 = fit_initial_spline(initial_se2, n_ctrl, degree=degree)
    ctrl0 = np.asarray(c0, dtype=np.float64)
    n_int = n_ctrl - 2
    interior_mask = np.zeros(n_ctrl, dtype=bool)
    interior_mask[1:-1] = True

    rng = np.random.default_rng(seed)
    candidate_ctrls: list[np.ndarray] = [ctrl0.copy()]
    for _ in range(int(n_random)):
        delta = rng.normal(0.0, random_perturb_std, size=(n_int, 3))
        ctrl = ctrl0.copy()
        ctrl[interior_mask] = ctrl0[interior_mask] + delta
        candidate_ctrls.append(ctrl)

    seen: set[str] = set()
    unique_ctrls: list[np.ndarray] = []
    for ctrl in candidate_ctrls:
        h = _ctrl_hash(ctrl)
        if h not in seen:
            seen.add(h)
            unique_ctrls.append(ctrl)
    return unique_ctrls


def scaled_resample_kwargs(alpha: float, base: dict | None = None) -> dict:
    base = dict(base or NOMINAL_RESAMPLE_BASE)
    return {
        **base,
        "target_step_xy": float(base["target_step_xy"]) * float(alpha),
        "target_step_theta": float(base["target_step_theta"]) * float(alpha),
    }


def _cfg_for_setting(base_cfg: RepairConfig, setting: SensitivitySetting) -> RepairConfig:
    return RepairConfig(
        weights=base_cfg.weights,
        S=base_cfg.S,
        K=base_cfg.K,
        opt_steps=base_cfg.opt_steps,
        lr=base_cfg.lr,
        noise_std=base_cfg.noise_std,
        n_ctrl=base_cfg.n_ctrl,
        degree=base_cfg.degree,
        resample_kwargs=scaled_resample_kwargs(setting.alpha),
        mu_rg=base_cfg.mu_rg,
        mu_sw=base_cfg.mu_sw,
        tau_joint=setting.tau_joint,
        family_joints=base_cfg.family_joints,
        b_pre=base_cfg.b_pre,
        optimizer=base_cfg.optimizer,
    )


def evaluate_controls_at_setting(
    robot: Any,
    obj_cmodel: Any,
    grasp_by_id: dict,
    grasp_ids: list[int],
    pos0: torch.Tensor,
    rot0: torch.Tensor,
    controls: list[np.ndarray],
    setting: SensitivitySetting,
    base_cfg: RepairConfig,
) -> list[ProposalOutcome]:
    cfg = _cfg_for_setting(base_cfg, setting)
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    outcomes: list[ProposalOutcome] = []
    for idx, ctrl in enumerate(controls):
        t0 = time.perf_counter()
        resampled = resample_once(
            np.asarray(ctrl, dtype=np.float64),
            **cfg.resample_kwargs,
            degree=cfg.degree,
        )
        hres: HgdpResult = _verify_se2(
            robot, obj_cmodel, grasp_by_id, grasp_ids,
            resampled.se2, pos0, rot0, mode_index, cfg,
        )
        elapsed = time.perf_counter() - t0
        outcomes.append(ProposalOutcome(
            proposal_idx=idx,
            hard_pass=bool(hres.hard_pass),
            j_shgdp=float(hres.j_shgdp) if hres.hard_pass and np.isfinite(hres.j_shgdp) else None,
            n_rg_bar=float(hres.n_rg_bar) if hres.n_rg_bar is not None else None,
            n_sw_bar=float(hres.n_sw_bar) if hres.n_sw_bar is not None else None,
            n_rg_star=int(hres.n_rg_star) if hres.n_rg_star is not None else None,
            n_sw_star=int(hres.n_sw_star) if hres.n_sw_star is not None else None,
            n_waypoints=int(resampled.se2.shape[0]),
            verify_time_sec=float(elapsed),
        ))
    return outcomes


def _mean_finite(xs: list[float | None]) -> float | None:
    arr = np.array([x for x in xs if x is not None and np.isfinite(x)], dtype=np.float64)
    if arr.size == 0:
        return None
    return float(arr.mean())


def summarize_proposals(outcomes: list[ProposalOutcome]) -> dict[str, Any]:
    n = len(outcomes)
    hard_pass_rate = float(sum(1 for o in outcomes if o.hard_pass)) / float(n) if n else 0.0
    passed = [o for o in outcomes if o.hard_pass]
    n_star_vals: list[float | None] = []
    for o in passed:
        if o.n_rg_star is None or o.n_sw_star is None:
            n_star_vals.append(None)
        else:
            n_star_vals.append(float(o.n_rg_star + o.n_sw_star))
    return {
        "n_proposals": n,
        "hard_pass_rate": hard_pass_rate,
        "j_shgdp_mean": _mean_finite([o.j_shgdp for o in passed]),
        "n_rg_bar_mean": _mean_finite([o.n_rg_bar for o in passed]),
        "n_sw_bar_mean": _mean_finite([o.n_sw_bar for o in passed]),
        "n_rg_star_mean": _mean_finite([float(o.n_rg_star) for o in passed if o.n_rg_star is not None]),
        "n_sw_star_mean": _mean_finite([float(o.n_sw_star) for o in passed if o.n_sw_star is not None]),
        "n_star_total_mean": _mean_finite(n_star_vals),
        "n_waypoints_mean": _mean_finite([float(o.n_waypoints) for o in outcomes]),
        "verify_time_mean_sec": _mean_finite([o.verify_time_sec for o in outcomes]),
        "verify_time_total_sec": float(sum(o.verify_time_sec for o in outcomes)),
    }


def summarize_setting(
    setting: SensitivitySetting,
    task_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    all_outcomes: list[ProposalOutcome] = []
    for row in task_rows:
        for o in row["proposals"]:
            all_outcomes.append(ProposalOutcome(**o))
    agg = summarize_proposals(all_outcomes)
    return {
        "setting_id": setting.setting_id,
        "alpha": setting.alpha,
        "tau_joint": setting.tau_joint,
        "tau_joint_deg": setting.tau_joint_deg,
        "label": setting.label,
        "n_tasks": len(task_rows),
        **agg,
    }


def build_heatmap_matrices(setting_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Pack grid summaries into ``(n_tau, n_alpha)`` arrays (rows=tau, cols=alpha)."""
    alpha_vals = list(ALPHA_VALUES)
    tau_vals = list(TAU_JOINT_DEG_VALUES)
    a_idx = {float(a): i for i, a in enumerate(alpha_vals)}
    t_idx = {float(t): i for i, t in enumerate(tau_vals)}
    hard = np.full((len(tau_vals), len(alpha_vals)), np.nan, dtype=np.float64)
    n_star = np.full_like(hard, np.nan)
    time_m = np.full_like(hard, np.nan)
    for row in setting_summaries:
        i = t_idx[float(row["tau_joint_deg"])]
        j = a_idx[float(row["alpha"])]
        hard[i, j] = row.get("hard_pass_rate", np.nan)
        ns = row.get("n_star_total_mean")
        n_star[i, j] = ns if ns is not None else np.nan
        tm = row.get("verify_time_mean_sec")
        time_m[i, j] = tm if tm is not None else np.nan
    return {
        "alpha_values": alpha_vals,
        "tau_joint_deg_values": tau_vals,
        "hard_pass_rate": hard.tolist(),
        "n_star_total_mean": n_star.tolist(),
        "verify_time_mean_sec": time_m.tolist(),
        "nominal_alpha": NOMINAL_ALPHA,
        "nominal_tau_joint_deg": NOMINAL_TAU_JOINT_DEG,
    }


def write_discretization_tex(summary: dict[str, Any], out_path: Path) -> None:
    """Legacy numeric table (optional); paper figure is the primary display."""

    def fmt(v: Any, nd: int = 2) -> str:
        if v is None:
            return "--"
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return str(v)
        if not np.isfinite(fv):
            return "--"
        return f"{fv:.{nd}f}"

    heat = summary.get("heatmap") or {}
    lines = [
        r"% Discretization sensitivity: see Fig.~\ref{fig:discretization_sensitivity}.",
        r"% Nominal: $\alpha=1$, $\tau_{\rm j}\approx 17.2^\circ$ (0.3 rad).",
        f"% n_tasks={summary.get('n_tasks', '--')}, "
        f"hard-pass at nominal≈"
        f"{fmt(_nominal_cell(heat, 'hard_pass_rate'), 2)}.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _nominal_cell(heat: dict[str, Any], key: str) -> float | None:
    alphas = heat.get("alpha_values") or []
    taus = heat.get("tau_joint_deg_values") or []
    mat = heat.get(key)
    if not alphas or not taus or mat is None:
        return None
    # nearest grid cell to nominal
    aj = int(np.argmin([abs(float(a) - NOMINAL_ALPHA) for a in alphas]))
    ti = int(np.argmin([abs(float(t) - NOMINAL_TAU_JOINT_DEG) for t in taus]))
    try:
        return float(mat[ti][aj])
    except (IndexError, TypeError, ValueError):
        return None
