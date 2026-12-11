"""Shared before/after repair geometry + matplotlib helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import _run_one_method

_BEFORE_COLOR = "tab:red"
_AFTER_OK = "tab:blue"
_AFTER_FAIL = "tab:orange"
_START_COLOR = "tab:green"
_GOAL_COLOR = "gold"


def failed_segment_mask(failed_windows: list, n_pos: int) -> np.ndarray:
    mask = np.zeros(max(0, n_pos - 1), dtype=bool)
    for w in failed_windows:
        wi = int(w[0]) if isinstance(w, (list, tuple)) and w else int(w)
        for si in (wi, wi + 1):
            if 0 <= si < mask.shape[0]:
                mask[si] = True
    return mask


def draw_theta_arrows(
    ax: plt.Axes,
    se2: np.ndarray,
    *,
    color: str,
    scale: float = 0.04,
    step_div: int = 8,
) -> None:
    if se2.shape[1] < 3:
        return
    step = max(1, se2.shape[0] // step_div)
    pts = se2[::step]
    ax.quiver(
        pts[:, 0], pts[:, 1],
        np.cos(pts[:, 2]) * scale, np.sin(pts[:, 2]) * scale,
        angles="xy", scale_units="xy", scale=1.0,
        color=color, width=0.006, alpha=0.85, zorder=4,
    )


def draw_path(
    ax: plt.Axes,
    se2: np.ndarray,
    *,
    color: str,
    lw: float,
    alpha: float,
    ls: str,
    failed_mask: np.ndarray | None = None,
    zorder: int = 3,
) -> None:
    xy = se2[:, :2]
    for i in range(xy.shape[0] - 1):
        c = color
        if failed_mask is not None and failed_mask[i]:
            c = _BEFORE_COLOR
        ax.plot(xy[i:i + 2, 0], xy[i:i + 2, 1], color=c, lw=lw, alpha=alpha, ls=ls, zorder=zorder)


def rg_sw_text(dp_ini: dict, dp_out: dict, *, ini_ok: bool, fin_ok: bool) -> str:
    rg0 = dp_ini.get("n_rg", dp_ini.get("N_rg_hard", "?"))
    sw0 = dp_ini.get("n_sw", dp_ini.get("N_sw_hard", "?"))
    if fin_ok:
        rg1 = dp_out.get("N_rg_hard", dp_out.get("n_rg", "?"))
        sw1 = dp_out.get("N_sw_hard", dp_out.get("n_sw", "?"))
        return f"rg/sw: ({rg0},{sw0}) -> ({rg1},{sw1})"
    return f"rg/sw: ({rg0},{sw0}) -> FAIL"


def draw_before_after(
    ax: plt.Axes,
    se2_before: np.ndarray,
    se2_after: np.ndarray,
    failed_windows: list,
    *,
    title: str,
    recovered: bool,
    rg_sw_label: str,
) -> None:
    n = se2_before.shape[0]
    fmask = failed_segment_mask(failed_windows, n)
    draw_path(ax, se2_before, color="0.55", lw=1.4, alpha=0.55, ls="--", failed_mask=fmask, zorder=2)
    draw_theta_arrows(ax, se2_before, color="0.45", scale=0.035)
    after_color = _AFTER_OK if recovered else _AFTER_FAIL
    after_ls = "-" if recovered else ":"
    draw_path(ax, se2_after, color=after_color, lw=2.2, alpha=0.95, ls=after_ls, zorder=4)
    draw_theta_arrows(ax, se2_after, color=after_color, scale=0.045)
    for se2, col in ((se2_before, _START_COLOR), (se2_after, _GOAL_COLOR if recovered else "0.7")):
        ax.plot(se2[0, 0], se2[0, 1], "o", color=col, ms=5, mec="k", mew=0.6, zorder=6)
        ax.plot(se2[-1, 0], se2[-1, 1], "s", color=col, ms=5, mec="k", mew=0.6, zorder=6)
    ax.plot([], [], "--", color="0.55", lw=1.4, label="before (red=failed seg)")
    ax.plot([], [], "-", color=after_color, lw=2.2, label="after")
    ax.set_title(f"{title}\n{rg_sw_label}", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=6)


def short_tid(tid: str) -> str:
    return tid[-22:] if len(tid) > 22 else tid


def run_geometry(runner: BORunner, tid: str, weights: dict, method: str) -> dict[str, Any]:
    """Run one repair and return before/after SE2 paths + status flags."""
    traj = runner.prepare(tid)
    ctx = runner.make_ctx(weights)
    ctx.pool_sp = set(traj.pool_sorted_li)
    ctx.pool_sorted_li = traj.pool_sorted_li
    mo = _run_one_method(
        method, ctx,
        tau0=traj.tau0, ql0=traj.ql0, tw0=0.0, dp_ini_full=traj.dp_ini_full,
    )
    ini_ok = bool(traj.dp_ini_full.get("success", traj.dp_ini_full.get("hard_success", False)))
    fin_ok = bool(mo["dp_out"].get("success", mo["dp_out"].get("hard_success", False)))
    return {
        "tid": tid,
        "ini_ok": ini_ok,
        "se2_before": np.asarray(traj.tau0.se2, dtype=np.float64),
        "se2_after": np.asarray(mo["tau_run"].se2, dtype=np.float64),
        "failed_windows": list(traj.dp_ini_full.get("failed_windows", [])),
        "recovered": (not ini_ok) and fin_ok,
        "improved": ini_ok and fin_ok,
        "num_passed": int(mo["extras"].get("num_passed", 0)),
        "rg_sw": rg_sw_text(traj.dp_ini_full, mo["dp_out"], ini_ok=ini_ok, fin_ok=fin_ok),
    }


def status_label(geom: dict[str, Any]) -> str:
    if geom["recovered"]:
        return "RECOVERED"
    if geom["improved"]:
        return "IMPROVED"
    if geom["ini_ok"]:
        return "PRESERVE"
    return "FAIL"


def save_one_panel(geom: dict[str, Any], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    title = f"{short_tid(geom['tid'])}  [{status_label(geom)}]  passed={geom['num_passed']}"
    draw_before_after(
        ax, geom["se2_before"], geom["se2_after"], geom["failed_windows"],
        title=title, recovered=geom["recovered"] or geom["improved"],
        rg_sw_label=geom["rg_sw"],
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def save_summary_grid(
    geoms: list[dict[str, Any]],
    out_path: Path,
    *,
    ncol: int = 4,
    suptitle: str = "",
) -> None:
    n = len(geoms)
    if n == 0:
        return
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.8 * nrow), squeeze=False)
    for i, g in enumerate(geoms):
        ax = axes[i // ncol][i % ncol]
        status = "OK" if (g["recovered"] or g["improved"]) else "FAIL"
        title = f"{short_tid(g['tid'])} [{status}]"
        draw_before_after(
            ax, g["se2_before"], g["se2_after"], g["failed_windows"],
            title=title, recovered=g["recovered"] or g["improved"],
            rg_sw_label=g["rg_sw"],
        )
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97) if suptitle else None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
