"""v2 cache: IK branch families (0..7) along a trajectory and DP-optimal family sequence."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from ..branch_family import family_ids_for_Qk
from experiment.ik_branch import BRANCH_CONVENTION, require_branch_convention

# Same semantic ordering as data_collection/visualize_d_path.FAMILY_COLORS (family id -> RGB).
FAMILY_PALETTE = np.array(
    [
        [0.90, 0.10, 0.10],
        [0.10, 0.40, 0.90],
        [0.10, 0.75, 0.30],
        [0.95, 0.60, 0.10],
        [0.65, 0.20, 0.85],
        [0.10, 0.80, 0.80],
        [0.90, 0.85, 0.15],
        [0.55, 0.35, 0.15],
    ],
    dtype=np.float64,
)
_NFAM = int(FAMILY_PALETTE.shape[0])
_BG_OCC = np.array([0.94, 0.94, 0.94], dtype=np.float64)


def _get_grasp(tra: dict, grasp_id: int) -> Optional[dict]:
    g = tra.get("grasps", {})
    if grasp_id in g:
        return g[grasp_id]
    s = str(grasp_id)
    return g.get(s)


def _rebuild_q_family(gdata: dict, fam: tuple) -> List[np.ndarray]:
    Qs = gdata.get("Q")
    if not Qs:
        return []
    return [family_ids_for_Qk(np.asarray(Qs[k], np.float64), fam) for k in range(len(Qs))]


def plot_branch_family_trajectory(
    tra: dict,
    grasp_id: int,
    save_path: str | Path,
    family_joints: Sequence[int] = (0, 2, 4),
) -> None:
    """
    Top: step plot of family id on the DP-optimal path at each pose.
    Bottom: 8×K occupancy matrix (each column: families present among feasible IK branches).
    If ``Q_family`` is missing but ``Q`` exists, families are recomputed on the fly.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fam = tuple(int(x) for x in family_joints)
    gdata = _get_grasp(tra, grasp_id)
    if gdata is None:
        raise ValueError(f"grasp_id={grasp_id} not found in trajectory")

    if gdata.get("Q_family") is not None and len(gdata["Q_family"]) > 0 and gdata.get("branch_convention") == BRANCH_CONVENTION:
        Q_fam: List = list(gdata["Q_family"])
    else:
        Q_fam = _rebuild_q_family(gdata, fam)

    n_pos = len(Q_fam) if Q_fam else int(tra.get("n_pos", 0))
    if n_pos < 1:
        raise ValueError("no Q_family / Q data to plot")
    for i in range(len(Q_fam)):
        Q_fam[i] = np.asarray(Q_fam[i], dtype=np.int64).ravel()

    dp = gdata.get("dp_family_seq") if gdata.get("branch_convention") == BRANCH_CONVENTION else None
    M = np.zeros((_NFAM, n_pos), dtype=np.float32)
    for k in range(n_pos):
        if k < len(Q_fam) and Q_fam[k].size:
            for f in np.unique(Q_fam[k]):
                fi = int(f)
                if 0 <= fi < _NFAM:
                    M[fi, k] = 1.0

    occ_rgb = np.broadcast_to(_BG_OCC, (_NFAM, n_pos, 3)).astype(np.float64).copy()
    for fi in range(_NFAM):
        row_on = M[fi, :] > 0.5
        occ_rgb[fi, row_on, :] = FAMILY_PALETTE[fi]

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={"height_ratios": [1, 1.1]})
    kx = np.arange(n_pos, dtype=int)
    tid = str(tra.get("trajectory_id", "?"))
    if dp is not None and len(dp) == n_pos:
        dp_arr = np.asarray(dp, dtype=np.int64)
        for k in range(n_pos - 1):
            ci = int(dp_arr[k]) % _NFAM
            ax0.plot(
                [kx[k], kx[k + 1]],
                [dp_arr[k], dp_arr[k]],
                color=FAMILY_PALETTE[ci],
                lw=2.5,
                solid_capstyle="butt",
            )
        for k in range(n_pos - 1):
            if dp_arr[k] != dp_arr[k + 1]:
                ci = int(dp_arr[k + 1]) % _NFAM
                ax0.plot(
                    [kx[k + 1], kx[k + 1]],
                    [dp_arr[k], dp_arr[k + 1]],
                    color=FAMILY_PALETTE[ci],
                    lw=2.5,
                )
        if n_pos >= 1:
            ci = int(dp_arr[-1]) % _NFAM
            ax0.plot(
                [float(kx[-1]), float(kx[-1]) + 0.5],
                [dp_arr[-1], dp_arr[-1]],
                color=FAMILY_PALETTE[ci],
                lw=2.5,
            )
        ax0.scatter(
            kx,
            dp_arr,
            facecolors="white",
            edgecolors="0.15",
            s=26,
            zorder=5,
            linewidths=0.7,
        )
    else:
        ax0.text(0.5, 0.5, "no dp_family_seq", ha="center", va="center", transform=ax0.transAxes)
    ax0.set_ylabel("family id")
    ax0.set_ylim(-0.5, _NFAM - 0.5)
    ax0.set_yticks(range(_NFAM))
    ax0.set_xlim(-0.5, n_pos - 0.5)
    ax0.set_xlabel("pose index k")
    ax0.set_title(f"DP-optimal family along traj tid={tid} grasp={grasp_id}")
    ax0.grid(True, alpha=0.3)
    ax1.imshow(occ_rgb, aspect="auto", interpolation="nearest", origin="lower")
    ax1.set_yticks(range(_NFAM))
    ax1.set_ylabel("family id")
    ax1.set_xlabel("pose index k")
    ax1.set_title("feasible IK branches: colored by family (empty = no branch in that row)")

    leg_handles = [
        Patch(facecolor=FAMILY_PALETTE[i], edgecolor="0.25", linewidth=0.5, label=str(i))
        for i in range(_NFAM)
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower center",
        ncol=_NFAM,
        fontsize=8,
        frameon=False,
        title="family",
        bbox_to_anchor=(0.5, 0.02),
    )
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def find_trajectory(blob: dict, trajectory_id: str) -> dict:
    for tr in blob.get("trajectories", []):
        if str(tr.get("trajectory_id")) == str(trajectory_id):
            return tr
    raise KeyError(trajectory_id)
