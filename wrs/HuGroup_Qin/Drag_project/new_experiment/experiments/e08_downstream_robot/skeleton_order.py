"""Cheap proxy scores for ranking C*=1 release skeletons before full planning."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from new_experiment.core.cstar1_skeletons import CStar1Skeleton
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.release_planner import resolve_mode_joint, wrap_pi


def skeleton_release_proxy(
    *,
    robot,
    obj_cmodel,
    grasp_by_id: dict,
    grasp_ids: list[int],
    pos_seq: np.ndarray,
    rot_seq: np.ndarray,
    skeleton: CStar1Skeleton,
    mode_index: ModeIndex,
) -> float:
    """Lower is better. Joint jump at the release waypoint (no RRT / dense-drag).

    Returns +inf if either release IK is missing.
    """
    l = int(skeleton.layer)
    g_src = grasp_ids[skeleton.g_src]
    g_dst = grasp_ids[skeleton.g_dst]
    j_src = resolve_mode_joint(
        robot, obj_cmodel, grasp_by_id[int(g_src)], pos_seq[l], rot_seq[l], skeleton.fam_src,
    )
    j_dst = resolve_mode_joint(
        robot, obj_cmodel, grasp_by_id[int(g_dst)], pos_seq[l], rot_seq[l], skeleton.fam_dst,
    )
    if j_src is None or j_dst is None:
        return float("inf")
    # Prefer smaller release jump; slight preference for earlier releases (shorter drag0 risk).
    jump = float(np.linalg.norm(wrap_pi(np.asarray(j_dst) - np.asarray(j_src))))
    return jump + 1e-3 * float(l)


def order_skeletons(
    skeletons: Sequence[Any],
    *,
    mode: str,
    rng: np.random.Generator,
    score_fn=None,
) -> list[int]:
    """Return indices into ``skeletons`` in evaluation order."""
    n = len(skeletons)
    idx = np.arange(n)
    if mode == "random":
        rng.shuffle(idx)
        return [int(i) for i in idx]
    if mode != "heuristic":
        raise ValueError(f"unknown skeleton order mode: {mode}")
    if score_fn is None:
        raise ValueError("heuristic order requires score_fn")
    scores = []
    for i, sk in enumerate(skeletons):
        scores.append((float(score_fn(sk)), i))
    scores.sort(key=lambda t: (t[0], t[1]))
    return [i for _, i in scores]
