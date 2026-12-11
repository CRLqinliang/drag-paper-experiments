"""Visualization masks for per-waypoint grasp IK feasibility.

Red highlighting uses *pose-level* infeasibility: a waypoint is marked when
**no** grasp has a collision-free IK solution at that pose (``steps_ok[k]``
is False for every grasp). This differs from H=2 broken-window connectivity
(which can often be fixed by regrasp / grasp switching).
"""
from __future__ import annotations

import numpy as np


def pose_infeasible_waypoint_mask(tr: dict, n_pos: int) -> np.ndarray:
    """True at waypoints where every grasp fails IK+collision at that pose."""
    n_pos = int(n_pos)
    pose_feasible = np.zeros(n_pos, dtype=bool)
    gmap = tr.get("grasps") or {}
    for gdata in gmap.values():
        if not isinstance(gdata, dict):
            continue
        steps_ok = gdata.get("steps_ok")
        if steps_ok is None:
            continue
        arr = np.asarray(steps_ok, dtype=bool)
        length = min(len(arr), n_pos)
        pose_feasible[:length] |= arr[:length]
    return ~pose_feasible


def pose_infeasible_segment_mask(tr: dict, n_pos: int) -> np.ndarray:
    """Adjacent segment i->i+1 is infeasible if either endpoint pose is infeasible."""
    infeas = pose_infeasible_waypoint_mask(tr, n_pos)
    n_seg = max(0, int(n_pos) - 1)
    if n_seg == 0:
        return np.zeros(0, dtype=bool)
    return infeas[:n_seg] | infeas[1:n_pos]
