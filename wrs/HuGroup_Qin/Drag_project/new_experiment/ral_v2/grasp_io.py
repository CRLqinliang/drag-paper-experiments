"""Load FPS160 master grasps and verified prefixes."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from new_experiment.ral_v2.objects import get_object


def load_grasp_list(path: str | Path) -> list:
    with Path(path).open("rb") as f:
        gc = pickle.load(f)
    return list(gc._grasp_list)


def load_master_grasps(object_id: str, n: int | None = None) -> list:
    spec = get_object(object_id)
    grasps = load_grasp_list(spec.grasp_fps160_path)
    if len(grasps) == 160:
        if n is None:
            return grasps
        if n > 160:
            raise ValueError(f"n={n} exceeds FPS160")
        return grasps[:n]
    if n is None or n >= len(grasps):
        return grasps
    return grasps[:n]


def grasp_by_id(grasps: list) -> dict[int, object]:
    return {i: g for i, g in enumerate(grasps)}
