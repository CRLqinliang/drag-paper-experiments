"""Frozen object metadata for RAL v2."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from new_experiment.paths import DRAG_PROJECT_ROOT

_HU = DRAG_PROJECT_ROOT.parent  # HuGroup_Qin


@dataclass(frozen=True)
class ObjectSpec:
    object_id: str
    mesh_path: Path
    grasp_fps40_path: Path
    grasp_fps160_path: Path
    object_radius: float
    seed: int
    gravity_ray_mode: str = "com_to_normal"


_GRASP = _HU / "Shared_grasp_project" / "grasps"

OBJECT_SPECS: dict[str, ObjectSpec] = {
    "bottle": ObjectSpec(
        object_id="bottle",
        mesh_path=_HU / "objects" / "meshes" / "bottle.stl",
        grasp_fps40_path=_GRASP / "Bottle" / "bottle_grasp_fps_40.pickle",
        grasp_fps160_path=_GRASP / "Bottle" / "bottle_grasp_fps_160.pickle",
        object_radius=0.14570976208970923,
        seed=101,
    ),
    "bunny": ObjectSpec(
        object_id="bunny",
        mesh_path=_HU / "objects" / "meshes" / "bunny_lowpoly.stl",
        grasp_fps40_path=_GRASP / "Bunny" / "bunny_grasp_fps_40.pickle",
        grasp_fps160_path=_GRASP / "Bunny" / "bunny_grasp_fps_160.pickle",
        object_radius=0.10271402429162842,
        seed=202,
    ),
    "big_screwer": ObjectSpec(
        object_id="big_screwer",
        mesh_path=_HU / "objects" / "meshes" / "big_screwer.stl",
        grasp_fps40_path=_GRASP / "Big_screwer" / "big_screwer_grasp_fps_40.pickle",
        grasp_fps160_path=_GRASP / "Big_screwer" / "big_screwer_grasp_fps_160.pickle",
        object_radius=0.061778187117512394,
        seed=303,
    ),
    "mug": ObjectSpec(
        object_id="mug",
        mesh_path=_HU / "objects" / "meshes" / "mug.stl",
        grasp_fps40_path=_GRASP / "Mug" / "mug_grasp_fps_40.pickle",
        grasp_fps160_path=_GRASP / "Mug" / "mug_grasp_fps_160.pickle",
        object_radius=0.13456040081879805,
        seed=404,
    ),
    "pitcher": ObjectSpec(
        object_id="pitcher",
        mesh_path=_HU / "objects" / "meshes" / "pitcher.stl",
        grasp_fps40_path=_GRASP / "Pitcher" / "pitcher_grasp_fps_40.pickle",
        grasp_fps160_path=_GRASP / "Pitcher" / "pitcher_grasp_fps_160.pickle",
        object_radius=0.15743149857871086,
        seed=505,
    ),
}

DISPLAY_NAMES = {
    "bottle": "Bottle",
    "bunny": "Bunny",
    "big_screwer": "Pentagon",
    "mug": "Mug",
    "pitcher": "Pitcher",
}

# Not part of OBJECT_IDS: the frozen five-object protocol still expects a 160-grasp catalog.
EXTRA_OBJECT_SPECS: dict[str, ObjectSpec] = {
    "big_box": ObjectSpec(
        object_id="big_box",
        mesh_path=_HU / "objects" / "meshes" / "big_box.stl",
        grasp_fps40_path=_GRASP / "Big_box" / "big_box_grasp_fps_20.pickle",
        grasp_fps160_path=_GRASP / "Big_box" / "big_box_grasp_fps_20.pickle",
        object_radius=0.3690867202314784,
        seed=606,
        gravity_ray_mode="ray_start_to_com",
    ),
    "long_bench": ObjectSpec(
        object_id="long_bench",
        mesh_path=_HU / "objects" / "meshes" / "long_bench.stl",
        grasp_fps40_path=_GRASP / "Long_bench" / "long_bench_grasp_fps_20.pickle",
        grasp_fps160_path=_GRASP / "Long_bench" / "long_bench_grasp_fps_20.pickle",
        object_radius=0.26578826120000002,
        seed=707,
        gravity_ray_mode="ray_start_to_com",
    ),
}

OBJECT_IDS = tuple(OBJECT_SPECS.keys())

# Shared LHS workspace (frozen after preflight; matches plan defaults).
WORKSPACE_LHS = {
    "x": [-0.7, 0.7],
    "y": [0.1, 1.0],
    "theta": [0.0, 6.283185307179586],
}


def get_object(object_id: str) -> ObjectSpec:
    spec = OBJECT_SPECS.get(object_id)
    if spec is None:
        spec = EXTRA_OBJECT_SPECS.get(object_id)
    if spec is None:
        known = tuple(OBJECT_SPECS) + tuple(EXTRA_OBJECT_SPECS)
        raise KeyError(f"unknown object_id={object_id!r}; expected one of {known}")
    return spec
