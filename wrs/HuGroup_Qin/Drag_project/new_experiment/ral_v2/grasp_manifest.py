"""Build nested prefix manifests from the FPS160 master catalog."""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from new_experiment.paths import DRAG_PROJECT_ROOT
from new_experiment.ral_v2.hash_utils import array_sha1, file_sha1, stable_hash
from new_experiment.ral_v2.objects import OBJECT_IDS, get_object

RAL_V2_ROOT = Path(os.environ.get("DRAG_RAL_ROOT", DRAG_PROJECT_ROOT / "ral_v2")).resolve()
PREFIX_SIZES = (10, 20, 40, 80, 120, 160)
PROTOCOL_VERSION = "known_connected_paired_v1"


def _grasp_feature_matrix(grasps: list) -> np.ndarray:
    rows = []
    for g in grasps:
        pos = np.asarray(g.ac_pos, dtype=np.float64).reshape(3)
        R = np.asarray(g.ac_rotmat, dtype=np.float64).reshape(3, 3)
        rot6d = R[:, :2].reshape(-1)
        width = float(getattr(g, "ee_values", getattr(g, "jaw_width", 0.0)))
        if hasattr(width, "__len__"):
            width = float(np.asarray(width).reshape(-1)[0])
        rows.append(np.concatenate([pos, rot6d, [width]]))
    return np.asarray(rows, dtype=np.float64)


def _load_list(path: Path) -> list:
    with path.open("rb") as f:
        gc = pickle.load(f)
    return list(gc._grasp_list)


def build_grasp_manifest(object_id: str) -> dict[str, Any]:
    spec = get_object(object_id)
    pkl160 = Path(spec.grasp_fps160_path)
    pkl40 = Path(spec.grasp_fps40_path)
    mesh = Path(spec.mesh_path)
    if not pkl160.is_file():
        raise FileNotFoundError(pkl160)
    if not pkl40.is_file():
        raise FileNotFoundError(pkl40)
    if not mesh.is_file():
        raise FileNotFoundError(mesh)
    master = _load_list(pkl160)
    fps40 = _load_list(pkl40)
    if len(master) != 160:
        raise ValueError(f"{object_id}: expected 160 grasps, got {len(master)}")
    if len(fps40) != 40:
        raise ValueError(f"{object_id}: expected 40 grasps, got {len(fps40)}")
    feat = _grasp_feature_matrix(master)
    feat40 = _grasp_feature_matrix(fps40)
    if not np.allclose(feat[:40], feat40, atol=1e-12):
        raise ValueError(f"{object_id}: FPS40 != FPS160[:40]")
    idxs = {f"G{k}": list(range(k)) for k in PREFIX_SIZES}
    for a, b in zip(PREFIX_SIZES, PREFIX_SIZES[1:]):
        if not set(idxs[f"G{a}"]).issubset(idxs[f"G{b}"]):
            raise ValueError(f"{object_id}: G{a} not subset of G{b}")
    grasp_feature_hash = array_sha1(feat)
    mesh_hash = file_sha1(mesh)
    pickle_hash = file_sha1(pkl160)
    pickle40_hash = file_sha1(pkl40)
    master_grasp_hash = stable_hash({
        "object_id": object_id,
        "grasp_feature_hash": grasp_feature_hash,
        "mesh_hash": mesh_hash,
        "pickle_hash": pickle_hash,
        "master_indices": list(range(160)),
        "protocol": PROTOCOL_VERSION,
    })
    subset_hashes = {
        name: stable_hash({
            "master_grasp_hash": master_grasp_hash,
            "subset": name,
            "indices": ids,
            "features": array_sha1(feat[ids]),
        })
        for name, ids in idxs.items()
    }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "object_id": object_id,
        "source_pickle": str(pkl160),
        "fps40_pickle": str(pkl40),
        "object_mesh": str(mesh),
        "object_radius": float(spec.object_radius),
        "master_indices": list(range(160)),
        **{f"{name}_indices": ids for name, ids in idxs.items()},
        "grasp_feature_hash": grasp_feature_hash,
        "mesh_hash": mesh_hash,
        "pickle_hash": pickle_hash,
        "fps40_pickle_hash": pickle40_hash,
        "fps40_equals_prefix": True,
        "master_grasp_hash": master_grasp_hash,
        "subset_hashes": subset_hashes,
        "num_grasps_master": 160,
    }


def artifact_root(manifest: dict[str, Any]) -> Path:
    return RAL_V2_ROOT / manifest["object_id"] / manifest["master_grasp_hash"]


def write_grasp_manifest(object_id: str, *, root: Path | None = None) -> Path:
    manifest = build_grasp_manifest(object_id)
    out_root = Path(root) if root is not None else artifact_root(manifest)
    out_root.mkdir(parents=True, exist_ok=True)
    discover = RAL_V2_ROOT / object_id
    discover.mkdir(parents=True, exist_ok=True)
    for dest in (out_root / "grasp_manifest.json", discover / "grasp_manifest.json"):
        dest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_root / "grasp_manifest.json"


def load_grasp_manifest(object_id: str) -> dict[str, Any]:
    path = RAL_V2_ROOT / object_id / "grasp_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def subset_indices(manifest: dict[str, Any], subset: str) -> list[int]:
    key = f"{subset}_indices"
    if key in manifest:
        return list(manifest[key])
    if subset.startswith("G") and subset[1:].isdigit():
        return list(range(int(subset[1:])))
    raise KeyError(f"missing {key}")


def build_all_manifests() -> dict[str, Path]:
    return {oid: write_grasp_manifest(oid) for oid in OBJECT_IDS}
