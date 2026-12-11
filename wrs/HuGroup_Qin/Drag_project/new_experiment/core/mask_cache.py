"""Persist hard masks + ``W_{r,s}`` for Λ-free re-scoring."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY, require_branch_convention


def cache_key(
    se2: np.ndarray,
    *,
    tau_joint: float,
    resample_kwargs: dict[str, Any],
    grasp_ids: list[int] | tuple[int, ...],
    protocol_version: str = "drag_v10_analytic_branches",
) -> str:
    h = hashlib.sha1()
    h.update(protocol_version.encode("utf-8"))
    h.update(BRANCH_CONVENTION.encode("utf-8"))
    h.update(BRANCH_POLICY.encode("utf-8"))
    h.update(np.round(np.asarray(se2, dtype=np.float64), decimals=6).tobytes())
    h.update(f"{float(tau_joint):.10g}".encode("utf-8"))
    h.update(json.dumps(resample_kwargs, sort_keys=True, default=str).encode("utf-8"))
    h.update(np.asarray(list(grasp_ids), dtype=np.int64).tobytes())
    return h.hexdigest()[:20]


def _pack_bool(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=bool)
    return {
        "shape": list(a.shape),
        "packed": np.packbits(a.ravel()),
    }


def _unpack_bool(blob: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(x) for x in blob["shape"])
    n = int(np.prod(shape))
    bits = np.unpackbits(np.asarray(blob["packed"], dtype=np.uint8))[:n]
    return bits.astype(bool).reshape(shape)


def save_mask_entry(
    path: Path,
    *,
    key: str,
    se2: np.ndarray,
    valid: np.ndarray,
    drag_valid: np.ndarray,
    log_w_rs: np.ndarray,
    tau_joint: float,
    resample_kwargs: dict[str, Any],
    grasp_ids: list[int],
    meta: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "key": key,
        "se2": np.asarray(se2, dtype=np.float64),
        "valid": _pack_bool(valid),
        "drag_valid": _pack_bool(drag_valid),
        "log_w_rs": np.asarray(log_w_rs, dtype=np.float64),
        "tau_joint": float(tau_joint),
        "resample_kwargs": dict(resample_kwargs),
        "grasp_ids": [int(g) for g in grasp_ids],
        "meta": {**dict(meta or {}), "branch_convention": BRANCH_CONVENTION,
                 "branch_policy": BRANCH_POLICY},
    }
    np.savez_compressed(path, **{
        "se2": payload["se2"],
        "valid_packed": payload["valid"]["packed"],
        "valid_shape": np.asarray(payload["valid"]["shape"], dtype=np.int64),
        "drag_packed": payload["drag_valid"]["packed"],
        "drag_shape": np.asarray(payload["drag_valid"]["shape"], dtype=np.int64),
        "log_w_rs": payload["log_w_rs"],
        "tau_joint": np.asarray([payload["tau_joint"]], dtype=np.float64),
        "grasp_ids": np.asarray(payload["grasp_ids"], dtype=np.int64),
        "meta_json": np.asarray([json.dumps({
            "key": key,
            "resample_kwargs": payload["resample_kwargs"],
            "meta": payload["meta"],
        })]),
    })
    return path


def load_mask_entry(path: Path) -> dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"][0]))
    require_branch_convention(meta.get("meta", {}), str(path))
    valid = _unpack_bool({"shape": z["valid_shape"].tolist(), "packed": z["valid_packed"]})
    drag = _unpack_bool({"shape": z["drag_shape"].tolist(), "packed": z["drag_packed"]})
    return {
        "key": meta["key"],
        "se2": np.asarray(z["se2"], dtype=np.float64),
        "valid": valid,
        "drag_valid": drag,
        "log_w_rs": np.asarray(z["log_w_rs"], dtype=np.float64),
        "tau_joint": float(z["tau_joint"][0]),
        "resample_kwargs": meta["resample_kwargs"],
        "grasp_ids": [int(g) for g in z["grasp_ids"].tolist()],
        "meta": meta.get("meta", {}),
    }


def cache_path_for_key(cache_dir: str | Path, key: str) -> Path:
    return Path(cache_dir) / f"{key}.npz"
