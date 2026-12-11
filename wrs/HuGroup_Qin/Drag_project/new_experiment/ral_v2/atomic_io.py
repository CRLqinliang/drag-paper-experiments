"""Atomic write helpers for resume-safe artifacts."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from new_experiment.ral_v2.hash_utils import file_sha1


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_npz_atomic(path: str | Path, **arrays) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path


def write_done(path: str | Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    body = dict(payload)
    if "sha1" not in body and "artifact" in body:
        body["sha1"] = file_sha1(body["artifact"])
    return write_json_atomic(path, body)


def drop_tmp(path: str | Path) -> None:
    p = Path(path)
    if p.is_file():
        p.unlink()
