"""Stable hashing helpers for RAL v2 artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def stable_hash(obj: Any, *, n: int = 16) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:n]


def file_sha1(path: str | Path, *, n: int = 16) -> str:
    h = hashlib.sha1()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:n]


def array_sha1(arr: np.ndarray, *, n: int = 16) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha1(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode()).hexdigest()[:n]
