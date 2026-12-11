"""Immutable exact-input graph handoff from verification to motion planning.

This is an in-memory handoff, not a cache of unverified predictions. The caller
must bind its physical scene, oracle implementation, grasp order and parameters
in ``context``. A changed input or context is a cache miss and requires a fresh
hard check. Dense motion validation remains the planner's responsibility.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np


class GraphInputMismatch(ValueError):
    pass


def graph_input_key(context: dict, se2, pos0, rot0) -> str:
    h = hashlib.sha256(json.dumps(context, sort_keys=True, allow_nan=False,
                                separators=(",", ":")).encode())
    for value in (se2, pos0, rot0):
        a = np.ascontiguousarray(value, dtype=np.float64)
        if not np.isfinite(a).all():
            raise ValueError("Graph inputs must be finite")
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _immutable_bool(value):
    a = np.asarray(value)
    if a.dtype != np.bool_ or a.ndim != 2:
        raise ValueError("Graph masks must be two-dimensional boolean arrays")
    # A bytes owner prevents callers from re-enabling the WRITEABLE flag.
    return np.frombuffer(a.tobytes(order="C"), dtype=np.bool_).reshape(a.shape)


@dataclass(frozen=True)
class VerifiedGraph:
    input_key: str
    valid: np.ndarray
    drag: np.ndarray
    c_star: float
    j_hgdp: float
    hard_pass: bool

    @classmethod
    def capture(cls, context, se2, pos0, rot0, valid, drag, c_star, j_hgdp, hard_pass):
        v, d = _immutable_bool(valid), _immutable_bool(drag)
        if v.shape[0] != len(se2) or d.shape != (v.shape[0] - 1, v.shape[1]):
            raise ValueError("Graph masks do not match trajectory layers/modes")
        if v.shape[1] != int(context["num_modes"]):
            raise ValueError("Graph masks do not match the bound mode order")
        c, j, passed = float(c_star), float(j_hgdp), bool(hard_pass)
        if passed and (not math.isfinite(c) or c < 0 or not math.isfinite(j)):
            raise ValueError("A passing graph must have finite scores")
        return cls(graph_input_key(context, se2, pos0, rot0), v, d, c, j, passed)

    def require(self, context, se2, pos0, rot0):
        if graph_input_key(context, se2, pos0, rot0) != self.input_key:
            raise GraphInputMismatch("Hard-checked graph belongs to different inputs or context")
        return self

