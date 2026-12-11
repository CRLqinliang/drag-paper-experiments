"""One analytic-root convention for the Nova2 used by this project.

The bits encode shoulder +sqrt(D), elbow +acos, wrist +acos, in that order.
These are roots modulo 2*pi, not joint winding states. A degenerate root has
label -1 and must never index an ordinary branch slot or be a negative label.

With the solver's DH offsets theta2=q[1]-pi/2, theta4=q[3]-pi/2,
the shoulder-root factor n*cos(q[0])+m*sin(q[0]) equals
  .280*sin(q[1]) + .22501*sin(q[1]+q[2]) + .120*sin(q[1]+q[2]+q[3]).
It is s*sqrt(D) at an exact IK solution, independently of base/TCP frames.
This model-specific formula is not a classifier for arbitrary 6R arms.
"""
from __future__ import annotations

import numpy as np

BRANCH_CONVENTION = "nova2_analytic_sew_v1"
BRANCH_POLICY = "regular_roots_only_v1"
N_FAMILY = 8
SHOULDER_TOL = 1e-8  # metres
SINE_TOL = 1e-7


class BranchConventionError(ValueError):
    """A saved artifact uses a different or unrecorded branch convention."""


def require_branch_convention(metadata, source="artifact"):
    got = metadata.get("branch_convention")
    if isinstance(got, np.ndarray):
        got = str(got.item())
    if got != BRANCH_CONVENTION:
        raise BranchConventionError(
            f"{source}: branch convention {got!r}, expected {BRANCH_CONVENTION!r}. "
            "Regenerate branch labels/masks and retrain branch-aware models. "
            "Old sign-bin labels cannot be converted by permuting eight slots."
        )


def _check_convention(family_joints):
    if tuple(family_joints) != (0, 2, 4):
        raise ValueError("Nova2 analytic roots require the (0,2,4) legacy API marker, not arbitrary sign joints")


def branch_factors_from_q(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape[-1:] != (6,):
        raise ValueError(f"Nova2 branches require six joint angles, got {q.shape}")
    q = (q + np.pi) % (2 * np.pi) - np.pi
    shoulder = (.280 * np.sin(q[..., 1]) + .22501 * np.sin(q[..., 1] + q[..., 2])
                + .120 * np.sin(q[..., 1] + q[..., 2] + q[..., 3]))
    return np.stack((shoulder, np.sin(q[..., 2]), np.sin(q[..., 4])), axis=-1)


def branch_ids_from_q(q, family_joints=(0, 2, 4)):
    _check_convention(family_joints)
    factors = branch_factors_from_q(q)
    regular = np.all(np.isfinite(factors), axis=-1) & np.all(
        np.abs(factors) > [SHOULDER_TOL, SINE_TOL, SINE_TOL], axis=-1)
    bits = factors > 0
    ids = (bits[..., 0].astype(np.int64) << 2) | (bits[..., 1].astype(np.int64) << 1) | bits[..., 2]
    return np.where(regular, ids, -1)


def branch_family_id_from_q(q, family_joints=(0, 2, 4)):
    """Return 0..7 for a regular analytic root, or -1 at a degenerate root."""
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    return int(branch_ids_from_q(q, family_joints))


def regular_branch_labels(qs, family_joints=(0, 2, 4)):
    qs = np.asarray(qs, dtype=np.float64).reshape(-1, 6)
    labels = branch_ids_from_q(qs, family_joints)
    return np.unique(labels[labels >= 0])
