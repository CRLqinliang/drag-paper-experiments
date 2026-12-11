"""Deterministic, cross-object-matched compact candidates for RAL-E02."""
from __future__ import annotations

import numpy as np
import torch

from new_experiment.common.config import ExperimentConfig
from new_experiment.common.pool_utils import CandidateBundle, make_repair_config, se2_hash
from new_experiment.common.workspace_bounds import se2_in_bounds
from new_experiment.core.bspline import (
    fit_initial_spline,
    path_self_intersects_xy,
    resample_once,
)
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.stretch import stretch_ratio


STRETCH_FRACS = (0.2, 0.4, 0.6, 0.8, 1.0)
CANDIDATES_PER_TARGET = 6
TARGET_TOLERANCE = 0.010
MAX_MATCH_TOLERANCE = 0.025
POOL_DIRECTION_TRIALS = 1600
AMPLITUDES = np.geomspace(5e-3, 3.0, 28)


def stretch_targets(stretch_max: float) -> tuple[float, ...]:
    span = float(stretch_max) - 1.0
    return tuple(round(1.0 + span * f, 6) for f in STRETCH_FRACS)


def protocol_meta(cfg: ExperimentConfig, object_radius: float) -> dict:
    rcfg = make_repair_config(cfg)
    targets = stretch_targets(float(cfg.stretch_max))
    meta = {
        "name": "ral_e02_compact_stretch_matched_v3",
        "n_ctrl": int(rcfg.n_ctrl),
        "degree": int(rcfg.degree),
        "stretch_max": float(cfg.stretch_max),
        "stretch_targets": list(targets),
        "candidates_per_target": CANDIDATES_PER_TARGET,
        "target_tolerance": TARGET_TOLERANCE,
        "reject_self_intersection": True,
        "object_radius": float(object_radius),
        "resample": dict(rcfg.resample_kwargs),
    }
    meta["candidate_protocol_hash"] = stable_hash(meta)
    return meta


def generate_compact_candidates(
    initial_se2: np.ndarray,
    cfg: ExperimentConfig,
    *,
    object_radius: float,
    seed: int,
    strict: bool = True,
) -> CandidateBundle | None:
    rcfg = make_repair_config(cfg)
    n_ctrl = int(rcfg.n_ctrl)
    c0 = fit_initial_spline(initial_se2, n_ctrl, degree=int(rcfg.degree))
    if int(c0.shape[0]) != n_ctrl:
        raise ValueError(
            f"requested n_ctrl={n_ctrl}, fitted={c0.shape[0]}, "
            f"waypoints={initial_se2.shape[0]}"
        )

    reference = resample_once(c0, **rcfg.resample_kwargs, degree=int(rcfg.degree))
    s_ref = float(stretch_ratio(reference.se2, initial_se2, object_radius))
    if s_ref > 1.0 + TARGET_TOLERANCE:
        raise ValueError(f"reference stretch {s_ref:.6f} is not straight")
    if path_self_intersects_xy(reference.se2):
        raise ValueError("reference path self-intersects")
    if not se2_in_bounds(reference.se2):
        raise ValueError("reference path leaves EBM workspace")

    n_int = n_ctrl - 2
    rng = np.random.default_rng(seed)
    stretch_max = float(cfg.stretch_max)
    targets = stretch_targets(stretch_max)

    def _pool_covers(pool_items: list[dict]) -> bool:
        used_local: set[int] = set()
        for target in reversed(targets):
            ranked = sorted(
                (
                    (abs(float(item["stretch"]) - float(target)), i)
                    for i, item in enumerate(pool_items)
                    if i not in used_local
                ),
                key=lambda t: (t[0], t[1]),
            )
            taken = 0
            for err, idx in ranked:
                if err > MAX_MATCH_TOLERANCE:
                    break
                used_local.add(idx)
                taken += 1
                if taken == CANDIDATES_PER_TARGET:
                    break
            if taken != CANDIDATES_PER_TARGET:
                return False
        return True

    pool = []
    seen = {se2_hash(reference.se2)}
    for direction_trial in range(POOL_DIRECTION_TRIALS):
        direction_scaled = rng.normal(size=(n_int, 3))
        norm = float(np.linalg.norm(direction_scaled))
        if norm < 1e-12:
            continue
        direction_scaled /= norm
        direction = direction_scaled.copy()
        direction[:, 2] /= float(object_radius)
        for amplitude in AMPLITUDES:
            delta = float(amplitude) * direction
            ctrl = c0.copy()
            ctrl[1:-1] += delta
            proposal = resample_once(
                ctrl, **rcfg.resample_kwargs, degree=int(rcfg.degree)
            )
            if not se2_in_bounds(proposal.se2):
                continue
            if path_self_intersects_xy(proposal.se2):
                continue
            stretch = float(stretch_ratio(proposal.se2, initial_se2, object_radius))
            # Top target equals stretch_max. Admit up to stretch_max + match
            # tolerance so that bin is two-sided; a cap at stretch_max keeps
            # only (stretch_max - tol, stretch_max] and drops the task.
            if (
                stretch > stretch_max + MAX_MATCH_TOLERANCE + 1e-12
                or stretch <= 1.0 + 1e-6
            ):
                continue
            candidate_hash = se2_hash(proposal.se2)
            if candidate_hash in seen:
                continue
            seen.add(candidate_hash)
            pool.append({
                "se2": proposal.se2,
                "s_values": proposal.s_values,
                "delta": delta,
                "stretch": stretch,
                "amplitude": float(amplitude),
                "direction_trial": direction_trial,
                "candidate_hash": candidate_hash,
            })
        if (direction_trial + 1) % 20 == 0 and _pool_covers(pool):
            break

    se2_list = [reference.se2]
    s_values = [reference.s_values]
    deltas = [torch.zeros(n_int, 3, dtype=torch.float64)]
    meta = [{
        "source": "reference",
        "stretch_target": 1.0,
        "stretch": s_ref,
        "candidate_hash": se2_hash(reference.se2),
    }]
    used = set()

    # Fill harder (higher) stretch targets first so scarce high-stretch samples
    # are not consumed by nearby lower targets.
    for target in reversed(targets):
        ranked = [
            (abs(float(item["stretch"]) - float(target)), i, item)
            for i, item in enumerate(pool)
            if i not in used
        ]
        ranked.sort(key=lambda t: (t[0], t[1]))
        chosen = []
        for err, idx, item in ranked:
            if err > MAX_MATCH_TOLERANCE:
                break
            chosen.append((err, idx, item))
            if len(chosen) == CANDIDATES_PER_TARGET:
                break
        if len(chosen) != CANDIDATES_PER_TARGET:
            msg = (
                f"generated {len(chosen)}/{CANDIDATES_PER_TARGET} candidates "
                f"for target stretch {target} from pool={len(pool)} "
                f"max_pool_stretch="
                f"{(max((p['stretch'] for p in pool), default=0.0)):.3f}"
            )
            if strict:
                raise RuntimeError(msg)
            print(f"[e02_candidates] skip: {msg}", flush=True)
            return None
        for err, idx, item in chosen:
            used.add(idx)
            se2_list.append(item["se2"])
            s_values.append(item["s_values"])
            deltas.append(torch.as_tensor(item["delta"], dtype=torch.float64))
            meta.append({
                "source": (
                    "stretch_matched"
                    if err <= TARGET_TOLERANCE + 1e-12
                    else "stretch_matched_relaxed"
                ),
                "stretch_target": float(target),
                "stretch": float(item["stretch"]),
                "amplitude": item["amplitude"],
                "direction_trial": item["direction_trial"],
                "match_tol": float(err),
                "candidate_hash": item["candidate_hash"],
            })

    # Keep meta order: reference, then targets low->high for readability.
    order = [0]
    for target in targets:
        idxs = [
            i for i, m in enumerate(meta)
            if i > 0 and m.get("stretch_target") == float(target)
        ]
        order.extend(idxs)
    se2_list = [se2_list[i] for i in order]
    s_values = [s_values[i] for i in order]
    deltas = [deltas[i] for i in order]
    meta = [meta[i] for i in order]

    return CandidateBundle(
        se2_list=se2_list,
        s_values=s_values,
        deltas=deltas,
        meta=meta,
        ctrl0=torch.as_tensor(c0, dtype=torch.float64),
    )
