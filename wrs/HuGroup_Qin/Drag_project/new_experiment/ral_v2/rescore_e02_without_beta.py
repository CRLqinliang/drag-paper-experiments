"""Add j_esdp_without_beta to existing RAL-E02 rows (soft-only, no hard re-verify).

Candidates are recovered by regenerating the historical amplitude pool and
looking up each stored candidate_hash (selection order may differ across
generator versions).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config, se2_hash
from new_experiment.common.workspace_bounds import se2_in_bounds
from new_experiment.core.bspline import (
    fit_initial_spline,
    path_self_intersects_xy,
    resample_once,
)
from new_experiment.core.ebm_bridge import (
    load_calibrated_runtime,
    load_grasp_features,
    make_local_cost_fn,
)
from new_experiment.core.mode_index import ModeIndex
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2 import GAMMA_E_PROPOSED
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.hash_utils import file_sha1
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.run_e02_surrogate import _ordered_task_ids, _soft_scores
from new_experiment.ral_v2.stretch import stretch_ratio

ensure_pythonpath()

# Historical amplitude grids used across E02 generator revisions.
_AMPLITUDE_GRIDS = (
    np.geomspace(1e-4, 1.5, 64),
    np.geomspace(5e-3, 3.0, 28),
    np.geomspace(1e-4, 2.5, 80),
)


def _amplitude_grid_for_rows(rows: list[dict]) -> np.ndarray:
    amps = sorted(
        {
            float(r["candidate_meta"]["amplitude"])
            for r in rows
            if "amplitude" in r.get("candidate_meta", {})
        }
    )
    if not amps:
        return np.unique(np.concatenate(_AMPLITUDE_GRIDS))
    chosen = []
    for grid in _AMPLITUDE_GRIDS:
        hit = sum(any(abs(a - float(x)) < 1e-9 for x in grid) for a in amps)
        if hit:
            chosen.append(grid)
    if not chosen:
        return np.asarray(amps, dtype=np.float64)
    return np.unique(np.concatenate(chosen))


def _pool_by_hash(
    se2_line: np.ndarray,
    cfg,
    *,
    object_radius: float,
    seed: int,
    amplitudes: np.ndarray,
    max_direction_trial: int,
    need_hashes: set[str],
    strict: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rcfg = make_repair_config(cfg)
    n_ctrl = int(rcfg.n_ctrl)
    c0 = fit_initial_spline(se2_line, n_ctrl, degree=int(rcfg.degree))
    reference = resample_once(c0, **rcfg.resample_kwargs, degree=int(rcfg.degree))
    by_hash = {
        se2_hash(reference.se2): (reference.se2, reference.s_values),
    }
    if need_hashes <= set(by_hash):
        return by_hash

    rng = np.random.default_rng(seed)
    n_int = n_ctrl - 2
    stretch_max = float(cfg.stretch_max)
    # Extra trials beyond recorded max; historical runs used up to ~600–2000.
    n_trials = max(int(max_direction_trial) + 1, 600)
    for _direction_trial in range(n_trials):
        direction_scaled = rng.normal(size=(n_int, 3))
        norm = float(np.linalg.norm(direction_scaled))
        if norm < 1e-12:
            continue
        direction_scaled /= norm
        direction = direction_scaled.copy()
        direction[:, 2] /= float(object_radius)
        for amplitude in amplitudes:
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
            stretch = float(
                stretch_ratio(proposal.se2, se2_line, object_radius)
            )
            if stretch > stretch_max + 1e-12 or stretch <= 1.0 + 1e-6:
                continue
            h = se2_hash(proposal.se2)
            if h not in by_hash:
                by_hash[h] = (proposal.se2, proposal.s_values)
        if need_hashes <= set(by_hash):
            break
    missing = need_hashes - set(by_hash)
    if missing and strict:
        raise RuntimeError(
            f"could not recover {len(missing)} candidate hashes; "
            f"examples={sorted(missing)[:3]}"
        )
    return by_hash


def rescore_object(object_id: str, *, gamma_e: float = GAMMA_E_PROPOSED) -> Path:
    cfg_path = Path(
        f"new_experiment/configs/experiment_ral_v2_{object_id}.yaml"
    )
    cfg = load_config(str(cfg_path), data_mode="full")
    go_ckpt = str(getattr(cfg.paths, "grasp_only_checkpoint", "") or "")
    if not go_ckpt or not Path(go_ckpt).is_file():
        raise FileNotFoundError(
            f"{object_id}: missing grasp_only_checkpoint {go_ckpt!r}"
        )

    spec = get_object(object_id)
    manifest = load_grasp_manifest(object_id)
    cohorts = json.loads((RAL_V2_ROOT / object_id / "cohorts.json").read_text())
    task_ids = _ordered_task_ids(
        cohorts, ("diagnostic_calibration", "diagnostic_test")
    )
    subset_idxs = list(manifest["G20_indices"])
    K = len(subset_idxs)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    rcfg = make_repair_config(cfg)
    bank = RAL_V2_ROOT / object_id / "straight_bank"
    rows_path = RAL_V2_ROOT / object_id / "results/RAL_E02/e02_candidates.jsonl"
    meta_path = RAL_V2_ROOT / object_id / "results/RAL_E02/e02_run_meta.json"

    rows = [
        json.loads(line)
        for line in rows_path.read_text().splitlines()
        if line.strip()
    ]
    by_eid: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_eid[row["endpoint_id"]].append(row)
    for eid in by_eid:
        by_eid[eid].sort(key=lambda r: int(r["candidate_i"]))

    missing = [eid for eid in task_ids if eid not in by_eid]
    if missing:
        raise RuntimeError(f"{object_id}: missing E02 rows for {missing[:3]}")

    fallback_amplitudes = _amplitude_grid_for_rows(rows)
    max_dt = max(
        (
            int(r["candidate_meta"]["direction_trial"])
            for r in rows
            if "direction_trial" in r.get("candidate_meta", {})
        ),
        default=0,
    )

    go_rt, go_h, go_t = load_calibrated_runtime(
        go_ckpt, torch.device(cfg.device)
    )
    grasp_feat = torch.as_tensor(
        load_grasp_features(str(spec.grasp_fps40_path)), dtype=torch.float32
    )[subset_idxs]

    out_rows: list[dict] = []
    for ti, eid in enumerate(task_ids):
        task_rows = by_eid[eid]
        npz = dict(np.load(bank / f"{eid}.npz", allow_pickle=False))
        se2_line = np.asarray(npz["se2"], dtype=np.float64)
        pos0 = torch.as_tensor(npz["pos0"], dtype=torch.float32)
        rot0 = torch.as_tensor(npz["rot0"], dtype=torch.float32)
        need = {r["candidate_hash"] for r in task_rows}
        task_amps = sorted(
            {
                float(r["candidate_meta"]["amplitude"])
                for r in task_rows
                if "amplitude" in r.get("candidate_meta", {})
            }
        )
        amplitudes = (
            np.asarray(task_amps, dtype=np.float64)
            if task_amps
            else fallback_amplitudes
        )
        by_hash = _pool_by_hash(
            se2_line,
            cfg,
            object_radius=float(spec.object_radius),
            seed=int(cfg.seed) + 1000 * ti,
            amplitudes=amplitudes,
            max_direction_trial=max_dt,
            need_hashes=need,
        )
        go_fn = make_local_cost_fn(
            go_rt, grasp_feat, list(range(K)), pos0, rot0, go_h, go_t,
            gamma_e=float(gamma_e),
        )
        for row in task_rows:
            se2, s_values = by_hash[row["candidate_hash"]]
            soft = _soft_scores(se2, s_values, go_fn, mode_index, rcfg)
            row = dict(row)
            row["j_esdp_without_beta"] = float(soft["j_esdp"])
            out_rows.append(row)
        print(
            f"[{ti + 1}/{len(task_ids)}] {eid[:8]} "
            f"n={len(task_rows)}",
            flush=True,
        )

    bak = rows_path.with_suffix(".jsonl.bak_before_without_beta")
    if not bak.exists():
        bak.write_text(rows_path.read_text())
    rows_path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in out_rows)
    )
    meta = json.loads(meta_path.read_text())
    meta["grasp_only_checkpoint"] = go_ckpt
    meta["grasp_only_checkpoint_hash"] = file_sha1(go_ckpt)
    meta["without_beta_rescore"] = {
        "gamma_e": float(gamma_e),
        "n_rows": len(out_rows),
        "amplitude_grid_size": int(len(amplitudes)),
        "max_direction_trial": int(max_dt),
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return rows_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--gamma-e", type=float, default=GAMMA_E_PROPOSED)
    args = ap.parse_args()
    print("wrote", rescore_object(args.object_id, gamma_e=args.gamma_e))


if __name__ == "__main__":
    main()
