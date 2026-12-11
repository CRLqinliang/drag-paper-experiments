"""Add sequence-calibrated soft scores to existing RAL-E02 rows.

Hard labels and candidate geometry are reused. Only FA/GO local costs
are shifted by HSEQ_MARGIN_OFFSET * t_e.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features, make_local_cost_fn
from new_experiment.core.mode_index import ModeIndex
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2 import GAMMA_E_PROPOSED
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.rescore_e02_without_beta import (
    _amplitude_grid_for_rows,
    _pool_by_hash,
)
from new_experiment.ral_v2.run_e02_surrogate import _ordered_task_ids, _soft_scores

ensure_pythonpath()

HSEQ_MARGIN_OFFSET = 0.8
HSEQ_KEYS = (
    "j_esdp_hseq",
    "j_pos_hseq",
    "j_best_hseq",
    "j_esdp_without_beta_hseq",
)


def _hseq_h(h_e: float, t_e: float) -> float:
    return float(h_e) - HSEQ_MARGIN_OFFSET * float(t_e)


def _task_done(rows: list[dict]) -> bool:
    return all(all(k in r for k in HSEQ_KEYS) for r in rows)


def rescore_object(object_id: str, *, gamma_e: float = GAMMA_E_PROPOSED) -> Path:
    cfg = load_config(
        f"new_experiment/configs/experiment_ral_v2_{object_id}.yaml",
        data_mode="full",
    )
    meta_path = RAL_V2_ROOT / object_id / "results/RAL_E02/e02_run_meta.json"
    meta = json.loads(meta_path.read_text())
    cfg = replace(cfg, stretch_max=float(meta["candidate_protocol"]["stretch_max"]))
    go_ckpt = str(getattr(cfg.paths, "grasp_only_checkpoint", "") or "")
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

    fa_rt, h_e, t_e = load_calibrated_runtime(
        cfg.paths.family_aware_checkpoint, torch.device(cfg.device)
    )
    go_rt, go_h, go_t = load_calibrated_runtime(
        go_ckpt, torch.device(cfg.device)
    )
    grasp_feat = torch.as_tensor(
        load_grasp_features(str(spec.grasp_fps40_path)), dtype=torch.float32
    )[subset_idxs]
    fa_h = _hseq_h(h_e, t_e)
    go_h_hseq = _hseq_h(go_h, go_t)

    bak = rows_path.with_suffix(".jsonl.bak_before_hseq")
    if not bak.exists():
        bak.write_text(rows_path.read_text())

    n_done = sum(1 for eid in task_ids if _task_done(by_eid[eid]))
    print(f"{object_id}: {n_done}/{len(task_ids)} tasks already hseq-scored", flush=True)

    for ti, eid in enumerate(task_ids):
        task_rows = by_eid[eid]
        if _task_done(task_rows):
            print(f"[{ti + 1}/{len(task_ids)}] {eid[:8]} skip", flush=True)
            continue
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
            max_direction_trial=3000,
            need_hashes=need,
        )
        fa_fn = make_local_cost_fn(
            fa_rt, grasp_feat, list(range(K)), pos0, rot0, fa_h, t_e,
            gamma_e=float(gamma_e),
        )
        go_fn = make_local_cost_fn(
            go_rt, grasp_feat, list(range(K)), pos0, rot0, go_h_hseq, go_t,
            gamma_e=float(gamma_e),
        )
        scored = []
        with torch.no_grad():
            for row in task_rows:
                se2, s_values = by_hash[row["candidate_hash"]]
                fa = _soft_scores(se2, s_values, fa_fn, mode_index, rcfg)
                go = _soft_scores(se2, s_values, go_fn, mode_index, rcfg)
                row = dict(row)
                row["j_esdp_hseq"] = float(fa["j_esdp"])
                row["j_pos_hseq"] = float(fa["j_pos"])
                row["j_best_hseq"] = float(fa["j_best"])
                row["j_esdp_without_beta_hseq"] = float(go["j_esdp"])
                scored.append(row)
        by_eid[eid] = scored
        ordered = [r for eid2 in task_ids for r in by_eid[eid2]]
        rows_path.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in ordered)
        )
        print(f"[{ti + 1}/{len(task_ids)}] {eid[:8]} n={len(scored)}", flush=True)

    meta = json.loads(meta_path.read_text())
    meta["hseq_rescore"] = {
        "gamma_e": float(gamma_e),
        "hseq_margin_offset": HSEQ_MARGIN_OFFSET,
        "n_rows": sum(len(by_eid[eid]) for eid in task_ids),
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
