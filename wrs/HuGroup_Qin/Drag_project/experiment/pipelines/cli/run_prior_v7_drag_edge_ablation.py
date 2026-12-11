"""Collect drag-edge oracle ablation scores on the frozen prior-v7 pool.

For each regenerated common-pool candidate this CLI computes:
  - J_full: HG-DP with exact ``valid`` + seeded-live ``drag_valid``
  - J_node: HG-DP with the same ``valid`` but all drag edges open
  - J_esdp: current prior SoftDP (EBM node costs only)
  - J_esdp_edge: SoftDP + hard mask of extra failed drag edges only

Masks are cached per task under ``out_dir/masks/`` so live IK need not be
repeated on resume. Existing ``test_pools.json`` is never overwritten.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiment.pipelines.cli.run_prior_v7_common_pool import (
    _cfg_from_manifest,
    _load_calibration,
    _task_loader,
)
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.hgdp import hgdp_verify
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.prior_v7_pool import generate_dual_scale_random_candidates
from experiment.protocol_v2.prior_v7_protocol import PriorV7Manifest
from experiment.protocol_v2.proposal import compute_j_pr
from experiment.protocol_v2.repair_v2 import verify_se2_with_inputs
from experiment.protocol_v2.softdp import (
    local_cost_normalized,
    two_stage_softdp_fast,
    two_stage_softdp_fast_hard_masked,
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="prior-v7 drag-edge oracle ablation")
    p.add_argument("--base_config", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--pools", default=None, help="frozen test_pools.json for J_full checks")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--max_tasks", type=int, default=None, help="optional pilot cap")
    p.add_argument("--tasks_per_worker", type=int, default=1)
    p.add_argument("--j_atol", type=float, default=1e-4, help="abs tol vs frozen J_full")
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_worker_task_ids", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_out_file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_seed_offset", type=int, default=0, help=argparse.SUPPRESS)
    return p


def _pack_bool(mask: np.ndarray) -> bytes:
    return np.packbits(np.asarray(mask, dtype=bool).reshape(-1)).tobytes()


def _unpack_bool(blob: bytes, shape: tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(shape))
    bits = np.unpackbits(np.frombuffer(blob, dtype=np.uint8))[:n]
    return bits.astype(bool).reshape(shape)


def _save_task_masks(path: Path, rows: list[dict]) -> None:
    """Compact per-candidate bitmasks + shapes for resume without live IK."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n": len(rows),
        "valid_shapes": [list(r["valid_shape"]) for r in rows],
        "drag_shapes": [list(r["drag_shape"]) for r in rows],
        "valid_bits": [r["valid_bits"] for r in rows],
        "drag_bits": [r["drag_bits"] for r in rows],
    }
    # Store bit blobs as uint8 arrays in npz.
    np.savez_compressed(
        path,
        n=np.asarray([payload["n"]], dtype=np.int64),
        valid_shapes=np.asarray(payload["valid_shapes"], dtype=np.int64),
        drag_shapes=np.asarray(payload["drag_shapes"], dtype=np.int64),
        **{f"valid_{i}": np.frombuffer(b, dtype=np.uint8) for i, b in enumerate(payload["valid_bits"])},
        **{f"drag_{i}": np.frombuffer(b, dtype=np.uint8) for i, b in enumerate(payload["drag_bits"])},
    )


def _load_task_masks(path: Path) -> list[tuple[np.ndarray, np.ndarray]] | None:
    if not path.is_file():
        return None
    z = np.load(path, allow_pickle=False)
    n = int(z["n"][0])
    out = []
    for i in range(n):
        vshape = tuple(int(x) for x in z["valid_shapes"][i])
        dshape = tuple(int(x) for x in z["drag_shapes"][i])
        valid = _unpack_bool(z[f"valid_{i}"].tobytes(), vshape)
        drag = _unpack_bool(z[f"drag_{i}"].tobytes(), dshape)
        out.append((valid, drag))
    return out


def _action_matrix_fn(mode_index: ModeIndex):
    def fn(mu_rg, mu_sw):
        return action_matrix(mode_index, float(mu_rg), float(mu_sw), dtype=torch.float64)
    return fn


def _score_candidate(
    *,
    se2: np.ndarray,
    s_vals: np.ndarray,
    delta: torch.Tensor,
    ctrl0: torch.Tensor,
    local_cost_fn,
    mode_index: ModeIndex,
    action_mat: torch.Tensor,
    weights,
    cfg,
    valid: torch.Tensor,
    drag_valid: torch.Tensor,
    frozen_j_full: float | None,
    j_atol: float,
) -> dict:
    # SoftDP scores from EBM costs.
    p_bar = torch.as_tensor(se2, dtype=torch.float64)
    c = local_cost_fn(p_bar)
    c_bar = local_cost_normalized(c, c.shape[0])
    j_esdp, _ = two_stage_softdp_fast(
        c_bar, mode_index, cfg.lambda_rg, cfg.lambda_sw, weights.t_s,
    )
    j_esdp_edge, _ = two_stage_softdp_fast_hard_masked(
        c_bar, mode_index, cfg.lambda_rg, cfg.lambda_sw, weights.t_s,
        valid=valid, drag_valid=drag_valid, edge_fail_only=True,
    )
    # Also keep the production wrapper score for provenance (same SoftDP path).
    _, terms = compute_j_pr(
        p_bar, s_vals, local_cost_fn, action_mat, ctrl0, delta, weights,
        mode_index=mode_index, lambda_rg=cfg.lambda_rg, lambda_sw=cfg.lambda_sw,
    )

    h_full = hgdp_verify(
        valid, drag_valid, mode_index, _action_matrix_fn(mode_index),
        mu_rg=cfg.mu_rg, mu_sw=cfg.mu_sw, t_h=cfg.t_h,
        lambda_rg=cfg.lambda_rg, lambda_sw=cfg.lambda_sw,
        compute_path_width=False,
    )
    drag_open = torch.ones_like(drag_valid)
    h_node = hgdp_verify(
        valid, drag_open, mode_index, _action_matrix_fn(mode_index),
        mu_rg=cfg.mu_rg, mu_sw=cfg.mu_sw, t_h=cfg.t_h,
        lambda_rg=cfg.lambda_rg, lambda_sw=cfg.lambda_sw,
        compute_path_width=False,
    )

    j_full = float(h_full.j_shgdp)
    j_node = float(h_node.j_shgdp)
    if frozen_j_full is not None and math.isfinite(frozen_j_full) and math.isfinite(j_full):
        if abs(j_full - float(frozen_j_full)) > float(j_atol):
            raise RuntimeError(
                f"J_full mismatch vs frozen pool: got {j_full}, expected {frozen_j_full}"
            )
    elif frozen_j_full is not None:
        # Both non-finite (failed) is OK; mixed is not.
        if math.isfinite(frozen_j_full) != math.isfinite(j_full):
            raise RuntimeError(
                f"hard_pass mismatch vs frozen pool: got finite={math.isfinite(j_full)}, "
                f"expected finite={math.isfinite(frozen_j_full)}"
            )

    s_full = math.exp(float(h_full.log_s_h)) if math.isfinite(h_full.log_s_h) else 0.0
    s_node = math.exp(float(h_node.log_s_h)) if math.isfinite(h_node.log_s_h) else 0.0
    retention = (s_full / s_node) if s_node > 0.0 else float("nan")
    delta_j = (
        j_full - j_node
        if math.isfinite(j_full) and math.isfinite(j_node)
        else float("nan")
    )

    valid_np = valid.detach().cpu().numpy().astype(bool)
    drag_np = drag_valid.detach().cpu().numpy().astype(bool)
    n_edge_fail = int((valid_np[:-1] & valid_np[1:] & (~drag_np)).sum())
    n_drag_support = int(drag_np.sum())
    n_valid = int(valid_np.sum())

    return {
        "j_full": j_full,
        "j_node": j_node,
        "j_esdp": float(j_esdp.item()),
        "j_esdp_edge": float(j_esdp_edge.item()),
        "j_esdp_wrapper": float(terms.j_sdp),
        "j_pos": float(terms.j_pos),
        "hard_pass_full": bool(h_full.hard_pass),
        "hard_pass_node": bool(h_node.hard_pass),
        "log_s_h_full": float(h_full.log_s_h),
        "log_s_h_node": float(h_node.log_s_h),
        "edge_mass_retention": float(retention),
        "delta_j_edge": float(delta_j),
        "n_valid_modes": n_valid,
        "n_drag_support": n_drag_support,
        "n_edge_fail_despite_valid_endpoints": n_edge_fail,
        "valid_shape": list(valid_np.shape),
        "drag_shape": list(drag_np.shape),
        "valid_bits": _pack_bool(valid_np),
        "drag_bits": _pack_bool(drag_np),
    }


def _run_one_task(
    *,
    runner,
    manifest: PriorV7Manifest,
    weights,
    cfg,
    task_id: str,
    seed: int,
    h_e: float,
    t_e: float,
    frozen_pool_entries: list[dict] | None,
    mask_path: Path,
    j_atol: float,
) -> dict:
    grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, task_id)
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    action_mat = action_matrix(mode_index, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64)
    local_cost_fn = make_local_cost_fn(
        runner.fa_rt, runner.gf_cpu, grasp_ids, pos0, rot0, h_e, t_e,
    )
    se2s, s_values, deltas, ctrl0, meta = generate_dual_scale_random_candidates(
        initial_se2, cfg,
        perturb_scales=manifest.perturb_scales,
        n_random_per_scale=manifest.n_random_per_scale,
        seed=seed,
    )
    if frozen_pool_entries is not None and len(frozen_pool_entries) != len(se2s):
        raise RuntimeError(
            f"{task_id}: regenerated {len(se2s)} candidates, frozen pool has "
            f"{len(frozen_pool_entries)}"
        )

    cached = _load_task_masks(mask_path)
    rows_out: list[dict] = []
    mask_rows: list[dict] = []
    for i, (se2, s_vals, delta) in enumerate(zip(se2s, s_values, deltas)):
        frozen_j = None
        if frozen_pool_entries is not None:
            frozen_j = float(frozen_pool_entries[i]["j_shgdp"])
        if cached is not None:
            valid_np, drag_np = cached[i]
            valid = torch.as_tensor(valid_np)
            drag = torch.as_tensor(drag_np)
        else:
            hres, inputs = verify_se2_with_inputs(
                runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids,
                se2, pos0, rot0, mode_index, cfg, drag_edge_mode="seeded_live",
            )
            del hres  # recompute via hgdp_verify below for a single code path
            valid = inputs.valid
            drag = inputs.drag_valid
        scored = _score_candidate(
            se2=se2, s_vals=s_vals, delta=delta, ctrl0=ctrl0,
            local_cost_fn=local_cost_fn, mode_index=mode_index, action_mat=action_mat,
            weights=weights, cfg=cfg, valid=valid, drag_valid=drag,
            frozen_j_full=frozen_j, j_atol=j_atol,
        )
        mask_rows.append({
            "valid_shape": scored["valid_shape"],
            "drag_shape": scored["drag_shape"],
            "valid_bits": scored["valid_bits"],
            "drag_bits": scored["drag_bits"],
        })
        # Drop raw bit blobs from the JSON row.
        row = {
            "proposal_id": f"{task_id}_p{i}",
            "source": str(meta[i]["source"]),
            "perturb_std": float(meta[i]["perturb_std"]),
            **{k: v for k, v in scored.items() if k not in ("valid_bits", "drag_bits")},
        }
        rows_out.append(row)

    if cached is None:
        _save_task_masks(mask_path, mask_rows)

    return {
        "task_id": task_id,
        "seed": int(seed),
        "n_candidates": len(rows_out),
        "candidates": rows_out,
    }


def _run_worker(args) -> None:
    from experiment.lib.core.config import load_experiment_config
    from experiment.pipelines.experiments.bo_common import BORunner

    manifest = PriorV7Manifest.load(Path(args.manifest))
    pools_path = Path(args.pools or (Path(args.manifest).parent / "common_pool" / "test_pools.json"))
    frozen_by_tid = {}
    if pools_path.is_file():
        for task in json.loads(pools_path.read_text()):
            frozen_by_tid[str(task["task_id"])] = list(task.get("pool") or [])

    exp_cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        exp_cfg.device = args.device
    runner = BORunner(
        exp_cfg, manifest.cache_path,
        family_aware_checkpoint=manifest.family_aware_checkpoint,
    )
    h_e, t_e = _load_calibration(manifest.family_aware_checkpoint, runner.fa_rt.device)
    weights, cfg = _cfg_from_manifest(manifest, runner)

    out_dir = Path(args.out_dir)
    mask_dir = out_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    task_ids = json.loads(args._worker_task_ids)
    done = []
    for i, tid in enumerate(task_ids):
        t0 = time.perf_counter()
        seed = manifest.seed + int(args._worker_seed_offset) + i
        result = _run_one_task(
            runner=runner, manifest=manifest, weights=weights, cfg=cfg,
            task_id=tid, seed=seed, h_e=h_e, t_e=t_e,
            frozen_pool_entries=frozen_by_tid.get(tid),
            mask_path=mask_dir / f"{tid}.npz",
            j_atol=float(args.j_atol),
        )
        done.append(result)
        Path(args._worker_out_file).write_text(json.dumps(done))
        print(
            f"[drag_edge_ablation] {i+1}/{len(task_ids)} {tid} "
            f"{time.perf_counter()-t0:.1f}s n={result['n_candidates']}",
            flush=True,
        )


def _spawn(args, task_ids: list[str], out_dir: Path) -> list[dict]:
    results_by_tid: dict[str, dict] = {}
    remaining = list(task_ids)
    batch_num = 0
    seed_offset = 0
    while remaining:
        batch = remaining[: args.tasks_per_worker]
        batch_num += 1
        out_file = out_dir / f"_batch{batch_num}.json"
        if out_file.exists():
            try:
                prev = json.loads(out_file.read_text())
                if len(prev) == len(batch) and all(r.get("task_id") in batch for r in prev):
                    for r in prev:
                        results_by_tid[r["task_id"]] = r
                    seed_offset += len(prev)
                    remaining = remaining[len(prev):]
                    print(f"[drag_edge_ablation] resume skip batch {batch_num}", flush=True)
                    continue
            except Exception:
                pass
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_prior_v7_drag_edge_ablation",
            "--base_config", args.base_config,
            "--manifest", args.manifest,
            "--out_dir", str(out_dir),
            "--tasks_per_worker", str(args.tasks_per_worker),
            "--j_atol", str(args.j_atol),
            "--_worker",
            "--_worker_task_ids", json.dumps(batch),
            "--_worker_out_file", str(out_file),
            "--_worker_seed_offset", str(seed_offset),
        ]
        if args.pools:
            cmd += ["--pools", args.pools]
        if args.device:
            cmd += ["--device", args.device]
        print(f"[drag_edge_ablation] spawn batch {batch_num}: {batch}", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            raise SystemExit(f"worker batch {batch_num} failed rc={rc}")
        batch_results = json.loads(out_file.read_text()) if out_file.exists() else []
        for r in batch_results:
            results_by_tid[r["task_id"]] = r
        n_done = len(batch_results)
        seed_offset += n_done
        remaining = remaining[n_done:]
    return [results_by_tid[tid] for tid in task_ids]


def main() -> None:
    args = _parser().parse_args()
    if args._worker:
        _run_worker(args)
        return

    manifest = PriorV7Manifest.load(Path(args.manifest))
    out_dir = Path(
        args.out_dir
        or (Path(args.manifest).parent / "exp2_drag_edge_ablation")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    task_ids = list(manifest.test_task_ids)
    if args.max_tasks is not None:
        task_ids = task_ids[: int(args.max_tasks)]

    t0 = time.perf_counter()
    results = _spawn(args, task_ids, out_dir)
    out_path = out_dir / ("pilot_scores.json" if args.max_tasks else "scores.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    n_cand = sum(int(r["n_candidates"]) for r in results)
    print(json.dumps({
        "out": str(out_path),
        "n_tasks": len(results),
        "n_candidates": n_cand,
        "elapsed_s": time.perf_counter() - t0,
    }, indent=2))


if __name__ == "__main__":
    main()
