"""Persistent CPU pool for H=11-110 hard verifies. Does not write results."""
from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np
import torch

from new_experiment.core.mode_index import ModeIndex
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest

ensure_pythonpath()

_W: dict = {}


def workers_from_env() -> int:
    return max(0, int(os.environ.get("ANYTIME_WORKERS", "8")))


def _pin_cpu() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _init_worker(spec: dict) -> None:
    _pin_cpu()
    oid = spec["object_id"]
    robot, obj_cmodel, grasp_all, _, _, _ = _load_robot_and_object(oid)
    subset = list(load_grasp_manifest(oid)[f"{spec['subset']}_indices"])
    grasp_ids = list(range(len(subset)))
    _W["env"] = {
        "robot": robot,
        "obj_cmodel": obj_cmodel,
        "grasp_by_id": {i: grasp_all[g] for i, g in enumerate(subset)},
        "grasp_ids": grasp_ids,
        "mode_index": ModeIndex(num_grasps=len(grasp_ids), num_families=8),
    }


def _worker_verify(item: tuple) -> dict:
    from new_experiment.ral_v2.refinement_run import _verify_dual_lambda
    cid, se2, pos0, rot0, rcfg, cache_epoch = item
    if _W.get("cache_epoch") != cache_epoch:
        from new_experiment.core.repair_v2 import _pose_qlist_cache
        _pose_qlist_cache.clear()
        _W["cache_epoch"] = cache_epoch
    env = _W["env"]
    t0 = time.perf_counter()
    h, j025, inputs = _verify_dual_lambda(
        env["robot"], env["obj_cmodel"], env["grasp_by_id"], env["grasp_ids"],
        se2,
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
        env["mode_index"], rcfg,
    )
    return {
        "candidate_id": cid,
        "c_star": float(h.c_star),
        "j_shgdp": float(h.j_shgdp),
        "j_shgdp_025": float(j025),
        "hard_pass": bool(h.hard_pass),
        "n_rg_star": h.n_rg_star,
        "n_sw_star": h.n_sw_star,
        "hard_runtime_s": float(time.perf_counter() - t0),
        "valid": inputs.valid.numpy(),
        "drag_valid": inputs.drag_valid.numpy(),
    }


class AnytimePool:
    def __init__(self, object_id: str, subset: str, workers: int):
        self.workers = int(workers)
        self.cache_epoch = 0
        ctx = mp.get_context("spawn")
        self.pool = ctx.Pool(
            processes=self.workers,
            initializer=_init_worker,
            initargs=({"object_id": object_id, "subset": subset},),
        )

    def _payload(self, items: list[tuple], pos0, rot0, rcfg):
        pos = np.asarray(pos0, dtype=np.float32)
        rot = np.asarray(rot0, dtype=np.float32)
        return [
            (cid, np.asarray(se2, dtype=np.float64), pos, rot, rcfg, self.cache_epoch)
            for cid, se2 in items
        ]

    def map(self, items: list[tuple], pos0, rot0, rcfg):
        return self.pool.map(_worker_verify, self._payload(items, pos0, rot0, rcfg), chunksize=1)

    def map_rest(self, items: list[tuple], pos0, rot0, rcfg):
        return self.pool.map_async(_worker_verify, self._payload(items, pos0, rot0, rcfg), chunksize=1)

    def close(self) -> None:
        self.pool.close()
        self.pool.join()
