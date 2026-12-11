"""Bench anytime CPU pool. Does not write experiment results."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.bspline import resample_once
from new_experiment.core.mode_index import ModeIndex
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME
from new_experiment.ral_v2.refinement_run import _verify_dual_lambda

ensure_pythonpath()

TOP_K = 10
N_H = 110
_W = {}

CASES = [
    {
        "object_id": "mug", "subset": "G10", "kind": "repair",
        "task_id": "dfa2d9b7582a25df", "workers": (8, 16), "persist": True,
    },
    {
        "object_id": "bunny", "subset": "G20", "kind": "repair",
        "task_id": "cf6c0557f42cf6bc", "workers": (8, 12),
    },
    {
        "object_id": "bottle", "subset": "G40", "kind": "repair",
        "task_id": "d55e2f24c94c6169", "workers": (4, 8),
    },
]


def _rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return float(line.split()[1]) / 1024.0
    return 0.0


def _mem_avail_mb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / 1024.0
    return 0.0


def _pin_cpu():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _load_env(spec):
    oid = spec["object_id"]
    cfg = load_config(
        str(Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{oid}.yaml"),
        data_mode="full",
    )
    robot, obj_cmodel, grasp_all, _, _, _ = _load_robot_and_object(oid)
    man = load_grasp_manifest(oid)
    subset = list(man[f"{spec['subset']}_indices"])
    grasp_by_id = {i: grasp_all[g] for i, g in enumerate(subset)}
    grasp_ids = list(range(len(subset)))
    npz = dict(np.load(
        RAL_V2_ROOT / oid / STRAIGHT_BANK_DIRNAME / f"{spec['task_id']}.npz",
        allow_pickle=False,
    ))
    rcfg = make_repair_config(cfg)
    return {
        "robot": robot,
        "obj_cmodel": obj_cmodel,
        "grasp_by_id": grasp_by_id,
        "grasp_ids": grasp_ids,
        "pos0": torch.as_tensor(npz["pos0"], dtype=torch.float32),
        "rot0": torch.as_tensor(npz["rot0"], dtype=torch.float32),
        "rcfg": rcfg,
        "mode_index": ModeIndex(num_grasps=len(grasp_ids), num_families=8),
        "resample": dict(rcfg.resample_kwargs),
        "degree": int(rcfg.degree),
    }


def _load_trial(spec):
    root = (
        RAL_V2_ROOT / spec["object_id"] / "results"
        / f"RAL_paired_{spec['subset']}_{spec['kind']}"
        / "candidates" / f"{spec['kind']}_test" / spec["task_id"]
    )
    blob = json.loads((root / "cma_j_esdp_seed0.json").read_text())
    arrays = dict(np.load(root / "cma_j_esdp_seed0.npz", allow_pickle=False))
    gold = [v for v in blob["verified_anytime"] if v["candidate_id"] != "tau0"][:N_H]
    return blob, arrays, gold


def _verify_one(env, se2):
    h, j025, _ = _verify_dual_lambda(
        env["robot"], env["obj_cmodel"], env["grasp_by_id"], env["grasp_ids"],
        se2, env["pos0"], env["rot0"], env["mode_index"], env["rcfg"],
    )
    return {
        "c_star": float(h.c_star),
        "j_shgdp": float(h.j_shgdp),
        "j_shgdp_025": float(j025),
        "hard_pass": bool(h.hard_pass),
    }


def _init_worker(spec):
    _pin_cpu()
    _W["env"] = _load_env(spec)
    print(
        f"[worker {spec['object_id']} {spec['subset']} pid={os.getpid()}] "
        f"rss={_rss_mb():.0f}MB",
        flush=True,
    )


def _worker_verify(item):
    cid, se2 = item
    row = _verify_one(_W["env"], se2)
    row["candidate_id"] = cid
    return row


def _pack(soft, arrays, env):
    ranked = [s for s in soft if s.get("eligible")]
    ranked.sort(key=lambda x: (float(x["j_pr"]), str(x["candidate_id"])))
    ranked = ranked[:N_H]
    id_to_i = {s["candidate_id"]: i for i, s in enumerate(soft)}
    items = []
    for s in ranked:
        ctrl = np.asarray(arrays["soft_ctrl"][id_to_i[s["candidate_id"]]], dtype=np.float64)
        se2 = np.asarray(
            resample_once(ctrl, **env["resample"], degree=env["degree"]).se2,
            dtype=np.float64,
        )
        items.append((s["candidate_id"], se2))
    return items


def _cmp(name, got, gold):
    g = {r["candidate_id"]: r for r in gold}
    bad = 0
    for r in got:
        a = g[r["candidate_id"]]
        ok_pass = bool(r["hard_pass"]) == bool(a["hard_pass"])
        ok_c = np.isfinite(r["c_star"]) == np.isfinite(float(a["c_star"]))
        if ok_c and np.isfinite(r["c_star"]):
            ok_c = abs(r["c_star"] - float(a["c_star"])) < 1e-8
        ok_j = abs(r["j_shgdp"] - float(a["j_shgdp"])) < 1e-6 or (
            not np.isfinite(r["j_shgdp"]) and not np.isfinite(float(a["j_shgdp"]))
        )
        if not (ok_pass and ok_c and ok_j):
            bad += 1
            print(f"  mismatch {name} {r['candidate_id']}", flush=True)
    print(f"[cmp {name}] {len(got) - bad}/{len(got)} match", flush=True)
    return bad == 0


def _run_pool(items, workers, spec):
    ctx = mp.get_context("spawn")
    mem0 = _mem_avail_mb()
    mem_min = mem0
    t0 = time.perf_counter()
    with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(spec,)) as pool:
        fut = pool.map_async(_worker_verify, items, chunksize=1)
        while not fut.ready():
            mem_min = min(mem_min, _mem_avail_mb())
            time.sleep(0.4)
        rows = fut.get()
    dt = time.perf_counter() - t0
    print(
        f"[pool {spec['object_id']} {spec['subset']} w={workers}] n={len(items)} "
        f"wall={dt:.1f}s mem_min={mem_min:.0f}MB before={mem0:.0f}MB",
        flush=True,
    )
    return rows, dt, mem_min


def _run_serial(env, items, label):
    t0 = time.perf_counter()
    rows = []
    for cid, se2 in items:
        row = _verify_one(env, se2)
        row["candidate_id"] = cid
        rows.append(row)
    dt = time.perf_counter() - t0
    print(f"[serial {label}] n={len(items)} wall={dt:.1f}s rss={_rss_mb():.0f}MB", flush=True)
    return rows, dt


def _run_persist(items, workers, spec, gold):
    ctx = mp.get_context("spawn")
    times = []
    with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(spec,)) as pool:
        for i in range(3):
            t0 = time.perf_counter()
            rows = pool.map(_worker_verify, items, chunksize=1)
            dt = time.perf_counter() - t0
            times.append(dt)
            _cmp(f"persist{i}_w{workers}", rows, gold)
            print(f"[persist {spec['subset']} w={workers} i={i}] wall={dt:.1f}s", flush=True)
    return times


def _case_worker(payload, q):
    spec, workers = payload
    blob, arrays, gold = _load_trial(spec)
    env = _load_env(spec)
    items = _pack(blob["soft"], arrays, env)
    rows, dt, mem_min = _run_pool(items[TOP_K:], workers, spec)
    q.put({
        "name": f"{spec['object_id']}_{spec['subset']}",
        "dt": dt,
        "mem_min": mem_min,
        "ok": _cmp(f"dual_{spec['subset']}", rows, gold[TOP_K:]),
    })


def main():
    _pin_cpu()
    print(f"mem_avail={_mem_avail_mb():.0f}MB", flush=True)
    for spec in CASES:
        tag = f"{spec['object_id']} {spec['subset']}"
        blob, arrays, gold = _load_trial(spec)
        env = _load_env(spec)
        items = _pack(blob["soft"], arrays, env)
        print(
            f"\n=== {tag} {spec['task_id']} packed={len(items)} "
            f"rss={_rss_mb():.0f}MB ===",
            flush=True,
        )
        top, t_top = _run_serial(env, items[:TOP_K], f"{tag} H=1-{TOP_K}")
        _cmp(f"{tag} top10", top, gold[:TOP_K])
        rest_est = t_top * (len(items) - TOP_K) / TOP_K
        old = t_top + rest_est
        print(f"[baseline {tag}] top10={t_top:.1f}s rest_est={rest_est:.1f}s old~{old:.1f}s", flush=True)
        rest = items[TOP_K:]
        for w in spec["workers"]:
            rows, dt, mem_min = _run_pool(rest, w, spec)
            _cmp(f"{tag} w={w}", rows, gold[TOP_K:])
            new = t_top + dt
            print(
                f"[summary {tag} w={w}] scheme1={new:.1f}s speedup~{old / new:.2f}x "
                f"rest_only~{rest_est / dt:.2f}x mem_min={mem_min:.0f}MB",
                flush=True,
            )
        if spec.get("persist"):
            times = _run_persist(rest, 8, spec, gold[TOP_K:])
            print(f"[persist-summary {tag}] cold={times[0]:.1f}s warm={times[1]:.1f}s/{times[2]:.1f}s", flush=True)

    print("\n=== dual G20w8 + G40w8 ===", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    jobs = [
        ctx.Process(target=_case_worker, args=((CASES[1], 8), q)),
        ctx.Process(target=_case_worker, args=((CASES[2], 8), q)),
    ]
    t0 = time.perf_counter()
    for p in jobs:
        p.start()
    out = [q.get() for _ in jobs]
    for p in jobs:
        p.join()
    print(
        f"[dual] wall={time.perf_counter() - t0:.1f}s "
        + " ".join(f"{r['name']}={r['dt']:.1f}s mem_min={r['mem_min']:.0f} ok={r['ok']}" for r in out),
        flush=True,
    )


if __name__ == "__main__":
    main()
