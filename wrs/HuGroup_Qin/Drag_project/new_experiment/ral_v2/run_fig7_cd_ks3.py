"""Fig. 7(c) at K_s=3. Retimes the top-3 hard check. Reuses K_s=5 downstream
plans when the selected trajectory is unchanged.

    python -m new_experiment.ral_v2.run_fig7_cd_ks3
"""
from __future__ import annotations

import json
import os
import zlib

import numpy as np

from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME
from new_experiment.ral_v2.run_fig7_cd import (
    OBJECTS,
    WORKERS,
    _base,
    _draws_ok,
    _init_worker,
    _lex,
    _load_parent,
    _plan_graph,
    _poses,
    _prefer_kill,
    _rcfg,
    _rows,
    _score_wave,
    _se2,
    _stop_for_memory,
)

KS = 3
SRC = RAL_V2_ROOT / "fig7_cd_ks5.jsonl"
OUT = RAL_V2_ROOT / "fig7_cd_ks3.jsonl"


def _read(path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _done() -> set[str]:
    return {row["key"] for row in _read(OUT)}


def _write(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _top(blob, z, rcfg) -> list[dict]:
    index = {s["candidate_id"]: i for i, s in enumerate(blob["soft"])}
    src = [v for v in blob["verified_anytime"] if v["candidate_id"] != "tau0"][:KS]
    out = []
    for v in src:
        ctrl = z["soft_ctrl"][index[v["candidate_id"]]]
        out.append({"id": v["candidate_id"], "se2": _se2(ctrl, rcfg)})
    return out


def _checked(top, got) -> list[dict]:
    by_id = {cid: (c_star, j_score, hard_pass, valid, drag) for cid, c_star, j_score, hard_pass, valid, drag in got}
    out = []
    for c in top:
        rc, rj, hp, valid, drag = by_id[c["id"]]
        out.append({
            "id": c["id"], "se2": c["se2"], "c": rc, "j": rj,
            "hard_pass": hp, "valid": valid, "drag": drag,
        })
    return out


def _reuse_plan(src: dict, sel: dict):
    if sel is None or sel["id"] == "tau0":
        return {"id": "tau0", "c": sel["c"] if sel else None}, None, False, True
    same = sel["id"] == src.get("executed_id") or sel["id"] == src.get("selected_id")
    winner = src.get("winner")
    if same and winner is not None:
        if _draws_ok(winner["draws"]):
            return sel, winner, False, True
        return {"id": "tau0"}, winner, True, True
    return None


def _plan_new(obj, key, rcfg, sel, cost):
    bank = np.load(RAL_V2_ROOT / obj / STRAIGHT_BANK_DIRNAME / f"{src_task(key)}.npz")
    pos0, rot0 = np.asarray(bank["pos0"]), np.asarray(bank["rot0"])
    robot, planner, cm, gmap, mi, rcfg_p = _load_parent(obj)
    rng = np.random.default_rng(zlib.adler32(key.encode()) & 0xFFFFFFFF)
    pos, rot = _poses(sel["se2"], pos0, rot0)
    winner = _plan_graph(
        robot, planner, cm, gmap, mi, pos, rot, float(rcfg_p.tau_joint),
        sel["valid"], sel["drag"], cost, rng, reuse=float(sel["c"]) == 0.0,
    )
    del robot, planner, cm, gmap
    if _draws_ok(winner["draws"]):
        return sel, winner, False
    return {"id": "tau0", "c": None}, winner, True


def src_task(key: str) -> str:
    return key.split(":")[1]


def _emit(src, wave_s, tau0_c, sel, executed, winner, fallback) -> None:
    proposal_s = float(src.get("proposal_s") or 0.0)
    _write({
        "key": src["key"], "object_id": src["object_id"], "task_id": src["task_id"],
        "seed": src["seed"], "ks": KS, "env": src.get("env"), "wall_y": src.get("wall_y"),
        "proposal_s": proposal_s, "wave_s": wave_s, "t_opt": proposal_s + wave_s,
        "tau0_graph_s": src.get("tau0_graph_s"), "tau0_c_saved": src.get("tau0_c_saved"),
        "tau0_c": tau0_c, "skip": None,
        "selected_id": None if sel is None else sel["id"],
        "selected_c": None if sel is None else float(sel["c"]),
        "executed_id": executed["id"], "executed_c": float(executed["c"]),
        "fallback": fallback, "tau0": src.get("tau0"), "winner": winner,
    })


def run_object(obj: str, seed: int, rows: list[dict], ctx) -> bool:
    done = _done()
    todo = [r for r in rows if int(r["seed"]) == seed and r["key"] not in done]
    if not todo:
        return True
    rcfg = _rcfg(obj)
    mi = ModeIndex(20, 8)
    cost = action_matrix(mi, rcfg.mu_rg, rcfg.mu_sw).detach().cpu().numpy()
    pool = ctx.Pool(WORKERS, initializer=_init_worker, initargs=(obj,))
    base = _base(obj)
    paths = {
        (r["task_id"], int(r["seed"])): (r["candidate_json"], r["candidate_npz"])
        for r in _rows(obj) if int(r["seed"]) == seed
    }
    for i, src in enumerate(todo):
        if _stop_for_memory(pool):
            return False
        if src.get("skip"):
            _write({**src, "ks": KS})
            continue
        rel_json, rel_npz = paths[(src["task_id"], seed)]
        blob = json.loads((base / rel_json).read_text())
        z = np.load(base / rel_npz)
        bank = np.load(RAL_V2_ROOT / obj / STRAIGHT_BANK_DIRNAME / f"{src['task_id']}.npz")
        pos0, rot0 = np.asarray(bank["pos0"]), np.asarray(bank["rot0"])
        top = _top(blob, z, rcfg)
        wave_s, got = _score_wave(pool, [(c["id"], c["se2"], 0.0) for c in top], pos0, rot0, rcfg)
        _, got0 = _score_wave(pool, [("tau0", np.asarray(z["initial_se2"]), 0.0)], pos0, rot0, rcfg)
        c0, j0, hp0 = float(got0[0][1]), float(got0[0][2]), bool(got0[0][3])
        if not (hp0 and np.isfinite(c0) and c0 > 0):
            _write({**src, "ks": KS, "skip": "tau0", "wave_s": wave_s})
            print(obj, src["task_id"][:8], "seed", seed, "skip", flush=True)
            continue
        checked = _checked(top, got)
        sel = _lex([{"id": "tau0", "c": c0, "j": j0, "hard_pass": True}] + checked)
        reused = _reuse_plan(src, sel)
        if reused is None:
            pool.close()
            pool.join()
            pool = None
            chosen = next(c for c in checked if c["id"] == sel["id"])
            executed, winner, fallback = _plan_new(obj, src["key"], rcfg, chosen, cost)
            if executed["c"] is None:
                executed = {"id": "tau0", "c": c0}
        else:
            executed, winner, fallback, _same = reused
            if executed["id"] == "tau0":
                executed = {"id": "tau0", "c": c0}
        _emit(src, wave_s, c0, sel, executed, winner, fallback)
        print(obj, src["task_id"][:8], "seed", seed, "Topt", round(float(src["proposal_s"]) + wave_s, 1),
              "run", executed["id"], "C", executed["c"], "back", int(fallback), flush=True)
        if pool is None and i + 1 < len(todo):
            if _stop_for_memory(None):
                return False
            pool = ctx.Pool(WORKERS, initializer=_init_worker, initargs=(obj,))
    if pool is not None:
        pool.close()
        pool.join()
    return True


def main() -> None:
    import multiprocessing as mp
    import time
    _prefer_kill()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["STAY_PRUNE"] = "0"
    ctx = mp.get_context("spawn")
    by = {}
    for row in _read(SRC):
        by.setdefault(row["object_id"], []).append(row)
    for obj in OBJECTS:
        for seed in (0, 1, 2):
            if not run_object(obj, seed, by.get(obj, []), ctx):
                raise SystemExit(0)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
