"""Compare joint-path length and planning time:
   fixed_mode (tau0 + 1 release) vs path_only (ESDP-Stay, zero release).
   Subset: tasks where BOTH policies succeed.

Usage:
   python -m new_experiment.ral_v2.summarize_path_vs_regrasp [--plot]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

OBJECTS = ["bottle", "bunny", "big_screwer", "mug", "pitcher", "big_box", "long_bench"]
OBJ_LABEL = {
    "bottle": "Bt", "bunny": "Bn", "big_screwer": "Pg",
    "mug": "Mg", "pitcher": "Pt", "big_box": "Bx", "long_bench": "Lb",
}
POLICY_DIR = "RAL_full_plan_policies_paired_flat_v1"
EXEC_DIR = {
    "big_box": "RAL_full_plan_policies_paired_flat_v1_famgap_exec_cost",
}
EXEC_KEYS = ("L_drag", "L_rel", "L_rel_lb", "t_drag", "t_rel", "t_rel_lb", "t_arm", "t_arm_lb")


def _load(obj: str, dirname: str | None = None) -> list[dict]:
    name = dirname or POLICY_DIR
    p = RAL_V2_ROOT / obj / "results" / name / "full_plan_policies.jsonl"
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def _paired(rows: list[dict]) -> list[tuple[dict, dict]]:
    """Return (fix, stay) pairs for tasks where both policies succeed."""
    by_task: dict[str, dict] = {}
    for r in rows:
        by_task.setdefault(r["task_id"], {})[r["policy"]] = r
    out = []
    for v in by_task.values():
        fix = v.get("fixed_mode")
        stay = v.get("path_only")
        if fix and stay and fix.get("plan_ok") and stay.get("plan_ok"):
            out.append((fix, stay))
    return out


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {"median": float("nan"), "mean": float("nan"), "n": 0}
    a = np.array(vals)
    return {"median": float(np.median(a)), "mean": float(a.mean()), "n": len(a)}


def analyze() -> dict:
    per_obj: dict[str, dict] = {}
    all_fix_jl, all_stay_jl = [], []
    all_fix_t, all_stay_t = [], []

    for obj in OBJECTS:
        rows = _load(obj)
        pairs = _paired(rows)
        fix_jl = [f["joint_path_length"] for f, _ in pairs if f.get("joint_path_length") is not None]
        stay_jl = [s["joint_path_length"] for _, s in pairs if s.get("joint_path_length") is not None]
        fix_t = [f["total_planning_time"] for f, _ in pairs if f.get("total_planning_time") is not None]
        stay_t = [s["total_planning_time"] for _, s in pairs if s.get("total_planning_time") is not None]
        both_jl = [(f["joint_path_length"], s["joint_path_length"])
                   for f, s in pairs
                   if f.get("joint_path_length") is not None and s.get("joint_path_length") is not None]
        stay_shorter = sum(1 for fj, sj in both_jl if sj < fj)
        per_obj[obj] = {
            "n_pairs": len(pairs),
            "fix_jl": _stats(fix_jl),
            "stay_jl": _stats(stay_jl),
            "fix_t": _stats(fix_t),
            "stay_t": _stats(stay_t),
            "stay_jl_shorter_frac": stay_shorter / len(both_jl) if both_jl else float("nan"),
        }
        all_fix_jl.extend(fix_jl)
        all_stay_jl.extend(stay_jl)
        all_fix_t.extend(fix_t)
        all_stay_t.extend(stay_t)

    # Overall both-jl pairs (across objects)
    all_both_jl = []
    for obj in OBJECTS:
        rows = _load(obj)
        pairs = _paired(rows)
        all_both_jl.extend(
            (f["joint_path_length"], s["joint_path_length"])
            for f, s in pairs
            if f.get("joint_path_length") is not None and s.get("joint_path_length") is not None
        )
    overall_stay_shorter = sum(1 for fj, sj in all_both_jl if sj < fj)

    return {
        "per_object": per_obj,
        "overall": {
            "n_pairs": len(all_both_jl),
            "fix_jl": _stats(all_fix_jl),
            "stay_jl": _stats(all_stay_jl),
            "fix_t": _stats(all_fix_t),
            "stay_t": _stats(all_stay_t),
            "stay_jl_shorter_frac": overall_stay_shorter / len(all_both_jl) if all_both_jl else float("nan"),
        },
    }


def print_table(result: dict) -> None:
    hdr = f"{'Object':>8}  {'N':>3}  {'Fix jl(med)':>11}  {'Stay jl(med)':>12}  {'Stay shorter':>12}  {'Fix t(med)':>10}  {'Stay t(med)':>11}"
    print(hdr)
    print("-" * len(hdr))
    for obj in OBJECTS:
        d = result["per_object"][obj]
        if not d["n_pairs"]:
            continue
        print(
            f"{OBJ_LABEL[obj]:>8}  {d['n_pairs']:>3}"
            f"  {d['fix_jl']['median']:>11.3f}  {d['stay_jl']['median']:>12.3f}"
            f"  {d['stay_jl_shorter_frac']:>12.0%}"
            f"  {d['fix_t']['median']:>10.1f}  {d['stay_t']['median']:>11.1f}"
        )
    ov = result["overall"]
    print("-" * len(hdr))
    print(
        f"{'Mean':>8}  {ov['n_pairs']:>3}"
        f"  {ov['fix_jl']['median']:>11.3f}  {ov['stay_jl']['median']:>12.3f}"
        f"  {ov['stay_jl_shorter_frac']:>12.0%}"
        f"  {ov['fix_t']['median']:>10.1f}  {ov['stay_t']['median']:>11.1f}"
    )
    print()
    print("Columns: N = tasks where both succeed")
    print("         Fix jl / Stay jl  = joint-space path length (rad), median over N tasks")
    print("         Stay shorter      = fraction where path_only < fixed_mode joint length")
    print("         Fix t / Stay t    = total_planning_time (s): includes opt time for path_only")


def plot(result: dict, out_path: Path) -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    obj_labels = [OBJ_LABEL[o] for o in OBJECTS if result["per_object"][o]["n_pairs"] > 0]
    fix_meds = [result["per_object"][o]["fix_jl"]["median"] for o in OBJECTS if result["per_object"][o]["n_pairs"] > 0]
    stay_meds = [result["per_object"][o]["stay_jl"]["median"] for o in OBJECTS if result["per_object"][o]["n_pairs"] > 0]

    x = np.arange(len(obj_labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2, fix_meds, w, label="Fix (1 release)", color="#d73027", alpha=0.7)
    ax.bar(x + w / 2, stay_meds, w, label="ESDP-Stay (0 release)", color="#2166ac", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(obj_labels)
    ax.set_ylabel("Median joint path length (rad)")
    ax.set_title("Joint path: Fix (regrasp) vs ESDP-Stay (deformed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    print(f"saved {out_path}")


def analyze_exec() -> dict:
    per_obj = {}
    bag = {k: {"fix": [], "stay": []} for k in EXEC_KEYS}
    n_all = 0
    for obj in OBJECTS:
        rows = _load(obj, EXEC_DIR.get(obj, POLICY_DIR + "_exec_cost"))
        pairs = [
            (f, s) for f, s in _paired(rows)
            if f.get("t_arm") is not None and s.get("t_arm") is not None
        ]
        n_all += len(pairs)
        per_obj[obj] = {"n_pairs": len(pairs)}
        for key in EXEC_KEYS:
            fv = [float(f[key]) for f, _ in pairs if f.get(key) is not None]
            sv = [float(s[key]) for _, s in pairs if s.get(key) is not None]
            per_obj[obj][key] = {"fix": _stats(fv), "stay": _stats(sv)}
            bag[key]["fix"].extend(fv)
            bag[key]["stay"].extend(sv)
    overall = {k: {"fix": _stats(v["fix"]), "stay": _stats(v["stay"])} for k, v in bag.items()}
    return {"n_pairs": n_all, "per_object": per_obj, "overall": overall}


def print_exec(result: dict) -> None:
    print(f"exec-cost pairs {result['n_pairs']}")
    hdr = f"{'Obj':>4} {'N':>3} {'Fix drag':>8} {'Stay drag':>9} {'Fix rel':>8} {'Fix rel lb':>10} {'Fix t':>7} {'Stay t':>7} {'Fix tlb':>7}"
    print(hdr)
    print("-" * len(hdr))
    for obj in OBJECTS:
        d = result["per_object"][obj]
        if not d["n_pairs"]:
            continue
        print(
            f"{OBJ_LABEL[obj]:>4} {d['n_pairs']:>3}"
            f" {d['L_drag']['fix']['median']:>8.2f} {d['L_drag']['stay']['median']:>9.2f}"
            f" {d['L_rel']['fix']['median']:>8.2f} {d['L_rel_lb']['fix']['median']:>10.2f}"
            f" {d['t_arm']['fix']['median']:>7.2f} {d['t_arm']['stay']['median']:>7.2f}"
            f" {d['t_arm_lb']['fix']['median']:>7.2f}"
        )
    ov = result["overall"]
    print("-" * len(hdr))
    print(
        f"{'All':>4} {result['n_pairs']:>3}"
        f" {ov['L_drag']['fix']['median']:>8.2f} {ov['L_drag']['stay']['median']:>9.2f}"
        f" {ov['L_rel']['fix']['median']:>8.2f} {ov['L_rel_lb']['fix']['median']:>10.2f}"
        f" {ov['t_arm']['fix']['median']:>7.2f} {ov['t_arm']['stay']['median']:>7.2f}"
        f" {ov['t_arm_lb']['fix']['median']:>7.2f}"
    )
    print("L in rad, t in s. rel lb replaces the RRT transit by its endpoint chord.")
    print("t is TOPPRA at demo vel/acc caps, scale=1. Gripper time is not included.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--exec", action="store_true")
    ap.add_argument("--out", type=Path, default=RAL_V2_ROOT / "path_vs_regrasp.json")
    args = ap.parse_args()

    if args.exec:
        result = analyze_exec()
        print_exec(result)
        from new_experiment.ral_v2.atomic_io import write_json_atomic
        out = args.out.with_name("path_vs_regrasp_exec.json")
        write_json_atomic(out, result)
        print(f"\nwrote {out}")
        return

    result = analyze()
    print_table(result)

    from new_experiment.ral_v2.atomic_io import write_json_atomic
    write_json_atomic(args.out, result)
    print(f"\nwrote {args.out}")

    if args.plot:
        plot(result, args.out.with_suffix(".png"))


if __name__ == "__main__":
    main()
