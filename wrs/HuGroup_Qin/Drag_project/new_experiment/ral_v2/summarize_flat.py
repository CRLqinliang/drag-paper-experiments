"""Paper summaries for the paired_flat_v1 campaign."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from new_experiment.paths import DRAG_PROJECT_ROOT
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.campaign import (
    CAMPAIGN,
    HARD_METHOD,
    KINDS,
    MAIN_METHOD,
    SOFT_OBJECTIVES,
    downstream_dir,
    downstream_policy_dir,
    matching_rows,
    opt_dir,
    paper_img_dir,
    summary_path,
    with_prior,
)
from new_experiment.ral_v2.objects import OBJECT_IDS
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.experiments.e08_downstream_robot.analyze_quality import (
    aggregate_task_method,
    candidate_rows,
)

HS = (10, 30, 60, 110)
B_GRID = np.asarray((0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2))
SUMMARY_VERSION = "paper_v2"


def _audit(oid: str) -> dict:
    p = RAL_V2_ROOT / oid / "paired_audit_v1" / "tasks.jsonl"
    if not p.is_file():
        return {}
    return {r["task_id"]: r for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())}


def _trials(oid: str, kind: str, methods: tuple[str, ...] | None = None) -> list[dict]:
    p = opt_dir(oid, "G20", kind) / "trials.jsonl"
    rows = matching_rows(p)
    if methods:
        rows = [r for r in rows if r.get("method") in methods]
    return rows


def _mean_by_task(rows: list[dict], value_fn) -> float | None:
    vals = []
    for task_rows in _by_task(rows).values():
        task_vals = [float(value_fn(r)) for r in task_rows]
        if task_vals:
            vals.append(float(np.mean(task_vals)))
    return float(np.mean(vals)) if vals else None


def _is_p0(audit: dict, task_id: str) -> bool:
    score = ((audit.get(task_id) or {}).get("witness_scores") or {}).get("G20") or {}
    return score.get("c_star") == 0.0


def optimization_summary(campaign: str = CAMPAIGN) -> dict:
    out = with_prior({"summary_version": SUMMARY_VERSION, "objects": {}})
    for oid in OBJECT_IDS:
        audit = _audit(oid)
        objective_rows = _trials(oid, "refinement", tuple(SOFT_OBJECTIVES))
        objectives = {}
        for method in SOFT_OBJECTIVES:
            rows = [r for r in objective_rows if r.get("method") == method]
            objectives[method] = {
                "n_trials": len(rows),
                "n_tasks": len(_by_task(rows)),
                "R0": _mean_by_task(rows, lambda r: bool(r.get("zero_release"))),
            }
        repair_rows = _trials(oid, "repair", tuple(SOFT_OBJECTIVES))
        repair_objectives = {}
        for method in SOFT_OBJECTIVES:
            rows = [r for r in repair_rows if r.get("method") == method]
            repair_objectives[method] = {
                "n_trials": len(rows),
                "n_tasks": len(_by_task(rows)),
                "R_pass": _mean_by_task(
                    rows,
                    lambda r: bool(r.get("final_hard_pass"))
                    and math.isfinite(float(r.get("final_c_star", math.inf))),
                ),
            }
        main = {}
        for kind in KINDS:
            rows = _trials(oid, kind, (MAIN_METHOD,))
            p0_rows = [r for r in rows if _is_p0(audit, str(r.get("task_id")))]
            block = {
                "n_trials": len(rows),
                "n_tasks": len(_by_task(rows)),
                "R0": _mean_by_task(rows, lambda r: bool(r.get("zero_release"))),
                "R0_P0": _mean_by_task(p0_rows, lambda r: bool(r.get("zero_release"))),
            }
            if kind == "refinement":
                block["R_dec"] = _mean_by_task(
                    rows,
                    lambda r: float(r.get("final_c_star", math.inf))
                    < float(r.get("initial_c_star", math.inf)),
                )
            else:
                block["R_pass"] = _mean_by_task(
                    rows,
                    lambda r: bool(r.get("final_hard_pass"))
                    and math.isfinite(float(r.get("final_c_star", math.inf))),
                )
            main[kind] = block
        out["objects"][oid] = {
            "objectives": objectives,
            "repair_objectives": repair_objectives,
            "main": main,
        }
    write_json_atomic(summary_path("optimization", campaign), out)
    return out


def _blob(base: Path, row: dict) -> dict | None:
    rel = row.get("candidate_json")
    if not rel:
        return None
    path = base / rel
    return json.loads(path.read_text()) if path.is_file() else None


def _selected(verified: list[dict], budget: float) -> dict | None:
    candidates = [
        c for c in verified
        if bool(c.get("hard_pass"))
        and math.isfinite(float(c.get("c_star", math.inf)))
        and math.isfinite(float(c.get("j_shgdp", math.inf)))
        and math.isfinite(float(c.get("j_dev", math.inf)))
        and float(c["j_dev"]) <= float(budget) + 1e-12
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda c: (
            float(c["c_star"]),
            float(c["j_shgdp"]),
            str(c.get("candidate_id")),
        ),
    )


def deviation_budget(campaign: str = CAMPAIGN) -> dict:
    out = with_prior({
        "summary_version": SUMMARY_VERSION,
        "B": B_GRID.tolist(),
        "objects": {},
    })
    for oid in OBJECT_IDS:
        audit = _audit(oid)
        obj = {}
        for kind in KINDS:
            base = opt_dir(oid, "G20", kind, campaign)
            rows = _trials(oid, kind, (MAIN_METHOD,))
            samples = []
            final_stats = []
            for r in rows:
                blob = _blob(base, r)
                if not blob:
                    continue
                verified = blob.get("verified") or []
                soft_by_id = {
                    c.get("candidate_id"): c for c in (blob.get("soft") or [])
                }
                trajectory = base / str(r.get("trajectory_npz"))
                final_waypoints = None
                if trajectory.is_file():
                    trajectory_data = np.load(trajectory)
                    final_waypoints = int(trajectory_data["final_se2"].shape[0])
                curves = []
                for budget in B_GRID:
                    selected = _selected(verified, float(budget))
                    c_star = math.inf if selected is None else float(selected["c_star"])
                    selected_id = None if selected is None else selected.get("candidate_id")
                    stretch = None
                    if selected_id == "tau0":
                        stretch = 1.0
                    elif selected_id in soft_by_id:
                        stretch = float(soft_by_id[selected_id]["stretch"])
                    curves.append({
                        "R_dec": float(c_star < float(r.get("initial_c_star", math.inf))),
                        "R_pass": float(math.isfinite(c_star)),
                        "R0": float(c_star == 0.0),
                        "j_dev": None if selected is None else float(selected["j_dev"]),
                        "stretch": stretch,
                    })
                samples.append({
                    "task_id": r.get("task_id"),
                    "seed": int(r.get("seed", 0)),
                    "p0": _is_p0(audit, str(r.get("task_id"))),
                    "curve": curves,
                })
                chosen = next(
                    (c for c in verified if c.get("candidate_id") == r.get("selected_id")),
                    None,
                )
                stretch = 1.0 if r.get("selected_id") == "tau0" else next(
                    (
                        float(c["stretch"]) for c in (blob.get("soft") or [])
                        if c.get("candidate_id") == r.get("selected_id")
                    ),
                    None,
                )
                final_stats.append({
                    "j_dev": None if chosen is None else float(chosen["j_dev"]),
                    "stretch": stretch,
                    "waypoints": final_waypoints,
                })
            by_task = defaultdict(list)
            for sample in samples:
                by_task[sample["task_id"]].append(sample)
            metrics = {
                "R_dec": [], "R_pass": [], "R0": [], "R0_P0": [],
                "j_dev": [], "stretch": [],
            }
            for bi in range(len(B_GRID)):
                for name in ("R_dec", "R_pass", "R0"):
                    task_values = [
                        float(np.mean([s["curve"][bi][name] for s in task_samples]))
                        for task_samples in by_task.values()
                    ]
                    metrics[name].append(float(np.mean(task_values)) if task_values else None)
                p0_values = [
                    float(np.mean([s["curve"][bi]["R0"] for s in task_samples]))
                    for task_samples in by_task.values()
                    if task_samples[0]["p0"]
                ]
                metrics["R0_P0"].append(float(np.mean(p0_values)) if p0_values else None)
                for name in ("j_dev", "stretch"):
                    values = [
                        s["curve"][bi][name]
                        for s in samples
                        if s["curve"][bi][name] is not None
                    ]
                    metrics[name].append(float(np.mean(values)) if values else None)
            obj[kind] = {
                "n_trials": len(samples),
                "n_tasks": len(by_task),
                **metrics,
                "selected": {
                    name: float(np.mean([
                        s[name] for s in final_stats if s[name] is not None
                    ])) if any(s[name] is not None for s in final_stats) else None
                    for name in ("j_dev", "stretch", "waypoints")
                },
            }
        out["objects"][oid] = obj
    write_json_atomic(summary_path("deviation_budget", campaign), out)
    return out


MIN_TASKS = 50


def _prefix_runtime(row: dict, blob: dict) -> list[float] | None:
    """Wall-clock curve stored with the trial.

    Do not sum ``verified_anytime`` per-check times: after H=10 those checks
    run in a pool, and the sum counts parallel work as serial.
    """
    base = float(row.get("proposal_runtime_s") or 0.0) + float(row.get("shortlist_runtime_s") or 0.0)
    cr = blob.get("curve_runtime") or {}
    ix = {int(h): i for i, h in enumerate(cr.get("H") or [])}
    if all(h in ix for h in HS):
        return [float(cr["runtime_s"][ix[h]]) for h in HS]
    n = max(1, int(row.get("n_hard") or 0))
    total = float(row.get("hard_runtime_s") or row.get("runtime_s") or 0.0)
    return [base + total * (min(h, n) / n) for h in HS]


def _object_time_r0(oid: str, kind: str, method: str) -> dict:
    base = opt_dir(oid, "G20", kind)
    by_task = defaultdict(list)
    per_check = []
    for r in _trials(oid, kind, (method,)):
        blob = _blob(base, r)
        if blob is None:
            continue
        ch = blob.get("curve_h") or {}
        ix = {int(h): i for i, h in enumerate(ch.get("H") or [])}
        rt = _prefix_runtime(r, blob)
        if rt is None or any(h not in ix for h in HS):
            continue
        rates = _rates_vs_h(
            blob.get("verified_anytime") or blob.get("verified") or [],
            r.get("initial_c_star"),
        )
        by_task[r["task_id"]].append((
            [float(ch["R0"][ix[h]]) for h in HS],
            rt,
            rates["R_dec"],
            rates["R_pass"],
        ))
        if method == MAIN_METHOD:
            soft = float(r.get("proposal_runtime_s") or 0.0) + float(r.get("shortlist_runtime_s") or 0.0)
            per_check.append(max(rt[0] - soft, 0.0) / 10.0)
        elif method == HARD_METHOD:
            per_check.append(float(rt[-1]) / float(HS[-1]))
    task_r0 = [np.mean([s[0] for s in samples], axis=0) for samples in by_task.values()]
    task_rt = [np.mean([s[1] for s in samples], axis=0) for samples in by_task.values()]
    tasks = {
        task_id: {
            "R0": [float(v) for v in np.mean([s[0] for s in samples], axis=0)],
            "R_dec": [float(v) for v in np.mean([s[2] for s in samples], axis=0)],
            "R_pass": [float(v) for v in np.mean([s[3] for s in samples], axis=0)],
            "runtime": [float(v) for v in np.mean([s[1] for s in samples], axis=0)],
        }
        for task_id, samples in by_task.items()
    }
    return {
        "H": list(HS),
        "n_tasks": len(by_task),
        "n_trials": sum(len(v) for v in by_task.values()),
        "R0": [float(v) for v in np.mean(task_r0, axis=0)] if task_r0 else [None] * len(HS),
        "runtime": [float(v) for v in np.mean(task_rt, axis=0)] if task_rt else [None] * len(HS),
        "sec_per_check": float(np.mean(per_check)) if per_check else None,
        "tasks": tasks,
    }


def _pool_methods(objects: dict) -> dict:
    out = {}
    for kind in KINDS:
        out[kind] = {}
        for method in (MAIN_METHOD, HARD_METHOD):
            r0s, rts, used = [], [], []
            for oid in OBJECT_IDS:
                d = ((objects.get(oid) or {}).get(kind) or {}).get(method) or {}
                if int(d.get("n_tasks") or 0) < MIN_TASKS:
                    continue
                if any(v is None for v in (d.get("R0") or []) + (d.get("runtime") or [])):
                    continue
                r0s.append(d["R0"])
                rts.append(d["runtime"])
                used.append(oid)
            y = np.asarray(r0s, float) if r0s else None
            x = np.asarray(rts, float) if rts else None
            out[kind][method] = {
                "H": list(HS),
                "objects": used,
                "R0": [float(v) for v in y.mean(0)] if y is not None else [None] * len(HS),
                "R0_lo": [float(v) for v in y.min(0)] if y is not None else [None] * len(HS),
                "R0_hi": [float(v) for v in y.max(0)] if y is not None else [None] * len(HS),
                "runtime": [float(v) for v in x.mean(0)] if x is not None else [None] * len(HS),
            }
    return out


def time_r0(campaign: str = CAMPAIGN) -> dict:
    objects = {}
    for oid in OBJECT_IDS:
        objects[oid] = {
            kind: {method: _object_time_r0(oid, kind, method) for method in (MAIN_METHOD, HARD_METHOD)}
            for kind in KINDS
        }
    # Hard-CMA records pool wall-clock. Put it on the same per-check seconds as ESDP-CMA.
    for oid in objects:
        for kind in KINDS:
            es = objects[oid][kind][MAIN_METHOD]
            hd = objects[oid][kind][HARD_METHOD]
            a, b = es.get("sec_per_check"), hd.get("sec_per_check")
            if a and b and hd.get("runtime") and hd["runtime"][0] is not None:
                scale = float(a) / float(b)
                hd["runtime"] = [float(t) * scale for t in hd["runtime"]]
                for task in hd["tasks"].values():
                    task["runtime"] = [float(t) * scale for t in task["runtime"]]
                hd["serial_scale"] = scale
    out = with_prior({"objects": objects, "methods": _pool_methods(objects), "min_tasks": MIN_TASKS})
    write_json_atomic(summary_path("time_r0", campaign), out)
    img = paper_img_dir(campaign)
    img.mkdir(parents=True, exist_ok=True)
    write_json_atomic(img / "time_r0.json", out)
    _plot_time_r0(out, img)
    return out


def _plot_time_r0(blob: dict, img: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf"):
        p = Path("/usr/share/fonts/truetype/msttcorefonts") / name
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    })
    styles = {
        MAIN_METHOD: ("#C43C3C", "-", "ESDP-CMA", True),
        HARD_METHOD: ("#3A8FB7", "--", "HGDP-CMA", False),
    }
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.65), sharey=True)
    for ax, kind, title in zip(axes, KINDS, (r"(a)  Refinement", r"(b)  Repair")):
        paired = _partial_paired(blob, kind)
        for method, (color, ls, label, above) in styles.items():
            d = (
                (paired or {}).get(method)
                or ((blob.get("methods") or {}).get(kind) or {}).get(method)
                or {}
            )
            x, y = d.get("runtime") or [], d.get("R0") or []
            lo, hi = d.get("R0_lo") or [], d.get("R0_hi") or []
            if not x or any(v is None for v in x + y + lo + hi):
                continue
            ax.fill_between([0, *x], [0, *lo], [0, *hi], color=color, alpha=0.18, lw=0)
            ax.plot([0, *x], [0, *y], color=color, ls=ls, lw=1.25, label=label)
            ax.plot(x, y, "o", color=color, ms=3.5, markeredgecolor="white", markeredgewidth=0.35)
            for h, xx, yy in zip(d["H"], x, y):
                ax.annotate(
                    str(h), (xx, yy), textcoords="offset points",
                    xytext=(1, 6 if above else -9), fontsize=6.0, color=color,
                    weight="bold" if h == 10 else "normal",
                )
        ax.set_title(title, loc="left", pad=1)
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True, color="0.88", lw=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel(r"$R_0$")
    h, lab = axes[0].get_legend_handles_labels()
    if not h:
        h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.04), columnspacing=0.8, handlelength=1.2)
    fig.supxlabel(r"Mean $T_{\mathrm{opt}}$ (s)", y=0.02, fontsize=8)
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.26, top=0.78, wspace=0.16)
    fig.savefig(img / "time_r0.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(img / "time_r0.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    _plot_tradeoff_time(blob, img)


def _rates_vs_h(verified: list, c0) -> dict:
    n = max(0, len(verified) - 1)
    c0 = float(c0) if c0 is not None else float("inf")
    out = {"R_dec": [], "R_pass": []}
    for h in HS:
        best = None
        sel_c = None
        for c in verified[: 1 + min(h, n)]:
            if not c.get("hard_pass"):
                continue
            cs, js = float(c.get("c_star", math.inf)), float(c.get("j_shgdp", math.inf))
            if not (math.isfinite(cs) and math.isfinite(js)):
                continue
            key = (cs, js, str(c.get("candidate_id")))
            if best is None or key < best:
                best, sel_c = key, cs
        out["R_dec"].append(0.0 if sel_c is None else float(sel_c < c0))
        out["R_pass"].append(0.0 if sel_c is None else 1.0)
    return out


def _partial_paired(blob: dict, kind: str, min_tasks: int = 30) -> dict | None:
    curves = {MAIN_METHOD: [], HARD_METHOD: []}
    used, counts = [], {}
    for oid, obj in (blob.get("objects") or {}).items():
        es = ((obj.get(kind) or {}).get(MAIN_METHOD) or {}).get("tasks") or {}
        hd = ((obj.get(kind) or {}).get(HARD_METHOD) or {}).get("tasks") or {}
        common = sorted(set(es) & set(hd))
        if len(common) < min_tasks:
            continue
        used.append(oid)
        counts[oid] = len(common)
        for method, tasks in ((MAIN_METHOD, es), (HARD_METHOD, hd)):
            row = {
                "R0": np.mean([tasks[t]["R0"] for t in common], axis=0),
                "runtime": np.mean([tasks[t]["runtime"] for t in common], axis=0),
            }
            for name in ("R_dec", "R_pass"):
                if all(name in tasks[t] for t in common):
                    row[name] = np.mean([tasks[t][name] for t in common], axis=0)
            curves[method].append(row)
    if not used:
        return None
    out = {}
    for method, rows in curves.items():
        y = np.asarray([r["R0"] for r in rows], float)
        x = np.asarray([r["runtime"] for r in rows], float)
        packed = {
            "H": list(HS),
            "objects": used,
            "paired_tasks": counts,
            "R0": [float(v) for v in y.mean(0)],
            "R0_lo": [float(v) for v in y.min(0)],
            "R0_hi": [float(v) for v in y.max(0)],
            "runtime": [float(v) for v in x.mean(0)],
        }
        for name in ("R_dec", "R_pass"):
            if all(name in r for r in rows):
                z = np.asarray([r[name] for r in rows], float)
                packed[name] = [float(v) for v in z.mean(0)]
                packed[name + "_lo"] = [float(v) for v in z.min(0)]
                packed[name + "_hi"] = [float(v) for v in z.max(0)]
        out[method] = packed
    return out


def _style_rate_ax(ax) -> None:
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(axis="y", labelsize=6)
    ax.yaxis.grid(True, color="0.88", lw=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, width=0.5)


def _draw_anytime(ax, time_blob: dict, kind: str, metric: str, min_tasks: int = 30) -> None:
    paired = _partial_paired(time_blob, kind, min_tasks=min_tasks)
    for method, color, ls, _above in (
        (MAIN_METHOD, "#C43C3C", "-", True),
        (HARD_METHOD, "#3A8FB7", "--", False),
    ):
        d = (
            (paired or {}).get(method)
            or ((time_blob.get("methods") or {}).get(kind) or {}).get(method)
            or {}
        )
        x, y = d.get("runtime") or [], d.get(metric) or []
        lo, hi = d.get(metric + "_lo") or [], d.get(metric + "_hi") or []
        if not x or any(v is None for v in list(x) + list(y) + list(lo) + list(hi)):
            continue
        ax.fill_between([0, *x], [0, *lo], [0, *hi], color=color, alpha=0.35, lw=0)
        ax.plot([0, *x], [0, *y], color=color, ls=ls, lw=1.25)
        ax.plot(x, y, "o", color=color, ms=3.5, markeredgecolor="white", markeredgewidth=0.35)


def _plot_tradeoff_time(time_blob: dict, img: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    for name in ("Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf"):
        p = Path("/usr/share/fonts/truetype/msttcorefonts") / name
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    })
    dev = json.loads(summary_path("deviation_budget").read_text())
    B = dev["B"]
    xb = list(range(len(B)))
    objects = [
        ("bottle", "Bt", "#3A8FB7"),
        ("bunny", "Bn", "#E1A100"),
        ("big_screwer", "Pg", "#2E8B57"),
        ("mug", "Mg", "#D55E00"),
        ("pitcher", "Pt", "#7A68A6"),
    ]
    budget = [
        (0, "refinement", "R_dec", r"$R_{\mathrm{dec}}$"),
        (1, "refinement", "R0_P0", r"$R_0(\mathcal{A}_0)$"),
        (2, "repair", "R_pass", r"$R_{\mathrm{pass}}$"),
        (3, "repair", "R0_P0", r"$R_0(\mathcal{A}_0)$"),
    ]
    anytime = [
        (4, 0, "refinement", "R_dec", r"$R_{\mathrm{dec}}$", False),
        (4, 1, "refinement", "R0", r"$R_0$", True),
        (5, 0, "repair", "R_pass", r"$R_{\mathrm{pass}}$", False),
        (5, 1, "repair", "R0", r"$R_0$", True),
    ]
    obj_handles = [
        Line2D([0], [0], color=color, marker="o", lw=1.25, ms=3.2,
               markeredgecolor="white", markeredgewidth=0.35, label=lab)
        for _oid, lab, color in objects
    ]
    method_handles = [
        Line2D([0], [0], color="#C43C3C", ls="-", marker="o", lw=1.25, ms=3.5,
               markeredgecolor="white", markeredgewidth=0.35, label="ESDP-CMA"),
        Line2D([0], [0], color="#3A8FB7", ls="--", marker="o", lw=1.25, ms=3.5,
               markeredgecolor="white", markeredgewidth=0.35, label="HGDP-CMA"),
    ]

    def _fit_legend(fig, handles, ncol, x_center, y_leg, target_w):
        spacing = 0.4
        leg = None
        renderer = fig.canvas.get_renderer()
        for _ in range(6):
            if leg is not None:
                leg.remove()
            leg = fig.legend(
                handles=handles, frameon=False, loc="upper center", ncol=ncol,
                bbox_to_anchor=(x_center, y_leg), columnspacing=spacing,
                handlelength=1.5, handletextpad=0.25, fontsize=7,
            )
            fig.canvas.draw()
            width = leg.get_window_extent(renderer).width / fig.get_window_extent(renderer).width
            if abs(width - target_w) < 0.03:
                break
            spacing *= target_w / max(width, 0.05)
        return leg

    def _pair_titles(fig, axes, left, right):
        fig.canvas.draw()
        pos = [ax.get_position() for ax in axes]
        for i, j, text in ((0, 1, left), (2, 3, right)):
            fig.text(
                (pos[i].x0 + pos[j].x1) / 2, pos[i].y1 + 0.03, text,
                ha="center", va="bottom", fontsize=7,
            )

    # Print size for the 1x2 figure*. Left is 4x1. The right stack is this
    # budget row plus b_traj_row at figsize (5.19, 1.96). Heights match.
    text_w, left_w, left_h = 7.16, 1.85, 2.62
    right_w, dev_h = text_w - left_w - 0.12, 0.93
    fig = plt.figure(figsize=(right_w, dev_h))
    budget_axes = []
    for c, kind, key, ylabel in budget:
        ax = fig.add_subplot(1, 4, c + 1)
        budget_axes.append(ax)
        for oid, _lab, color in objects:
            y = dev["objects"][oid][kind][key]
            ax.plot(xb, y, color=color, lw=1.25)
            ax.plot(xb, y, "o", color=color, ms=3.2, markeredgecolor="white", markeredgewidth=0.35)
        show = [0, 2, 4, 6, 8]
        ax.set_xticks(show)
        ax.set_xticklabels(["0" if B[i] == 0 else f"{B[i]:g}" for i in show], fontsize=6)
        ax.tick_params(axis="x", pad=1)
        ax.set_ylabel(ylabel, fontsize=7, labelpad=1)
        ax.set_xlabel(r"$B_{\mathrm{def}}$")
        _style_rate_ax(ax)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.28, top=0.86, wspace=0.55)
    _pair_titles(fig, budget_axes, r"(e)–(f)  Refinement", r"(g)–(h)  Repair")
    fig.canvas.draw()
    pos = [ax.get_position() for ax in budget_axes]
    inv = fig.transFigure.inverted()
    y_leg = min(
        ax.xaxis.get_label().get_window_extent(fig.canvas.get_renderer()).transformed(inv).y0
        for ax in budget_axes
    ) - 0.01
    _fit_legend(
        fig, obj_handles, 5, (pos[0].x0 + pos[3].x1) / 2, y_leg,
        0.72 * (pos[3].x1 - pos[0].x0),
    )
    fig.savefig(img / "dev_budget.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(img / "dev_budget.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    fig = plt.figure(figsize=(left_w, left_h))
    anytime_axes = []
    titles = (
        r"(a)  Refinement",
        r"(b)  Refinement",
        r"(c)  Repair",
        r"(d)  Repair",
    )
    for c, (_old, _row, kind, metric, ylabel, _show_x) in enumerate(anytime):
        ax = fig.add_subplot(4, 1, c + 1)
        anytime_axes.append(ax)
        _draw_anytime(ax, time_blob, kind, metric, min_tasks=60)
        ax.set_title(titles[c], loc="left", fontsize=7, pad=0.5)
        ax.set_ylabel(ylabel, fontsize=7, labelpad=1)
        if c == 3:
            ax.set_xlabel(r"Mean $T_{\mathrm{opt}}$ (s)", fontsize=6.5, labelpad=0.5)
        ax.tick_params(axis="x", labelsize=6, pad=0.4)
        _style_rate_ax(ax)
    fig.subplots_adjust(left=0.23, right=0.98, bottom=0.10, top=0.98, hspace=1.05)
    fig.canvas.draw()
    pos = anytime_axes[-1].get_position()
    inv = fig.transFigure.inverted()
    y_leg = anytime_axes[-1].xaxis.get_label().get_window_extent(
        fig.canvas.get_renderer()
    ).transformed(inv).y0 - 0.004
    fig.legend(
        handles=method_handles, frameon=False, loc="upper center", ncol=2,
        bbox_to_anchor=((pos.x0 + pos.x1) / 2, y_leg),
        handlelength=1.5, handletextpad=0.25, fontsize=6.5,
        columnspacing=0.6,
    )
    fig.savefig(img / "anytime_cost.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(img / "anytime_cost.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def downstream_summary(campaign: str = CAMPAIGN) -> dict:
    out = with_prior({"summary_version": SUMMARY_VERSION, "objects": {}})
    for oid in OBJECT_IDS:
        equal_path = downstream_dir(oid, campaign) / "e08_fixed_m_trials.jsonl"
        equal_rows = [
            json.loads(line)
            for line in equal_path.read_text().splitlines()
            if line.strip()
        ] if equal_path.is_file() else []
        equal_tasks = aggregate_task_method(
            candidate_rows(equal_rows, (10,), n_mc=256, seed=20260921),
            (10,),
        )
        equal = {}
        for method in ("Min-J-C1", "Random-C1", "Max-J-C1"):
            rows = [r for r in equal_tasks if r.get("method") == method]
            values = [
                float(r["success_at_10"])
                for r in rows
                if r.get("success_at_10") is not None
            ]
            equal[method] = {
                "n_tasks": len({r.get("task_id") for r in rows}),
                "success_at_10": float(np.mean(values)) if values else None,
            }
        policy_path = downstream_policy_dir(oid, campaign) / "full_plan_policies.jsonl"
        policy_rows = matching_rows(policy_path, campaign=campaign)
        policy = {}
        for name in ("fixed_mode", "path_only", "hybrid"):
            rows = [r for r in policy_rows if r.get("policy") == name]
            policy[name] = {
                "n_tasks": len(_by_task(rows)),
                "full_plan_success": _mean_by_task(
                    rows,
                    lambda r: bool(r.get("full_plan_success")),
                ),
            }
            if name == "hybrid":
                policy[name]["graph_pass"] = _mean_by_task(
                    rows,
                    lambda r: bool(r.get("graph_pass")),
                )
        out["objects"][oid] = {"equal_cstar": equal, "policy": policy}
    write_json_atomic(summary_path("downstream", campaign), out)
    return out


def summary(campaign: str = CAMPAIGN) -> dict:
    e02_p = summary_path("e02_paper_rank_summary", campaign)
    if not e02_p.is_file():
        e02_p = summary_path("e02_rank_summary", campaign)
    e02 = json.loads(e02_p.read_text()) if e02_p.is_file() else {}
    opt = optimization_summary(campaign)
    dev = deviation_budget(campaign)
    tr = time_r0(campaign)
    down = downstream_summary(campaign)
    complete = e02_p.is_file()
    for oid in OBJECT_IDS:
        cohorts = json.loads((RAL_V2_ROOT / oid / "paired_cohorts.json").read_text())
        n_seed = len(cohorts["optimizer_seeds"])
        n_ref = len(cohorts["refinement_test"]) * n_seed
        n_rep = len(cohorts["repair_test"]) * n_seed
        block = (opt.get("objects") or {}).get(oid) or {}
        objectives = block.get("objectives") or {}
        main = block.get("main") or {}
        complete = complete and all(
            int((objectives.get(method) or {}).get("n_trials") or 0) >= n_ref
            for method in SOFT_OBJECTIVES
        )
        complete = complete and int((main.get("refinement") or {}).get("n_trials") or 0) >= n_ref
        complete = complete and int((main.get("repair") or {}).get("n_trials") or 0) >= n_rep
        complete = complete and len(_trials(oid, "refinement", (HARD_METHOD,))) >= n_ref
        complete = complete and len(_trials(oid, "repair", (HARD_METHOD,))) >= n_rep
        down_block = (down.get("objects") or {}).get(oid) or {}
        complete = complete and all(
            int(v.get("n_tasks") or 0) > 0
            for v in (down_block.get("equal_cstar") or {}).values()
        )
        complete = complete and all(
            int(v.get("n_tasks") or 0) > 0
            for v in (down_block.get("policy") or {}).values()
        )
    report = with_prior({
        "summary_version": SUMMARY_VERSION,
        "status": "complete" if complete else "partial",
        "e02": e02.get("objects"),
        "optimization": opt.get("objects"),
        "deviation": dev.get("objects"),
        "time_r0": tr.get("objects"),
        "downstream": down.get("objects"),
    })
    dest = summary_path("summary", campaign)
    write_json_atomic(dest, report)
    write_json_atomic(RAL_V2_ROOT / "paper_run_manifest.json", with_prior({
        "summary": str(dest),
        "source": CAMPAIGN,
    }))
    return report


def _by_task(rows: list[dict]) -> dict[str, list]:
    out = defaultdict(list)
    for r in rows:
        out[r.get("task_id")].append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=CAMPAIGN)
    ap.add_argument(
        "--stage",
        default="all",
        choices=("optimization", "deviation", "time_r0", "downstream", "all"),
    )
    args = ap.parse_args()
    if args.stage == "optimization":
        optimization_summary(args.campaign)
    elif args.stage == "deviation":
        deviation_budget(args.campaign)
    elif args.stage == "time_r0":
        time_r0(args.campaign)
    elif args.stage == "downstream":
        downstream_summary(args.campaign)
    else:
        summary(args.campaign)
    print("wrote", args.stage, args.campaign)


if __name__ == "__main__":
    main()
