"""Generate paper-numbered result tables and comparison plots from a fresh run."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from new_experiment.ral_v2.analytic_rerun.common import read, rows, save
from new_experiment.ral_v2.analytic_rerun.protocol import fig7_rates, score_means
from new_experiment.ral_v2.analytic_rerun.studies import prefix_success
from new_experiment.ral_v2.refinement_run import _select_j_shgdp, _select_under_budget

BUDGETS = [0, .025, .05, .1, .2, .4, .8, 1.6, 3.2]
KINDS = ("refinement", "repair")
METHODS = ("cma_j_esdp", "cma_hard")
COLORS = ("#267246", "#236ba4")
POLICIES = (("fixed_mode", "Fix"), ("path_only", "ESDP-Stay"), ("hybrid", "ESDP-Both"))


def figure(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def counting(chosen, initial):
    if chosen is None or not chosen["hard_pass"]:
        return (0, 0, 0)
    cost = chosen["c_star"]
    before = math.inf if initial is None else initial
    return (1, int(cost == 0), int(cost < before))


def timed_curves(root, objects):
    verification = {}
    for obj in objects:
        verification[obj] = {}
        for kind in KINDS:
            folder = root / "artifacts" / f"timing_{obj}_{kind}"
            records = read(folder / "timing_curve_rows.json")
            verification[obj][kind] = {}
            for method, ks in (("cma_j_esdp", (10,)), ("cma_hard", (10, 30, 60, 110))):
                matched = [r for r in records if r["method"] == method]
                if len(matched) != 30:
                    raise ValueError(f"Incomplete timing verification cohort {obj} {kind} {method}")
                verification[obj][kind][method] = [
                    {"K": k, "time_s": float(np.mean([r["ks_runtime"][str(k)] for r in matched])),
                     **dict(zip(("R_pass", "R0", "R_dec"), np.mean([
                         counting(r["ks_outcomes"][str(k)], r["initial_c_star"]) for r in matched
                     ], axis=0).tolist()))}
                    for k in ks]
    return verification


def numeric_curves(root, m):
    metrics, examples = {}, {}
    for obj in m["objects"]:
        metrics[obj] = {}
        for kind in KINDS:
            base = root / "data" / obj / "results" / f"RAL_paired_{m['campaign']}_G20_{kind}"
            audit = rows(root / "data" / obj / "paired_audit_v1/tasks.jsonl")
            a0 = {row["task_id"] for row in audit if row["g20_witness_stratum"] == "c0"}
            trials = [r for r in rows(base / "trials.jsonl") if r["method"] in METHODS]
            if len(trials) != 360:
                raise ValueError(f"Expected 180 trials per method: {obj} {kind}")
            budget, prefix = [], {method: [] for method in METHODS}
            for trial in trials:
                blob = read(base / trial["candidate_json"])
                verified = blob["verified"]
                method = trial["method"]
                stops = (1, 3, 5, 10) if method == "cma_j_esdp" else (10, 30, 60, 110)
                prefix[method].append([counting(_select_j_shgdp(verified[:k+1]),
                                                trial["initial_c_star"]) for k in stops])
                if method == "cma_j_esdp":
                    selected = [_select_under_budget(verified, bound) for bound in BUDGETS]
                    budget.append((trial["task_id"] in a0, [
                        counting(c, trial["initial_c_star"]) for c in selected
                    ]))
                    if trial["seed"] == 0:
                        examples[(obj, kind, trial["task_id"])] = (base, trial, blob, selected)
            samples = np.asarray([data for _, data in budget], dtype=float)
            eligible = np.asarray([flag for flag, _ in budget])
            metrics[obj][kind] = {
                "budget": samples.mean(axis=0).tolist(),
                "budget_R0_A0": samples[eligible, :, 1].mean(axis=0).tolist(),
                "verification": {k: np.mean(v, axis=0).tolist() for k, v in prefix.items()},
            }
    return metrics, examples


def plot_fig6(output, root, m, clocks, curves, examples):
    objects = m["objects"]
    panels = (("refinement", "R_dec", 2), ("refinement", "R0", 1),
              ("repair", "R_pass", 0), ("repair", "R0", 1))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for top, bottom, (kind, metric, col) in zip(*axes, panels):
        for method, color, ks in zip(METHODS, COLORS, ((1, 3, 5, 10), (10, 30, 60, 110))):
            ys = np.asarray([curves[obj][kind]["verification"][method] for obj in objects])[:, :, col]
            top.plot(ks, ys.mean(axis=0), "-o", color=color, label=method)
            top.fill_between(ks, ys.min(axis=0), ys.max(axis=0), color=color, alpha=.15)
            by_obj = [clocks[obj][kind][method] for obj in objects]
            xs = np.mean([[r["time_s"] for r in v] for v in by_obj], axis=0)
            values = np.array([[r[metric] for r in v] for v in by_obj])
            bottom.plot(xs, values.mean(axis=0), "-o", color=color, label=method)
            bottom.fill_between(xs, values.min(axis=0), values.max(axis=0), color=color, alpha=.15)
        top.set(title=f"{kind} {metric}", xlabel="Verified proposals", ylim=(0, 1.05))
        bottom.set(xlabel="Fresh local optimization time (s)", ylabel=metric, ylim=(0, 1.05))
    axes[0][0].legend(fontsize=8)
    figure(fig, output, "fig6-verification")
    fig, axs = plt.subplots(1, 4, figsize=(13, 3))
    for ax, (kind, label, col) in zip(axs, (("refinement", "R_dec", 2), ("refinement", "R0 on A0", None),
                                           ("repair", "R_pass", 0), ("repair", "R0 on A0", None))):
        for obj in objects:
            rec = curves[obj][kind]
            values = rec["budget_R0_A0"] if col is None else np.asarray(rec["budget"])[:, col]
            ax.plot(range(len(BUDGETS)), values, "-o", ms=3, label=obj)
        ax.set(title=kind, ylabel=label, ylim=(0, 1.05), xlabel="Deformation budget",
               xticks=list(range(len(BUDGETS)))[::2], xticklabels=BUDGETS[::2])
    axs[0].legend(fontsize=7)
    figure(fig, output, "fig6-deformation")
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.ral_v2.analytic_rerun.steps import config
    from experiment.trajectory_cache.bspline_paths import resample_once
    from new_experiment.ral_v2.analytic_rerun.common import activate

    activate(root)
    fig, axes = plt.subplots(2, 6, figsize=(15, 6))
    cases = (("mug", "refinement", "d3549251"), ("bunny", "refinement", "9a864230"),
             ("big_screwer", "refinement", "8ca186e6"), ("bottle", "repair", "48ab17d1"),
             ("big_screwer", "repair", "c3b2366f"), ("mug", "repair", "46234e89"))
    for i, (obj, kind, prefix) in enumerate(cases):
        mapping = read(root / "artifacts" / f"freeze_{obj}" / "migration_audit.json")["replacements"]
        ids = [k[2] for k in examples if k[:2] == (obj, kind) and k[2].startswith(prefix)]
        if not ids:
            ids = [v for k, v in mapping.items() if k.startswith(prefix)]
        if len(ids) != 1:
            raise ValueError(f"Missing frozen illustration {obj} {prefix}")
        path, trial, blob, picks = examples[(obj, kind, ids[0])]
        cfg = make_repair_config(config(obj))
        top, bottom = axes[:, i]
        with np.load(path / trial["candidate_npz"], allow_pickle=False) as z:
            initial = z["initial_se2"]
            top.plot(initial[:, 0], initial[:, 1], color=".5")
            lookup = {c["candidate_id"]: i for i, c in enumerate(blob["soft"])}
            for budget, chosen in zip(BUDGETS, picks):
                if not chosen or chosen["candidate_id"] == "tau0":
                    continue
                ctrl = z["soft_ctrl"][lookup[chosen["candidate_id"]]]
                se2 = resample_once(ctrl, **cfg.resample_kwargs, degree=cfg.degree).se2
                top.plot(se2[:, 0], se2[:, 1], label=f"{budget:g}")
            top.scatter(initial[[0, -1], 0], initial[[0, -1], 1], s=12, c="black")
        top.set(title=obj, aspect="equal", xlabel="x (m)", ylabel="y (m)")
        bottom.plot(range(len(BUDGETS)), [np.nan if p is None else p["j_shgdp"] for p in picks], "-o")
        bottom.set(xlabel="Deformation budget", ylabel="J_HGDP",
                   xticks=list(range(len(BUDGETS)))[::2], xticklabels=BUDGETS[::2])
    figure(fig, output, "fig6-frozen-trajectories")


def plot_fig7(output, root, m, curves):
    objects = m["objects"]
    results = {obj: [row for p in sorted((root / "artifacts").glob(f"fig7_{obj}_*/rows.json"))
                     for row in read(p)] for obj in objects}
    ks = [1, 3, 5, 10]
    per = {}
    for obj in objects:
        eligible = [r for r in results[obj] if not r.get("skip")]
        by_ks = read(root / "artifacts" / f"timing_{obj}_refinement/timing_curve_rows.json")
        timing = [r for r in by_ks if r["method"] == "cma_j_esdp"]
        per[obj] = {"R_dec": [r[2] for r in curves[obj]["refinement"]["verification"]["cma_j_esdp"]],
                    "R0": [r[1] for r in curves[obj]["refinement"]["verification"]["cma_j_esdp"]],
                    "T_opt": [float(np.mean([r["ks_runtime"][str(k)] for r in timing])) for k in ks],
                    "rates": np.mean([fig7_rates(r) for r in eligible], axis=0).tolist()}
    prepared = read(root / "fig7_graph_reuse_20261128/component_reuse_v3/PREPARED.json")
    published_keys = {r["key"] for r in prepared["records"]}
    population = [r for data in results.values() for r in data if r["key"] in published_keys]
    if {r["key"] for r in population} != published_keys:
        raise ValueError("Primary Fig.7 timing cohort differs from the publication.")
    supplement = read(root / "artifacts/fig7_c2_supplement/planning_rows.json")
    population.extend(r for r in supplement if r["planning_performed"])
    output_rows = output / "fig7-timing-trials.jsonl"
    output_rows.write_text("".join(json.dumps(r) + "\n" for r in population), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        "paper_fig7_metrics", root.parents[1] / "paper/imgs_program/task_time_c.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.DATA_C = output_rows
    components = original._bar_stats()
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for ax, name in zip(axes[0], ("R_dec", "R0", "T_opt")):
        values = np.asarray([per[obj][name] for obj in objects])
        ax.plot(ks, values.mean(axis=0), "-o")
        ax.fill_between(ks, values.min(axis=0), values.max(axis=0), alpha=.18)
        ax.set(xlabel="Verified shortlist size", ylabel=name, xticks=ks)
    rates = np.mean([per[o]["rates"] for o in objects], axis=0)
    axes[1][0].bar(["Fitted", "Selected", "With fallback"], rates[:3], color=COLORS[1])
    axes[1][0].set(ylabel="Full-plan success", ylim=(0, 1.05))
    plot = axes[1][1]
    transitions = [k for k in original.GROUPS if k in components]
    for idx, transition in enumerate(transitions):
        vals = components[transition]["mean"]
        plot.bar(idx-.18, sum(vals[:2]), .34, color=COLORS[1], label="Fitted" if idx == 0 else None)
        plot.bar(idx+.18, sum(vals[2:]), .34, color=COLORS[0], label="Selected" if idx == 0 else None)
    plot.set(ylabel="Local total time (s)", xticks=range(len(transitions)),
             xticklabels=[f"{a}→{b}" for a, b in transitions])
    if transitions:
        plot.legend()
    axes[1][2].axis("off")
    figure(fig, output, "fig7-shortlist-and-planning")
    save(output / "fig7-data.json", {"by_object": per, "timing_groups": {
        f"{a}->{b}": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in metrics.items()}
        for (a,b), metrics in components.items()}})


def plot_fig8(output, root, m):
    objects = m["objects"]
    data = {"objects": objects, "panel_a": {}, "panel_b": {}}
    for obj in objects:
        a = root / "artifacts" / f"score_select_{obj}"
        cohort = read(a / "cohort.json")
        means = score_means(read(a / "rows.json"), cohort["task_ids"])
        data["panel_a"][obj] = {"n_tasks": 30, "methods": {
            label: means[key] for key, label in
            (("min_j", "Min-J-C1"), ("random", "Random-C1"), ("max_j", "Max-J-C1"))}}
        raw = read(root / "artifacts" / f"downstream_{obj}/rows.json")
        audit = {r["task_id"]: r for r in rows(root / "data" / obj / "paired_audit_v1/tasks.jsonl")}
        if len(cohort["task_ids"]) != 30 or len({r["task_id"] for r in raw}) != 40:
            raise ValueError(f"Unexpected Fig.8 denominator for {obj}")
        policies = {}
        for key, label in POLICIES:
            valid, success = [], []
            for record in raw:
                if key == "fixed_mode":
                    ok = audit[record["task_id"]]["straight_scores"]["G20"]["hard_pass"]
                elif key == "path_only":
                    ok = record["path_only_graph_valid"]
                else:
                    ok = record["saved_c_star"] is not None and math.isfinite(record["saved_c_star"])
                valid.append(ok)
                plan = record["outcomes"].get(record["assignments"].get(key))
                success.append(bool(plan and prefix_success(plan, 50)))
            policies[label] = {"graph_pass": float(np.mean(valid)), "full_plan_success": float(np.mean(success))}
        data["panel_b"][obj] = {"n_tasks": 40, "policies": policies}
    save(output / "fig8-data.json", data)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5))
    labels = ["Min-J-C1", "Random-C1", "Max-J-C1"]
    a.bar(labels, [np.mean([data["panel_a"][o]["methods"][k]["success_at_10"] for o in objects]) for k in labels])
    a.set(title="Fixed release count", ylabel="Success@10", ylim=(0, 1.05))
    keys = [label for _, label in POLICIES]
    for i, metric in enumerate(("graph_pass", "full_plan_success")):
        b.bar(np.arange(3) + (i-.5)*.32,
              [np.mean([data["panel_b"][o]["policies"][k][metric] for o in objects]) for k in keys],
              width=.32, label=metric)
    b.set(title="Planning policies", xticks=range(3), xticklabels=keys, ylim=(0, 1.05)); b.legend()
    figure(fig, output, "fig8-downstream")


def plot_fig9(output, root):
    ral = root.parent
    discre = read(ral / "fig9_dense_c0_sensitivity_20261127/summary.json")
    gate = read(ral / "alpha_e_new_ebm_g20_20261127/ks10_dense_grid_v1/metrics_all_v1/summary.json")
    if discre["n_tasks"] != 30 or discre["n_evaluations"] != 750 or gate["n_tasks"] != 261:
        raise ValueError("Incomplete final parameter sensitivity cohorts.")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    grid = discre["grid"]
    eta = sorted({row["alpha"] for row in grid})
    tau = sorted({row["tau_joint_deg"] for row in grid})
    for ax, key in zip(axes, ("R0", "mean_c_star")):
        values = {(row["alpha"], row["tau_joint_deg"]): row[key] for row in grid}
        image = ax.imshow([[values[e,t] for e in eta] for t in tau], origin="lower")
        ax.set(title=key, xlabel="Resampling scale", ylabel="Joint step (deg)",
               xticks=range(len(eta)), xticklabels=eta, yticks=range(len(tau)), yticklabels=tau)
        fig.colorbar(image, ax=ax)
    alphas = [float(a) for a in gate["alphas"]]
    for name in ("rho_j", "ap", "s10"):
        axes[2].plot(alphas, [gate["macro"][str(a)][name] for a in alphas], "-o", label=name)
    axes[2].set(xlabel="Gate sharpness"); axes[2].legend()
    figure(fig, output, "fig9-sensitivity")
    save(output / "fig9-data.json", {"discretization": discre, "gate": gate})


def main(root, output):
    output.mkdir(parents=True, exist_ok=True)
    m = read(root / "manifest.json")
    summary = root / "artifacts/summary"
    for name in ("table_I.tex", "optimization.csv", "results.json"):
        shutil.copyfile(summary / name, output / name)
    clocks = timed_curves(root, m["objects"])
    curves, examples = numeric_curves(root, m)
    save(output / "fig6-data.json", {"verification_timing": clocks, "curves": curves, "budgets": BUDGETS})
    plot_fig6(output, root, m, clocks, curves, examples)
    plot_fig7(output, root, m, curves)
    plot_fig8(output, root, m)
    plot_fig9(output, root)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())

