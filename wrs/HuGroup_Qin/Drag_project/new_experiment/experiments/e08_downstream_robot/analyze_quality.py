"""Analyze E08 release-quality trials: best-of-P, paired outcomes, CDF."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from new_experiment.common.results_io import write_json
from new_experiment.paths import ensure_pythonpath

P_SWEEP_DEFAULT = (1, 5, 10, 20, 50, 100, 200)
METHODS = ("Min-J-C1", "Random-C1", "Max-J-C1", "Max-W1", "Min-J-C2", "Random-C2", "Max-J-C2", "Max-W2")
DELTA_BASELINES = ("Random-C1", "Max-J-C1", "Max-W1", "Random-C2", "Max-J-C2", "Max-W2")
TIE_REL = 0.05


def _bool(value) -> bool:
    return value in (True, 1, "1", "True", "true")


def _mean_ci(values, *, B: int, seed: int):
    x = np.asarray(values, dtype=np.float64)
    if len(x) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = np.asarray([np.mean(x[rng.integers(0, len(x), size=len(x))]) for _ in range(B)])
    return {
        "mean": float(x.mean()),
        "lo": float(np.quantile(means, 0.025)),
        "hi": float(np.quantile(means, 0.975)),
        "n": int(len(x)),
    }


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def _spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(_rankdata(x), _rankdata(y))[0, 1])


def _load(path: Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _ordered_attempts(rows: list[dict]) -> list[dict]:
    attempts = [r for r in rows if _bool(r.get("counts_toward_budget"))]
    attempts.sort(key=lambda r: int(float(r.get("skeleton_rank") or 0)))
    return attempts


def _row_length(row: dict):
    for key in ("L_full", "L_rel"):
        L = row.get(key)
        if L is not None and L != "":
            return float(L)
    return None


def best_of_p(attempts: list[dict], p: int) -> float:
    """Shortest successful full joint length in first p attempts; +inf if none."""
    best = float("inf")
    for row in attempts[:p]:
        if not _bool(row.get("skeleton_success")):
            continue
        L = _row_length(row)
        if L is None:
            continue
        best = min(best, L)
    return best


def mc_success_at_p(
    attempts: list[dict],
    p: int,
    *,
    n_mc: int,
    rng: np.random.Generator,
) -> float:
    """Pr(random order finds a success within first p counting attempts)."""
    flags = np.asarray([_bool(r.get("skeleton_success")) for r in attempts], dtype=bool)
    n = len(flags)
    if n == 0 or p <= 0:
        return 0.0
    if not flags.any():
        return 0.0
    p_eff = min(int(p), n)
    hits = 0
    for _ in range(int(n_mc)):
        order = rng.permutation(n)
        hits += int(flags[order[:p_eff]].any())
    return hits / float(n_mc)


def scan_metrics(
    rows: list[dict],
    p_sweep: tuple[int, ...],
    *,
    n_mc: int = 256,
    seed: int = 0,
) -> dict:
    attempts = _ordered_attempts(rows)
    first = None
    for i, row in enumerate(attempts, start=1):
        if _bool(row.get("skeleton_success")):
            first = i
            break
    n_skel = int(float(rows[0].get("n_skel_total") or 0))
    scan_cap = int(float(rows[0].get("scan_cap") or 0)) or n_skel
    budget = int(float(rows[0].get("skeleton_budget") or 0))
    unlimited = budget <= 0
    target = n_skel if n_skel > 0 else len(attempts)
    if not unlimited:
        target = min(target, budget, scan_cap if scan_cap > 0 else target)
    exhausted = first is not None or len(attempts) >= target or (n_skel == 0 and len(rows) > 0)
    L_star = best_of_p(attempts, len(attempts)) if attempts else float("inf")
    rng = np.random.default_rng(
        _seed_from(seed, rows[0].get("task_id"), rows[0].get("candidate_id"), rows[0].get("method"))
    )
    success_at = {}
    length_at = {}
    for p in p_sweep:
        if first is None and not exhausted:
            success_at[p] = None
            length_at[p] = None
        else:
            success_at[p] = mc_success_at_p(attempts, p, n_mc=n_mc, rng=rng)
            length_at[p] = best_of_p(attempts, p)
    return {
        "n_attempted": len(attempts),
        "first_success_attempt": first,
        "success_at_p": success_at,
        "length_at_p": length_at,
        "L_star": L_star,
        "any_success": first is not None,
        "exhausted": exhausted,
        "j_shgdp": float(rows[0]["initial_j_shgdp"]),
        "n_skel_total": n_skel,
        "candidate_id": rows[0]["candidate_id"],
        "replicate": int(float(rows[0].get("replicate") or 0)),
        "skel_order_mode": rows[0].get("skel_order_mode"),
    }


def _seed_from(*parts) -> int:
    payload = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")



def candidate_rows(
    trials: list[dict],
    p_sweep: tuple[int, ...] = P_SWEEP_DEFAULT,
    *,
    n_mc: int = 256,
    seed: int = 0,
) -> list[dict]:
    buckets = defaultdict(list)
    for row in trials:
        key = (
            row["task_id"],
            row["grasp_subset"],
            row["action_type"],
            row["method"],
            int(float(row.get("replicate") or 0)),
            row["candidate_id"],
        )
        buckets[key].append(row)
    out = []
    for key, rows in buckets.items():
        metrics = scan_metrics(rows, p_sweep, n_mc=n_mc, seed=seed)
        out.append({
            "task_id": key[0],
            "grasp_subset": key[1],
            "action_type": key[2],
            "method": key[3],
            "replicate": key[4],
            "candidate_id": key[5],
            **metrics,
        })
    return out


def paired_outcome(a: float | None, b: float | None, *, tie_rel: float = TIE_REL) -> str:
    """Compare L* with +inf = failure. Returns win/tie/loss for a vs b."""
    if a is None or b is None:
        return "missing"
    a_ok = np.isfinite(a)
    b_ok = np.isfinite(b)
    if a_ok and not b_ok:
        return "win"
    if b_ok and not a_ok:
        return "loss"
    if not a_ok and not b_ok:
        return "tie"
    denom = max(min(a, b), 1e-12)
    if abs(a - b) / denom < float(tie_rel):
        return "tie"
    return "win" if a < b else "loss"


def aggregate_task_method(rows: list[dict], p_sweep: tuple[int, ...]) -> list[dict]:
    """Average across replicates within (task, method)."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["task_id"], row["grasp_subset"], row["action_type"], row["method"])].append(row)
    out = []
    for (tid, subset, action, method), group in buckets.items():
        group = sorted(group, key=lambda r: int(r["replicate"]))
        entry = {
            "task_id": tid,
            "grasp_subset": subset,
            "action_type": action,
            "method": method,
            "n_replicates": len(group),
            "j_shgdp": float(np.mean([r["j_shgdp"] for r in group])),
            "n_skel_total": float(np.mean([r["n_skel_total"] for r in group])),
            "candidate_ids": sorted({r["candidate_id"] for r in group}),
            "by_replicate": {int(r["replicate"]): r for r in group},
        }
        for p in p_sweep:
            succ = [float(r["success_at_p"][p]) for r in group if r["success_at_p"][p] is not None]
            entry[f"success_at_{p}"] = float(np.mean(succ)) if succ else None
        Ls = []
        for r in group:
            v = r.get("L_star")
            if v is None:
                continue
            Ls.append(float(v) if np.isfinite(v) else float("inf"))
        entry["L_star_all"] = Ls
        finite = [L for L in Ls if np.isfinite(L)]
        if not Ls:
            entry["L_star"] = None
        elif not finite:
            entry["L_star"] = float("inf")
        else:
            entry["L_star"] = float(np.mean(finite))
        out.append(entry)
    return out


def _outcome_rates(outcomes: list[str]) -> dict:
    n = len(outcomes)
    if n == 0:
        return {"win": None, "tie": None, "loss": None, "n": 0}
    return {
        "win": outcomes.count("win") / n,
        "tie": outcomes.count("tie") / n,
        "loss": outcomes.count("loss") / n,
        "n": n,
    }


def _bootstrap_rate(values: list[float], *, B: int, seed: int) -> dict:
    return _mean_ci(values, B=B, seed=seed)


def analyze(
    rows_path: Path,
    out_dir: Path,
    *,
    B: int,
    seed: int,
    p_sweep: tuple[int, ...] = P_SWEEP_DEFAULT,
    tie_rel: float = TIE_REL,
    n_mc: int = 256,
):
    raw = candidate_rows(_load(rows_path), p_sweep, n_mc=n_mc, seed=seed)
    tasks = aggregate_task_method(raw, p_sweep)

    cells = []
    cell_buckets = defaultdict(list)
    for row in tasks:
        cell_buckets[(row["grasp_subset"], row["action_type"], row["method"])].append(row)
    for key, rows in sorted(cell_buckets.items()):
        cell = {
            "grasp_subset": key[0],
            "action_type": key[1],
            "method": key[2],
            "n_tasks": len(rows),
        }
        for p in p_sweep:
            succ = [r[f"success_at_{p}"] for r in rows if r[f"success_at_{p}"] is not None]
            cell[f"success_at_{p}"] = _mean_ci(succ, B=B, seed=seed + p)
        finite = [
            r["L_star"] for r in rows
            if r["L_star"] is not None and np.isfinite(r["L_star"])
        ]
        cell["L_star_given_success"] = _mean_ci(finite, B=B, seed=seed + 100)
        cells.append(cell)

    pairs = []
    for subset, action in sorted({(r["grasp_subset"], r["action_type"]) for r in tasks}):
        maps = {
            method: {
                r["task_id"]: r
                for r in tasks
                if r["grasp_subset"] == subset and r["action_type"] == action and r["method"] == method
            }
            for method in METHODS
        }
        for baseline in DELTA_BASELINES:
            common = sorted(set(maps["Min-J-C1"]) & set(maps[baseline]))
            if not common:
                continue
            entry = {
                "grasp_subset": subset,
                "action_type": action,
                "comparison": f"Min-J-C1 minus {baseline}",
                "baseline": baseline,
                "n_tasks": len(common),
            }
            for p in p_sweep:
                d_succ = []
                for tid in common:
                    a = maps["Min-J-C1"][tid]
                    b = maps[baseline][tid]
                    sa = a[f"success_at_{p}"]
                    sb = b[f"success_at_{p}"]
                    if sa is not None and sb is not None:
                        d_succ.append(float(sa) - float(sb))
                entry[f"delta_success_at_{p}"] = _mean_ci(d_succ, B=B, seed=seed + 30 + p)
                task_win_p, task_tie_p, task_loss_p = [], [], []
                for tid in common:
                    a = maps["Min-J-C1"][tid]
                    b = maps[baseline][tid]
                    reps = sorted(set(a["by_replicate"]) & set(b["by_replicate"]))
                    outcomes = []
                    for rep in reps:
                        la = a["by_replicate"][rep]["length_at_p"][p]
                        lb = b["by_replicate"][rep]["length_at_p"][p]
                        if la is None or lb is None:
                            continue
                        outcomes.append(paired_outcome(float(la), float(lb), tie_rel=tie_rel))
                    if not outcomes:
                        continue
                    rates = _outcome_rates(outcomes)
                    task_win_p.append(rates["win"])
                    task_tie_p.append(rates["tie"])
                    task_loss_p.append(rates["loss"])
                entry[f"paired_outcome_at_{p}"] = {
                    "win": _bootstrap_rate(task_win_p, B=B, seed=seed + 60 + p),
                    "tie": _bootstrap_rate(task_tie_p, B=B, seed=seed + 70 + p),
                    "loss": _bootstrap_rate(task_loss_p, B=B, seed=seed + 80 + p),
                    "n": len(task_win_p),
                }
            task_win, task_tie, task_loss, rel_gaps = [], [], [], []
            for tid in common:
                a = maps["Min-J-C1"][tid]
                b = maps[baseline][tid]
                reps = sorted(set(a["by_replicate"]) & set(b["by_replicate"]))
                outs = []
                for rep in reps:
                    ra = a["by_replicate"][rep]
                    rb = b["by_replicate"][rep]
                    La = ra.get("L_star")
                    Lb = rb.get("L_star")
                    if La is None or Lb is None:
                        continue
                    outs.append(paired_outcome(float(La), float(Lb), tie_rel=tie_rel))
                    if np.isfinite(La) and np.isfinite(Lb):
                        rel_gaps.append((float(La) - float(Lb)) / max(float(Lb), 1e-12))
                if not outs:
                    continue
                rates = _outcome_rates(outs)
                task_win.append(rates["win"])
                task_tie.append(rates["tie"])
                task_loss.append(rates["loss"])
            entry["paired_outcome_L_star"] = {
                "win": _bootstrap_rate(task_win, B=B, seed=seed + 40),
                "tie": _bootstrap_rate(task_tie, B=B, seed=seed + 41),
                "loss": _bootstrap_rate(task_loss, B=B, seed=seed + 42),
                "n": len(task_win),
            }
            entry["rel_L_gap_given_both_success"] = _mean_ci(
                rel_gaps, B=B, seed=seed + 50,
            )
            pairs.append(entry)

    thresholds = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0, 12.0]
    cdfs = []
    for subset, action, method in sorted({
        (r["grasp_subset"], r["action_type"], r["method"]) for r in tasks
    }):
        rows = [
            r for r in tasks
            if r["grasp_subset"] == subset and r["action_type"] == action and r["method"] == method
        ]
        task_hits = []
        for r in rows:
            Ls = r.get("L_star_all") or []
            if not Ls:
                continue
            task_hits.append(Ls)
        entry = {
            "grasp_subset": subset,
            "action_type": action,
            "method": method,
            "n_tasks": len(task_hits),
            "points": [],
        }
        for thr in thresholds:
            vals = [
                float(np.mean([float(L <= thr) for L in Ls]))
                for Ls in task_hits
            ]
            entry["points"].append({
                "L": thr,
                **_mean_ci(vals, B=B, seed=seed + int(thr * 10)),
            })
        cdfs.append(entry)

    unique = {}
    for row in raw:
        if row["method"] == "Max-W1":
            continue
        key = (row["task_id"], row["grasp_subset"], row["action_type"], row["candidate_id"])
        unique[key] = row
    unique_rows = list(unique.values())
    correlations = []
    for subset, action in sorted({(r["grasp_subset"], r["action_type"]) for r in unique_rows}):
        rows = [r for r in unique_rows if r["grasp_subset"] == subset and r["action_type"] == action]
        Lstar = []
        js = []
        w1 = []
        for r in rows:
            L = r.get("L_star")
            if L is None or not np.isfinite(L):
                continue
            Lstar.append(L)
            js.append(r["j_shgdp"])
            w1.append(np.log1p(r["n_skel_total"]))
        minj = {
            r["task_id"]: r for r in tasks
            if r["method"] == "Min-J-C1" and r["grasp_subset"] == subset and r["action_type"] == action
        }
        maxw = {
            r["task_id"]: r for r in tasks
            if r["method"] == "Max-W1" and r["grasp_subset"] == subset and r["action_type"] == action
        }
        same = [
            tid for tid in set(minj) & set(maxw)
            if set(minj[tid]["candidate_ids"]) == set(maxw[tid]["candidate_ids"])
        ]
        correlations.append({
            "grasp_subset": subset,
            "action_type": action,
            "n_candidates": len(rows),
            "rho_j_Lstar": _spearman(js, Lstar),
            "rho_log_w1_Lstar": _spearman(w1, Lstar),
            "frac_minj_equals_maxw1": (len(same) / len(set(minj) & set(maxw))) if (set(minj) & set(maxw)) else None,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    blob = {
        "p_sweep": list(p_sweep),
        "tie_rel": tie_rel,
        "cells": cells,
        "pairs": pairs,
        "cdfs": cdfs,
        "correlations": correlations,
        "n_candidate_rows": len(raw),
        "n_task_rows": len(tasks),
    }
    write_json(out_dir / "e08_quality_analysis.json", blob)
    with (out_dir / "e08_quality_tasks.csv").open("w", encoding="utf-8", newline="") as f:
        fields = [
            "task_id", "grasp_subset", "action_type", "method", "n_replicates",
            "j_shgdp", "n_skel_total", "L_star",
        ]
        for p in p_sweep:
            fields.append(f"success_at_{p}")
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(tasks)
    (out_dir / "e08_quality_table.tex").write_text(
        render_latex_table(cells, pairs, correlations, p_sweep=p_sweep),
        encoding="utf-8",
    )
    print(
        f"[e08/quality/analyze] candidates={len(raw)} tasks={len(tasks)} "
        f"cells={len(cells)} pairs={len(pairs)} -> {out_dir}"
    )
    return blob


def _fmt(cell, key, *, nd=3, signed=False):
    if not cell or cell.get(key) is None or cell[key].get("mean") is None:
        return "--"
    v = cell[key]["mean"]
    if not np.isfinite(v):
        return r"$+\infty$"
    return f"${v:+.{nd}f}$" if signed else f"${v:.{nd}f}$"


def render_latex_table(cells, pairs, correlations, *, p_sweep):
    by = {(c["grasp_subset"], c["action_type"], c["method"]): c for c in cells}
    pair_by = {(p["grasp_subset"], p["action_type"], p["baseline"]): p for p in pairs}
    names = {
        "Min-J-C1": r"$\min J_{\rm shgdp}$",
        "Random-C1": r"Random",
        "Max-J-C1": r"$\max J_{\rm shgdp}$",
        "Max-W1": r"$\max W_1$",
        "Min-J-C2": r"$\min J_{\rm shgdp}$ ($C^\star{=}2$)",
        "Random-C2": r"Random ($C^\star{=}2$)",
        "Max-J-C2": r"$\max J_{\rm shgdp}$ ($C^\star{=}2$)",
        "Max-W2": r"$\max W_2$",
    }
    lines = []
    subsets = sorted({c["grasp_subset"] for c in cells}) or ["G10"]
    actions = sorted({c["action_type"] for c in cells}) or ["release"]
    for subset in subsets:
        for action in actions:
            present = [m for m in METHODS if (subset, action, m) in by]
            if not present:
                continue
            n = next((by[subset, action, m]["n_tasks"] for m in present), 0)
            p_show = tuple(p for p in (1, 10, 50, 200) if p in p_sweep) or tuple(p_sweep[:4])
            n_col = 1 + len(p_show) + 1
            lines.append(
                rf"\multicolumn{{{n_col}}}{{l}}{{\textit{{{subset} / {action} ($N{{=}}{n}$)}}}} \\"
            )
            lines.append(r"\midrule")
            for method in present:
                cell = by.get((subset, action, method))
                succ = " & ".join(_fmt(cell, f"success_at_{p}") for p in p_show)
                lines.append(
                    f"{names[method]} & {succ} & "
                    f"{_fmt(cell, 'L_star_given_success', nd=2)} \\\\"
                )
            for baseline in DELTA_BASELINES:
                if baseline not in present:
                    continue
                pair = pair_by.get((subset, action, baseline))
                outcomes = (pair or {}).get("paired_outcome_L_star") or {}

                def _outcome_mean(key):
                    cell = outcomes.get(key)
                    if not isinstance(cell, dict) or cell.get("mean") is None:
                        return "--"
                    return f"{cell['mean']:.2f}"

                win, tie, loss = (
                    _outcome_mean("win"), _outcome_mean("tie"), _outcome_mean("loss")
                )
                d_succ = " & ".join(
                    _fmt(pair, f"delta_success_at_{p}", signed=True) for p in p_show
                )
                lines.append(
                    rf"$\Delta$ vs {names.get(baseline, baseline)} & "
                    f"{d_succ} & "
                    f"{win}/{tie}/{loss} \\\\"
                )
            lines.append(r"\midrule")
    body = "\n".join(lines).rstrip("\n").removesuffix(r"\midrule").rstrip()
    corr_parts = []
    for c in correlations:
        rj = "--" if c.get("rho_j_Lstar") is None else f"{c['rho_j_Lstar']:.3f}"
        rw = "--" if c.get("rho_log_w1_Lstar") is None else f"{c['rho_log_w1_Lstar']:.3f}"
        fr = "--" if c["frac_minj_equals_maxw1"] is None else f"{c['frac_minj_equals_maxw1']:.2f}"
        corr_parts.append(
            f"{c['grasp_subset']}: $\\rho(J,L^\\star)={rj}$, "
            f"$\\rho(\\log W_1,L^\\star)={rw}$, "
            f"$\\min J=\\max W_1$: {fr}"
        )
    corr_note = " ".join(corr_parts) or "pending"
    p_show = tuple(p for p in (1, 10, 50, 200) if p in p_sweep) or tuple(p_sweep[:4])
    heads = " & ".join(rf"Success@{p}$\uparrow$" for p in p_show)
    spec = "l" + "c" * (len(p_show) + 1)
    return (
        r"""\begin{table*}[t]
\centering
\begin{threeparttable}
\caption{Downstream full-path quality on equal-$C^\star{=}1$ trajectories ($G_{10}$).}
\label{tab:downstream_quality}
\begin{tabular}{"""
        + spec
        + r"""}
\toprule
\textbf{Group}
& """
        + heads
        + r"""
& $L^\star\downarrow$ \\
\midrule
"""
        + body
        + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\footnotesize
\item [Note 1] Success@$P$: Monte Carlo over random skeleton orders; $L^\star$: shortest successful $L_{\rm full}$ over the full skeleton scan. Failures are $+\infty$ in paired comparisons.
\item [Note 2] $\Delta$ rows: Success deltas; win/tie/loss is the paired $L^\star$ outcome (relative gap $<5\%$ = tie).
\item [Note 3] """
        + corr_note
        + r"""
\end{tablenotes}
\end{threeparttable}
\end{table*}
"""
    )


def main():
    ensure_pythonpath()
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p-sweep", default="1,5,10,20,50,100,200")
    ap.add_argument("--tie-rel", type=float, default=TIE_REL)
    ap.add_argument("--n-mc", type=int, default=256)
    args = ap.parse_args()
    p_sweep = tuple(int(x) for x in args.p_sweep.split(",") if x.strip())
    analyze(
        Path(args.rows), Path(args.output),
        B=args.bootstrap, seed=args.seed, p_sweep=p_sweep, tie_rel=args.tie_rel,
        n_mc=args.n_mc,
    )


if __name__ == "__main__":
    main()
