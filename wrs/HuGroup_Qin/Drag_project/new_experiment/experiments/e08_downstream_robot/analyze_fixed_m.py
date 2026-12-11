"""Analyze E08 path-existence trials: Success@P, existence, attempts, W1 baseline."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from new_experiment.common.results_io import write_json
from new_experiment.paths import ensure_pythonpath

P_SWEEP_DEFAULT = (1, 3, 5, 10)
PAPER_P = (1, 5, 10)
STYLE_C1 = {
    "methods": ("Min-J-C1", "Random-C1", "Max-J-C1", "Max-W1", "Oracle"),
    "core_methods": ("Min-J-C1", "Random-C1", "Max-J-C1"),
    "delta_baselines": ("Random-C1", "Max-J-C1", "Max-W1", "Oracle"),
    "paper_names": {
        "Min-J-C1": r"$\min J_{\rm shgdp}$",
        "Random-C1": r"Random",
        "Max-J-C1": r"$\max J_{\rm shgdp}$",
        "Max-W1": r"$\max W_1$",
        "Oracle": r"Oracle",
    },
    "delta_names": {
        "Random-C1": r"$\Delta$ Random",
        "Max-J-C1": r"$\Delta\max J$",
        "Max-W1": r"$\Delta\max W_1$",
        "Oracle": r"$\Delta$ Oracle",
    },
    "c_star": 1,
    "w_note": r"$\max W_1$: most $C{=}1$ skeletons on that task. Oracle: hindsight-best unique $C^\star{=}1$ candidate (earliest success).",
}
STYLE_C2 = {
    "methods": ("Min-J-C2", "Random-C2", "Max-J-C2", "Max-W1", "Oracle"),
    "core_methods": ("Min-J-C2", "Random-C2", "Max-J-C2"),
    "delta_baselines": ("Random-C2", "Max-J-C2", "Max-W1", "Oracle"),
    "paper_names": {
        "Min-J-C2": r"$\min J_{\rm shgdp}$",
        "Random-C2": r"Random",
        "Max-J-C2": r"$\max J_{\rm shgdp}$",
        "Max-W1": r"$\max W_2$",
        "Oracle": r"Oracle",
    },
    "delta_names": {
        "Random-C2": r"$\Delta$ Random",
        "Max-J-C2": r"$\Delta\max J$",
        "Max-W1": r"$\Delta\max W_2$",
        "Oracle": r"$\Delta$ Oracle",
    },
    "c_star": 2,
    "w_note": r"$\max W_2$: most $C{=}2$ skeletons on that task. Oracle: hindsight-best unique $C^\star{=}2$ candidate (earliest success).",
}


def _style_for(rows: list[dict]) -> dict:
    methods = {r.get("method") for r in rows}
    if any(str(m).endswith("-C2") for m in methods):
        return STYLE_C2
    return STYLE_C1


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


def _scan_metrics(rows: list[dict], p_sweep: tuple[int, ...]) -> dict:
    attempts = _ordered_attempts(rows)
    first = None
    t_success = None
    t_sum = 0.0
    for i, row in enumerate(attempts, start=1):
        t_sum += float(row.get("planning_time_s") or 0.0)
        if _bool(row.get("skeleton_success")):
            first = i
            t_success = t_sum
            break
    n_skel = int(float(rows[0].get("n_skel_total") or 0))
    scan_cap = int(float(rows[0].get("scan_cap") or 0)) or n_skel
    exhausted = first is not None or len(rows) >= min(scan_cap, n_skel)
    success_at = {}
    for p in p_sweep:
        if first is not None:
            success_at[p] = first <= p
        elif len(attempts) >= p or exhausted:
            success_at[p] = False
        else:
            success_at[p] = None
    return {
        "n_attempted": len(attempts),
        "n_success": int(sum(_bool(r.get("skeleton_success")) for r in attempts)),
        "first_success_attempt": first,
        "success_at_p": success_at,
        "any_success": first is not None,
        "exhausted": exhausted,
        "attempts_to_success": first if first is not None else (len(attempts) if exhausted else None),
        "time_to_success_s": t_success if t_success is not None else (t_sum if exhausted else None),
        "planning_time_s": float(sum(float(r.get("planning_time_s") or 0.0) for r in rows)),
    }


def candidate_rows(trials: list[dict], p_sweep: tuple[int, ...] = P_SWEEP_DEFAULT) -> list[dict]:
    buckets = defaultdict(list)
    for row in trials:
        key = (
            row["task_id"],
            row["grasp_subset"],
            row["action_type"],
            row["method"],
            row["candidate_id"],
        )
        buckets[key].append(row)
    out = []
    for key, rows in buckets.items():
        metrics = _scan_metrics(rows, p_sweep)
        out.append({
            "task_id": key[0],
            "grasp_subset": key[1],
            "action_type": key[2],
            "method": key[3],
            "candidate_id": key[4],
            "evaluation_objective": rows[0].get("evaluation_objective") or "fixed_m",
            "j_shgdp": float(rows[0]["initial_j_shgdp"]),
            "j_spread": float(rows[0].get("j_spread") or 0.0),
            "n_skel_total": int(float(rows[0].get("n_skel_total") or 0)),
            "stretch": float(rows[0]["stretch"]) if rows[0].get("stretch") else None,
            "n_scanned": len(rows),
            **metrics,
        })
    return out


def add_max_w1(rows: list[dict]) -> list[dict]:
    extra = []
    by_task = defaultdict(list)
    for row in rows:
        if row["method"] == "Max-W1":
            continue
        by_task[row["task_id"], row["grasp_subset"], row["action_type"]].append(row)
    for (tid, subset, action), group in by_task.items():
        uniq = {}
        for row in group:
            uniq[row["candidate_id"]] = row
        picked = max(uniq.values(), key=lambda r: (r["n_skel_total"], -r["j_shgdp"]))
        extra.append({**picked, "method": "Max-W1"})
    return rows + extra


def add_oracle(rows: list[dict], core_methods: tuple[str, ...]) -> list[dict]:
    extra = []
    by_task = defaultdict(list)
    core = set(core_methods)
    for row in rows:
        if row["method"] not in core:
            continue
        by_task[row["task_id"], row["grasp_subset"], row["action_type"]].append(row)
    for (_, subset, action), group in by_task.items():
        uniq = {}
        for row in group:
            uniq[row["candidate_id"]] = row

        def _key(row):
            att = row["attempts_to_success"]
            att = 10**9 if att is None else att
            return (0 if row["any_success"] else 1, att, row["j_shgdp"])

        best = min(uniq.values(), key=_key)
        extra.append({**best, "method": "Oracle"})
    return rows + extra


def _cell_metrics(rows: list[dict], p_sweep: tuple[int, ...], *, B: int, seed: int) -> dict:
    cell = {"n_tasks": len(rows)}
    for p in p_sweep:
        vals = [float(r["success_at_p"][p]) for r in rows if r["success_at_p"][p] is not None]
        cell[f"success_at_{p}"] = _mean_ci(vals, B=B, seed=seed + p)
    exist = [float(r["any_success"]) for r in rows if r["exhausted"] or r["any_success"]]
    cell["success_all"] = _mean_ci(exist, B=B, seed=seed + 17)
    cell["mean_w1"] = _mean_ci(
        [float(r["n_skel_total"]) for r in rows],
        B=B, seed=seed + 16,
    )
    cell["attempts"] = _mean_ci(
        [r["attempts_to_success"] for r in rows if r["attempts_to_success"] is not None],
        B=B, seed=seed + 18,
    )
    cell["time_s"] = _mean_ci(
        [r["time_to_success_s"] for r in rows if r["time_to_success_s"] is not None],
        B=B, seed=seed + 19,
    )
    return cell


def _paired_entry(left: dict[str, dict], right: dict[str, dict], p_sweep: tuple[int, ...], *, B: int, seed: int) -> dict:
    common = sorted(set(left) & set(right))
    entry = {"n_tasks": len(common)}
    for p in p_sweep:
        diffs = []
        for tid in common:
            a = left[tid]["success_at_p"][p]
            b = right[tid]["success_at_p"][p]
            if a is None or b is None:
                continue
            diffs.append(float(a) - float(b))
        entry[f"success_at_{p}"] = _mean_ci(diffs, B=B, seed=seed + 30 + p)
    exist = []
    att = []
    tim = []
    for tid in common:
        a = left[tid]
        b = right[tid]
        if (a["exhausted"] or a["any_success"]) and (b["exhausted"] or b["any_success"]):
            exist.append(float(a["any_success"]) - float(b["any_success"]))
        if a["attempts_to_success"] is not None and b["attempts_to_success"] is not None:
            att.append(float(a["attempts_to_success"]) - float(b["attempts_to_success"]))
        if a["time_to_success_s"] is not None and b["time_to_success_s"] is not None:
            tim.append(float(a["time_to_success_s"]) - float(b["time_to_success_s"]))
    entry["success_all"] = _mean_ci(exist, B=B, seed=seed + 40)
    entry["attempts"] = _mean_ci(att, B=B, seed=seed + 41)
    entry["time_s"] = _mean_ci(tim, B=B, seed=seed + 42)
    return entry


def analyze(rows_path: Path, out_dir: Path, *, B: int, seed: int, p_sweep: tuple[int, ...] = P_SWEEP_DEFAULT):
    loaded = candidate_rows(_load(rows_path), p_sweep)
    style = _style_for(loaded)
    methods = style["methods"]
    min_j = methods[0]
    raw = add_oracle(add_max_w1(loaded), style["core_methods"])
    cells = []
    cell_buckets = defaultdict(list)
    for row in raw:
        cell_buckets[(row["grasp_subset"], row["action_type"], row["method"])].append(row)
    for key, rows in sorted(cell_buckets.items()):
        cell = {
            "grasp_subset": key[0],
            "action_type": key[1],
            "method": key[2],
            **_cell_metrics(rows, p_sweep, B=B, seed=seed),
        }
        cells.append(cell)

    pairs = []
    for subset, action in sorted({(r["grasp_subset"], r["action_type"]) for r in raw}):
        maps = {
            method: {
                r["task_id"]: r
                for r in raw
                if r["grasp_subset"] == subset and r["action_type"] == action and r["method"] == method
            }
            for method in methods
        }
        for baseline in style["delta_baselines"]:
            common = sorted(set(maps[min_j]) & set(maps[baseline]))
            if not common:
                continue
            entry = {
                "grasp_subset": subset,
                "action_type": action,
                "method": f"Delta-vs-{baseline}",
                "comparison": f"{min_j} minus {baseline}",
                "baseline": baseline,
                **_paired_entry(maps[min_j], maps[baseline], p_sweep, B=B, seed=seed),
            }
            pairs.append(entry)

    unique_buckets = defaultdict(list)
    for row in raw:
        if row["method"] in ("Max-W1", "Oracle"):
            continue
        unique_buckets[row["task_id"], row["grasp_subset"], row["action_type"], row["candidate_id"]].append(row)
    unique = []
    for key, rows in unique_buckets.items():
        unique.append({
            "task_id": key[0],
            "grasp_subset": key[1],
            "action_type": key[2],
            "candidate_id": key[3],
            "j_shgdp": rows[0]["j_shgdp"],
            "n_skel_total": rows[0]["n_skel_total"],
            "any_success": float(np.mean([r["any_success"] for r in rows])),
            "success_at_1": float(np.mean([
                r["success_at_p"][1] for r in rows if r["success_at_p"][1] is not None
            ])) if any(r["success_at_p"][1] is not None for r in rows) else None,
        })
    correlations = []
    for subset, action in sorted({(r["grasp_subset"], r["action_type"]) for r in unique}):
        rows = [r for r in unique if r["grasp_subset"] == subset and r["action_type"] == action]
        s1 = [r["success_at_1"] for r in rows if r["success_at_1"] is not None]
        js = [r["j_shgdp"] for r in rows if r["success_at_1"] is not None]
        w1 = [np.log1p(r["n_skel_total"]) for r in rows if r["success_at_1"] is not None]
        correlations.append({
            "grasp_subset": subset,
            "action_type": action,
            "n_candidates": len(rows),
            "rho_j_log_w1": _spearman(
                [r["j_shgdp"] for r in rows],
                [np.log1p(r["n_skel_total"]) for r in rows],
            ),
            "rho_j_success_at_1": _spearman(js, s1),
            "rho_log_w1_success_at_1": _spearman(w1, s1),
            "rho_j_any_success": _spearman(
                [r["j_shgdp"] for r in rows],
                [r["any_success"] for r in rows],
            ),
            "rho_log_w1_any_success": _spearman(
                [np.log1p(r["n_skel_total"]) for r in rows],
                [r["any_success"] for r in rows],
            ),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    blob = {
        "p_sweep": list(p_sweep),
        "c_star": style["c_star"],
        "cells": cells,
        "pairs": pairs,
        "correlations": correlations,
        "n_candidate_rows": len(raw),
    }
    write_json(out_dir / "e08_fixed_m_analysis.json", blob)
    fields = [
        "task_id", "grasp_subset", "action_type", "method", "candidate_id",
        "j_shgdp", "n_skel_total", "n_scanned", "n_attempted", "n_success",
        "first_success_attempt", "any_success", "exhausted",
        "attempts_to_success", "time_to_success_s", "planning_time_s",
    ]
    for p in p_sweep:
        fields.append(f"success_at_{p}")
    with (out_dir / "e08_fixed_m_candidates.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in raw:
            flat = dict(row)
            for p, val in row.get("success_at_p", {}).items():
                flat[f"success_at_{p}"] = val
            writer.writerow(flat)
    (out_dir / "e08_downstream_table.tex").write_text(
        render_latex_table(cells, pairs, correlations, p_sweep=p_sweep, style=style),
        encoding="utf-8",
    )
    print(
        f"[e08/fixed-m/analyze] candidates={len(raw)} cells={len(cells)} "
        f"pairs={len(pairs)} -> {out_dir}"
    )
    return blob


def _fmt(cell: dict | None, key: str, *, nd: int, signed: bool = False) -> str:
    if not cell or cell.get(key) is None or cell[key].get("mean") is None:
        return "--"
    v = cell[key]["mean"]
    if signed:
        return f"${v:+.{nd}f}$"
    return f"${v:.{nd}f}$"


def _rho_note(correlations: list[dict]) -> str:
    if not correlations:
        return r"Spearman $\rho(J_{\rm shgdp},\log W_1)$ pending."
    bits = []
    for c in correlations:
        rho = c.get("rho_j_log_w1")
        rho_js = c.get("rho_j_success_at_1")
        rho_ws = c.get("rho_log_w1_success_at_1")
        rho_s = "--" if rho is None else f"{rho:.3f}"
        js = "--" if rho_js is None else f"{rho_js:.3f}"
        ws = "--" if rho_ws is None else f"{rho_ws:.3f}"
        bits.append(
            rf"{c['grasp_subset']}: $\rho(J,\log W_1)={rho_s}$, "
            rf"$\rho(J,{{\rm Success@1}})={js}$, "
            rf"$\rho(\log W_1,{{\rm Success@1}})={ws}$"
        )
    return " ".join(bits)


def render_latex_table(
    cells: list[dict],
    pairs: list[dict],
    correlations: list[dict],
    *,
    p_sweep: tuple[int, ...],
    style: dict | None = None,
) -> str:
    style = style or STYLE_C1
    methods = style["methods"]
    paper_names = style["paper_names"]
    delta_baselines = style["delta_baselines"]
    delta_names = style["delta_names"]
    c_star = int(style["c_star"])
    by = {(c["grasp_subset"], c["action_type"], c["method"]): c for c in cells}
    pair_by = {(p["grasp_subset"], p["action_type"], p["baseline"]): p for p in pairs}
    subsets = sorted({c["grasp_subset"] for c in cells}) or ["G10"]
    actions = sorted({c["action_type"] for c in cells}) or ["release"]
    n_rows = len(methods) + len(delta_baselines)
    lines = []
    for subset in subsets:
        for action in actions:
            n = next(
                (by[subset, action, m]["n_tasks"] for m in methods if (subset, action, m) in by),
                0,
            )
            gname = subset.replace("G", r"$G_{") + r"}$"
            lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{subset} / {action} ($N{{=}}{n}$)}}}} \\")
            lines.append(r"\midrule")
            for i, method in enumerate(methods):
                cell = by.get((subset, action, method))
                vals = " & ".join(_fmt(cell, f"success_at_{p}", nd=3) for p in PAPER_P)
                gcol = rf"\multirow{{{n_rows}}}{{*}}{{{gname}}}" if i == 0 else ""
                lines.append(
                    f"{gcol} & {paper_names[method]} & {vals} & "
                    f"{_fmt(cell, 'success_all', nd=3)} & "
                    f"{_fmt(cell, 'attempts', nd=2)} & "
                    f"{_fmt(cell, 'time_s', nd=1)} \\\\"
                )
            for baseline in delta_baselines:
                cell = pair_by.get((subset, action, baseline))
                vals = " & ".join(_fmt(cell, f"success_at_{p}", nd=3, signed=True) for p in PAPER_P)
                lines.append(
                    f" & {delta_names[baseline]} & {vals} & "
                    f"{_fmt(cell, 'success_all', nd=3, signed=True)} & "
                    f"{_fmt(cell, 'attempts', nd=2, signed=True)} & "
                    f"{_fmt(cell, 'time_s', nd=1, signed=True)} \\\\"
                )
            lines.append(r"\midrule")
    body = "\n".join(lines).rstrip("\n").removesuffix(r"\midrule").rstrip()
    cap = (
        rf"Downstream planning on equal-$C^\star{{=}}{c_star}$ trajectories "
        r"($G_{10}$, regrasp and IK-switch)."
    )
    note1 = (
        rf"$\min/\max J_{{\rm shgdp}}$: lowest/highest $J_{{\rm shgdp}}$ among equal-$C^\star{{=}}{c_star}$ "
        rf"candidates. Random: a random equal-$C^\star$ trajectory. {style['w_note']}"
    )
    note2 = (
        rf"Success@$P$: at least one success in the first $P$ IK-realizable $C{{=}}{c_star}$ "
        r"skeletons (dense drag, linear depart, RRT-Connect, linear approach). "
        r"Success@all: at least one success after exhausting the scan. "
        r"Attempts/Time: mean to first success, or until exhaustion if none succeeds."
    )
    return (
        r"""\begin{table*}[t]
\centering
\begin{threeparttable}
\caption{"""
        + cap
        + r"""}
\label{tab:downstream_results}
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{llcccccc}
\toprule
\textbf{G}
& \textbf{Group}
& Success@1$\uparrow$
& Success@5$\uparrow$
& Success@10$\uparrow$
& Success@all$\uparrow$
& Attempts$\downarrow$
& Time$\downarrow$ \\
\midrule
"""
        + body
        + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\footnotesize
\item [Note 1] """
        + note1
        + r"""
\item [Note 2] """
        + note2
        + r"""
\item [Note 3] $\Delta$: paired $\min J_{\rm shgdp}$ minus the named baseline. Positive Success $\Delta$ and negative Attempts/Time $\Delta$ favor $\min J_{\rm shgdp}$. Oracle is the hindsight-best unique candidate on that task.
\item [Note 4] """
        + _rho_note(correlations)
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
    ap.add_argument("--p-sweep", default="1,3,5,10")
    args = ap.parse_args()
    p_sweep = tuple(int(x) for x in args.p_sweep.split(",") if x.strip())
    analyze(Path(args.rows), Path(args.output), B=args.bootstrap, seed=args.seed, p_sweep=p_sweep)


if __name__ == "__main__":
    main()
