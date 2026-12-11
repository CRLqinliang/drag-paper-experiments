"""Sync recovery_regions_v2 numeric results into paper/main.tex (best-effort)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(x, nd=3):
    if x is None:
        return "--"
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return "--"


def _frac(n_rec, n_tot=30):
    if n_rec is None:
        return "--"
    return f"{int(n_rec)}/{int(n_tot)}"


def _seed_counts(summary: dict | None, n_tot: int = 30) -> dict[str, int] | None:
    if not summary:
        return None
    per = summary.get("R3_per_seed") or summary.get("R_per_seed") or {}
    out: dict[str, int] = {}
    for k, v in per.items():
        try:
            out[str(k)] = int(round(float(v) * n_tot))
        except Exception:
            continue
    # Prefer absolute counts if present
    abs_counts = summary.get("n_recovered_per_seed") or {}
    for k, v in abs_counts.items():
        out[str(k)] = int(v)
    return out or None


def _holdout_summary(root: Path) -> dict:
    cells = []
    for seed in (0, 1, 2):
        p = root / "holdout_eval" / f"holdout_r{seed}.json"
        d = _load(p)
        if not d or not d.get("complete"):
            continue
        cells.append(
            {
                "seed": seed,
                "n_recovered": int(d.get("n_recovered") or 0),
                "n_tasks": len(d.get("task_ids") or d.get("tasks") or []),
                "mean_j_shgdp_rec": d.get("mean_j_shgdp_rec"),
                "mean_j_dev_rec": d.get("mean_j_dev_rec"),
            }
        )
    if not cells:
        return {}
    n_tot = cells[0]["n_tasks"] or 30
    rates = [c["n_recovered"] / max(1, c["n_tasks"]) for c in cells]
    return {
        "cells": cells,
        "n_tot": n_tot,
        "n_recovered_per_seed": {str(c["seed"]): c["n_recovered"] for c in cells},
        "R_mean": sum(rates) / len(rates),
        "n_recovered_total": sum(c["n_recovered"] for c in cells),
        "n_trials": sum(c["n_tasks"] for c in cells),
    }


def _secondary_from_cells(root: Path, phase: str) -> dict:
    """Aggregate secondary metrics from completed cell JSONs."""
    js = []
    if phase == "holdout":
        paths = [root / "holdout_eval" / f"holdout_r{s}.json" for s in (0, 1, 2)]
    else:
        paths = [root / "full_protocol" / f"{phase}_r{s}.json" for s in (0, 1, 2)]
    j_vals, d_vals, rt_vals, n_reg = [], [], [], []
    for p in paths:
        d = _load(p)
        if not d:
            continue
        for t in d.get("tasks") or []:
            if not t.get("recovered"):
                continue
            if t.get("j_shgdp") is not None:
                j_vals.append(float(t["j_shgdp"]))
            elif t.get("J_shgdp") is not None:
                j_vals.append(float(t["J_shgdp"]))
            if t.get("j_dev") is not None:
                d_vals.append(float(t["j_dev"]))
            elif t.get("J_dev") is not None:
                d_vals.append(float(t["J_dev"]))
            el = t.get("elapsed_sec") or t.get("elapsed_s")
            if el is not None:
                rt_vals.append(float(el))
            nr = t.get("n_regions_final")
            if nr is not None:
                n_reg.append(float(nr))
    out = {}
    if j_vals:
        out["mean_j_shgdp_rec"] = sum(j_vals) / len(j_vals)
    if d_vals:
        out["mean_j_dev_rec"] = sum(d_vals) / len(d_vals)
    if rt_vals:
        out["mean_runtime_rec_s"] = sum(rt_vals) / len(rt_vals)
    if n_reg:
        out["mean_n_regions_final_rec"] = sum(n_reg) / len(n_reg)
    return out


def _replace_once(text: str, pattern: str, repl: str) -> tuple[str, bool]:
    text2, n = re.subn(pattern, repl, text, count=1, flags=re.M)
    return text2, n > 0


def sync(out_root: Path, tex_path: Path) -> int:
    knee = _load(out_root / "knee_union.json") or _load(out_root / "union_cal" / "knee_union.json")
    stage2 = _load(out_root / "union_cal" / "stage2_union_results.json")
    dev = _load(out_root / "full_protocol" / "summary_development.json")
    conf = _load(out_root / "full_protocol" / "summary_confirmation.json")
    matched = _load(out_root / "matched_baseline" / "summary.json")
    structure = _load(out_root / "structure_screen" / "selected.json")
    holdout = _holdout_summary(out_root)
    dev_sec = _secondary_from_cells(out_root, "development")
    conf_sec = _secondary_from_cells(out_root, "confirmation")
    hold_sec = _secondary_from_cells(out_root, "holdout")

    report = {
        "knee": knee.get("best_params") if knee else None,
        "knee_metrics": knee.get("metrics") if knee else None,
        "structure": structure,
        "matched": matched,
        "development": dev,
        "confirmation": conf,
        "holdout": holdout,
        "secondary": {
            "development": dev_sec,
            "confirmation": conf_sec,
            "holdout": hold_sec,
        },
        "stage2_n": len((stage2 or {}).get("results") or []) if stage2 else 0,
    }
    out = out_root / "paper_sync_snapshot.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    tex_updated = False
    if tex_path.exists() and (dev or holdout):
        text = tex_path.read_text(encoding="utf-8")
        # Fill PENDING recovery paragraph if still present.
        pending = (
            r"Full adaptive\$\+\$union progressive development / confirmation / holdout "
            r"rates are reported once the \$26/30\$ gate and holdout evaluation complete; "
            r"legacy first-cut recovery85 numbers are not used as the main IC conclusion\."
        )
        parts = []
        if dev:
            counts = _seed_counts(dev) or {}
            c0 = counts.get("0", "--")
            c1 = counts.get("1", "--")
            c2 = counts.get("2", "--")
            gate = "passes" if dev.get("pass_26_of_30_each_seed") else "fails"
            parts.append(
                f"Full adaptive$+$union progressive development recovers "
                f"${c0}$, ${c1}$, and ${c2}$ of $30$ on seeds $0$--$2$ "
                f"(mean $R={_fmt(dev.get('R3_mean'), 3)}$) and {gate} the $26/30$ gate"
            )
            if conf:
                cc = _seed_counts(conf) or {}
                parts.append(
                    f"confirmation seeds recover "
                    f"${cc.get('0','--')}$, ${cc.get('1','--')}$, ${cc.get('2','--')}$ of $30$ "
                    f"(mean $R={_fmt(conf.get('R3_mean'), 3)}$)"
                )
            if holdout:
                hc = holdout.get("n_recovered_per_seed") or {}
                parts.append(
                    f"pre-frozen holdout recovers "
                    f"${hc.get('0','--')}$, ${hc.get('1','--')}$, ${hc.get('2','--')}$ of "
                    f"${holdout.get('n_tot', 30)}$ "
                    f"(mean $R={_fmt(holdout.get('R_mean'), 3)}$, "
                    f"total ${holdout.get('n_recovered_total')}/{holdout.get('n_trials')}$)"
                )
            if parts:
                repl = (
                    "; ".join(parts)
                    + ". Secondary recovered means: "
                    f"$\\bar J_{{\\rm shgdp}}={_fmt(dev_sec.get('mean_j_shgdp_rec'), 1)}$, "
                    f"$\\bar J_{{\\rm dev}}={_fmt(dev_sec.get('mean_j_dev_rec'), 3)}$ "
                    f"(development). "
                    "Legacy first-cut recovery85 numbers are not used as the main IC conclusion."
                )
                text2, ok = _replace_once(text, pending, repl)
                if ok:
                    text = text2
                    tex_updated = True
                else:
                    # Also try the non-escaped prose form already in the file.
                    pending2 = (
                        "Full adaptive$+$union progressive development / confirmation / holdout "
                        "rates are reported once the $26/30$ gate and holdout evaluation complete; "
                        "legacy first-cut recovery85 numbers are not used as the main IC conclusion."
                    )
                    if pending2 in text:
                        text = text.replace(pending2, repl, 1)
                        tex_updated = True

        # Insert / refresh tab:ic_recovery_rates if marker present.
        marker_begin = "% BEGIN_IC_RECOVERY_RATES"
        marker_end = "% END_IC_RECOVERY_RATES"
        if marker_begin in text and marker_end in text and (dev or holdout):
            rows = []
            if matched:
                m = matched
                ur = m.get("union_regions") or {}
                fc = m.get("first_cut") or {}
                if ur.get("n_recovered_total") is not None:
                    rows.append(
                        f"Matched panel (union) & {_frac(ur.get('n_recovered_total'), ur.get('n_trials', 39))} "
                        f"& -- & -- & -- \\\\"
                    )
                if fc.get("n_recovered_total") is not None:
                    rows.append(
                        f"Matched panel (first-cut) & {_frac(fc.get('n_recovered_total'), fc.get('n_trials', 39))} "
                        f"& -- & -- & -- \\\\"
                    )
            if dev:
                c = _seed_counts(dev) or {}
                rows.append(
                    f"Development & {_frac(sum(c.values()) if c else None, 90)} "
                    f"& {_frac(c.get('0'), 30)} & {_frac(c.get('1'), 30)} & {_frac(c.get('2'), 30)} \\\\"
                )
            if conf:
                c = _seed_counts(conf) or {}
                rows.append(
                    f"Confirmation & {_frac(sum(c.values()) if c else None, 90)} "
                    f"& {_frac(c.get('0'), 30)} & {_frac(c.get('1'), 30)} & {_frac(c.get('2'), 30)} \\\\"
                )
            if holdout:
                c = holdout.get("n_recovered_per_seed") or {}
                rows.append(
                    f"Holdout & {_frac(holdout.get('n_recovered_total'), holdout.get('n_trials', 90))} "
                    f"& {_frac(c.get('0'), holdout.get('n_tot', 30))} "
                    f"& {_frac(c.get('1'), holdout.get('n_tot', 30))} "
                    f"& {_frac(c.get('2'), holdout.get('n_tot', 30))} \\\\"
                )
            block = (
                "% BEGIN_IC_RECOVERY_RATES\n"
                "\\begin{table}[t]\n"
                "\\centering\n"
                "\\caption{Union-regions IC recovery rates (primary metric).}\n"
                "\\label{tab:ic_recovery_rates}\n"
                "\\begin{tabular}{lcccc}\n"
                "\\toprule\n"
                "\\textbf{Split} & Total & Seed 0 & Seed 1 & Seed 2 \\\\\n"
                "\\midrule\n"
                + "\n".join(rows)
                + "\n\\bottomrule\n"
                "\\end{tabular}\n"
                "\\end{table}\n"
                "% END_IC_RECOVERY_RATES"
            )
            text = re.sub(
                re.escape(marker_begin) + r".*?" + re.escape(marker_end),
                block,
                text,
                count=1,
                flags=re.S,
            )
            tex_updated = True

        if tex_updated:
            tex_path.write_text(text, encoding="utf-8")

    print(
        json.dumps(
            {
                "wrote": str(out),
                "tex_updated": tex_updated,
                "has_knee": knee is not None,
                "has_structure": structure is not None,
                "has_dev": dev is not None,
                "has_conf": conf is not None,
                "has_holdout": bool(holdout),
                "has_matched": matched is not None,
            },
            indent=2,
        )
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out_root",
        default="experiment/results/paper/bo_ic/recovery_regions_v2",
    )
    ap.add_argument("--tex", default="paper/main.tex")
    args = ap.parse_args(argv)
    return sync(Path(args.out_root), Path(args.tex))


if __name__ == "__main__":
    raise SystemExit(main())
