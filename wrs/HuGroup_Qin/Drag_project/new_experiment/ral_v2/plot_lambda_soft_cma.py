"""Plot Soft-CMA Lambda sweep: R0(B) + tie -ΔJ^(0.25)(B)."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from new_experiment.common.bootstrap import parent_cluster_bootstrap
from new_experiment.common.results_io import load_json, write_json
from new_experiment.experiments.cal_joint.e04_pareto_lib import select_under_budget
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

ensure_pythonpath()

from matplotlib import font_manager
for _p in (
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
):
    font_manager.fontManager.addfont(_p)
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 14,
    "lines.linewidth": 2.2,
})

DPI = 300
LAMBDAS_DEFAULT = (0.05, 0.1, 0.25, 0.5, 1.0)
COLORS = {
    0.05: "#1f77b4",
    0.1: "#ff7f0e",
    0.25: "#d62728",
    0.5: "#2ca02c",
    1.0: "#9467bd",
}


def _rows(results: Path) -> list[dict]:
    return [json.loads(l) for l in (results / "trials.jsonl").read_text().splitlines() if l.strip()]


def _verified_report(row: dict, results: Path) -> tuple[list[dict], float]:
    blob = load_json(results / row["candidate_json"])
    verified = []
    for c in blob.get("verified") or []:
        cc = dict(c)
        # Fixed report meter Lambda=0.25.
        cc["j_shgdp"] = float(cc.get("j_shgdp_025", cc["j_shgdp"]))
        verified.append(cc)
    j0 = float(row.get("initial_j_shgdp_025", row["initial_j_shgdp"]))
    return verified, j0


def freeze_grid(by_lam: dict[float, tuple[Path, list[dict]]], split: str) -> np.ndarray:
    all_b = {0.0}
    for _, (res, rows) in by_lam.items():
        for r in rows:
            if r["split"] != split or r["method"] != "cma_j_esdp":
                continue
            verified, _ = _verified_report(r, res)
            for c in verified:
                if bool(c.get("hard_pass")) and np.isfinite(float(c["j_dev"])):
                    all_b.add(float(c["j_dev"]))
    return np.asarray(sorted(all_b), dtype=np.float64)


def curves_for_lambda(results: Path, rows: list[dict], split: str, grid: np.ndarray):
    trial = {}
    for r in rows:
        if r["split"] != split or r["method"] != "cma_j_esdp":
            continue
        verified, j0 = _verified_report(r, results)
        trial[(r["task_id"], int(r["seed"]))] = {
            "parent_id": r["task_id"],
            "verified": verified,
            "c0": float(r["initial_c_star"]),
            "j0": j0,
        }
    if not trial:
        return None
    r0_mat, dj_mat, parents = [], [], []
    for t in trial.values():
        parents.append(t["parent_id"])
        r0_row, dj_row = [], []
        for b in grid:
            sel = select_under_budget(t["verified"], float(b))
            if sel is None:
                r0_row.append(0.0)
                dj_row.append(np.nan)
            else:
                r0_row.append(1.0 if float(sel["c_star"]) == 0.0 else 0.0)
                if float(sel["c_star"]) == float(t["c0"]) and float(t["c0"]) > 0.0:
                    dj_row.append(float(t["j0"]) - float(sel["j_shgdp"]))
                else:
                    dj_row.append(np.nan)
        r0_mat.append(r0_row)
        dj_mat.append(dj_row)
    r0 = np.asarray(r0_mat)
    dj = np.asarray(dj_mat)
    lo, hi = [], []
    for j in range(grid.size):
        boot = parent_cluster_bootstrap(parents, r0[:, j].tolist(), seed=j, n_boot=500)
        lo.append(boot["lo"])
        hi.append(boot["hi"])
    return {
        "n": len(trial),
        "R0": np.mean(r0, axis=0),
        "R0_lo": np.asarray(lo),
        "R0_hi": np.asarray(hi),
        "neg_dj": np.nanmean(dj, axis=0),
        "n_tie": np.sum(np.isfinite(dj), axis=0),
    }


def plot_sweep(
    by_lam: dict[float, Path],
    *,
    split: str,
    out: Path,
) -> Path:
    loaded = {}
    for lam, res in sorted(by_lam.items()):
        rows = _rows(res)
        loaded[float(lam)] = (res, rows)
    grid = freeze_grid(loaded, split)
    curves = {}
    for lam, (res, rows) in loaded.items():
        c = curves_for_lambda(res, rows, split, grid)
        if c is not None:
            curves[lam] = c
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "lambda_soft_cma_curves.json", {
        "split": split,
        "B": grid.tolist(),
        "lambdas": sorted(curves),
        "methods": {
            str(lam): {
                "n": int(c["n"]),
                "R0": c["R0"].tolist(),
                "R0_lo": c["R0_lo"].tolist(),
                "R0_hi": c["R0_hi"].tolist(),
                "neg_dj": np.where(np.isfinite(c["neg_dj"]), c["neg_dj"], None).tolist(),
                "n_tie": c["n_tie"].tolist(),
            }
            for lam, c in curves.items()
        },
    })

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))
    handles, labels = [], []
    for lam in sorted(curves):
        c = curves[lam]
        color = COLORS.get(lam, None)
        h, = axes[0].plot(grid, c["R0"], color=color, lw=2.2)
        axes[0].fill_between(grid, c["R0_lo"], c["R0_hi"], alpha=0.12, color=color)
        axes[1].plot(grid, c["neg_dj"], color=color, lw=2.2)
        nt = c["n_tie"]
        axes[1].plot(grid, nt / max(1.0, float(np.max(nt))), ls="--", alpha=0.65, color=color, lw=1.8)
        handles.append(h)
        labels.append(rf"$\Lambda={lam:g}$ (n={c['n']})")
    axes[0].set_ylabel(r"$R_0$")
    axes[1].set_ylabel(r"tie $-\Delta J_{\rm shgdp}^{(0.25)}$")
    for ax in axes:
        ax.set_xlabel(r"deviation budget $B$", labelpad=4)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0.0)
    from matplotlib.lines import Line2D
    style = [
        Line2D([0], [0], color="k", ls="-", lw=2.2, label=r"tie $-\Delta J_{\rm shgdp}^{(0.25)}$"),
        Line2D([0], [0], color="k", ls="--", lw=1.8, label=r"scaled $n_{\rm tie}$"),
    ]
    fig.legend(handles, labels, loc="upper center", ncol=min(5, len(handles)), bbox_to_anchor=(0.5, 1.02))
    fig.legend(style, [s.get_label() for s in style], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.94))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "lambda_soft_cma.png", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / "lambda_soft_cma.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="bottle")
    ap.add_argument("--split", default="refinement_calibration")
    ap.add_argument("--root", default="", help="parent dir with lam_* subdirs")
    ap.add_argument("--lambdas", nargs="+", type=float, default=list(LAMBDAS_DEFAULT))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    root = Path(args.root) if args.root else (
        RAL_V2_ROOT / args.object_id / "results" / "RAL_E03_lambda_soft_cma"
    )
    by = {}
    for lam in args.lambdas:
        # Prefer dedicated sweep dirs; fall back to matched_v3 for 0.25.
        cand = [
            root / f"lam_{lam:g}",
            root / f"lam_{lam}",
        ]
        if abs(float(lam) - 0.25) < 1e-12:
            cand.append(RAL_V2_ROOT / args.object_id / "results" / "RAL_E03_matched_v3")
        hit = next((p for p in cand if (p / "trials.jsonl").is_file()), None)
        if hit is None:
            print(f"[skip] Lambda={lam}: no trials.jsonl under {cand[0]}")
            continue
        by[float(lam)] = hit
        print(f"Lambda={lam}: {hit}")
    if not by:
        raise SystemExit("no lambda results found")
    out = Path(args.out) if args.out else (root / "plots")
    wrote = plot_sweep(by, split=args.split, out=out)
    paper = Path(__file__).resolve().parents[2] / "paper" / "imgs" / "appendix"
    paper.mkdir(parents=True, exist_ok=True)
    for name in ("lambda_soft_cma.png", "lambda_soft_cma.pdf"):
        src = wrote / name
        if src.is_file():
            dst = paper / name
            dst.write_bytes(src.read_bytes())
            print("copied", dst)
    print("wrote", wrote)


if __name__ == "__main__":
    main()
