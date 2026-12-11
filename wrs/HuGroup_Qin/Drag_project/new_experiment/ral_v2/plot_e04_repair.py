"""Plot RAL-E04 repair full suite: soft objectives / optimizers / Hard CMA."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from new_experiment.common.bootstrap import parent_cluster_bootstrap
from new_experiment.common.results_io import load_json, write_json
from new_experiment.experiments.cal_joint.e04_pareto_lib import select_under_budget
from new_experiment.paths import ensure_pythonpath

ensure_pythonpath()

FIG1 = [
    "cma_j_pos",
    "cma_j_esdp_without_beta",
    "cma_j_best",
    "cma_j_esdp",
]
FIG2 = ["cma_j_esdp", "gd_j_esdp", "langevin_j_esdp", "random_j_esdp"]
FIG3 = ["cma_j_esdp", "cma_hard"]
ALL = list(dict.fromkeys([*FIG1, *FIG2, *FIG3]))

LABELS = {
    "cma_j_pos": r"$J_{\mathrm{pos}}$ / CMA",
    "cma_j_esdp_without_beta": r"$J_{\mathrm{esdp}}^{-\beta}$ / CMA",
    "cma_j_best": r"$J_{\mathrm{best}}$ / CMA",
    "cma_j_sum": r"$J_{\mathrm{sum}}$ / CMA",
    "cma_j_esdp": r"$J_{\mathrm{esdp}}$ / CMA",
    "gd_j_esdp": r"$J_{\mathrm{esdp}}$ / GD",
    "langevin_j_esdp": r"$J_{\mathrm{esdp}}$ / Langevin",
    "random_j_esdp": r"$J_{\mathrm{esdp}}$ / Random",
    "cma_hard": r"lex$(C^\star,J_{\mathrm{shgdp}})$ / CMA",
}
COLORS = {
    "cma_j_esdp": "#d62728",
    "cma_j_pos": "#1f77b4",
    "cma_j_esdp_without_beta": "#ff7f0e",
    "cma_j_best": "#2ca02c",
    "cma_j_sum": "#9467bd",
    "gd_j_esdp": "#e377c2",
    "langevin_j_esdp": "#8c564b",
    "random_j_esdp": "#7f7f7f",
    "cma_hard": "#17becf",
}


_BLOB_CACHE: dict[str, dict] = {}


def _candidate_blob(results: Path, candidate_json: str) -> dict:
    key = str((results / candidate_json).resolve())
    if key not in _BLOB_CACHE:
        _BLOB_CACHE[key] = load_json(results / candidate_json)
    return _BLOB_CACHE[key]


def _verified(row: dict, results: Path) -> list[dict]:
    return list(_candidate_blob(results, row["candidate_json"]).get("verified") or [])


def _load_rows(results: Path) -> list[dict]:
    rows = [json.loads(l) for l in (results / "trials.jsonl").read_text().splitlines() if l.strip()]
    for r in rows:
        if r.get("method") == "cma_hard_lex":
            r["method"] = "cma_hard"
    return rows


def unlimited_summary(rows: list[dict], results: Path, methods: list[str], split: str) -> dict:
    out = {}
    for m in methods:
        sub = [r for r in rows if r["method"] == m and r.get("split") == split]
        if not sub:
            out[m] = None
            continue
        parents, pass_v, r0_v, r1_v, cstar = [], [], [], [], []
        for r in sub:
            sel = select_under_budget(_verified(r, results), float("inf"))
            parents.append(r["task_id"])
            if sel is None:
                pass_v.append(0.0)
                r0_v.append(0.0)
                r1_v.append(0.0)
            else:
                pass_v.append(1.0)
                cs = float(sel["c_star"])
                r0_v.append(1.0 if cs == 0.0 else 0.0)
                r1_v.append(1.0 if cs == 1.0 else 0.0)
                cstar.append(cs)
        bp = parent_cluster_bootstrap(parents, pass_v, seed=11, n_boot=800)
        b0 = parent_cluster_bootstrap(parents, r0_v, seed=12, n_boot=800)
        b1 = parent_cluster_bootstrap(parents, r1_v, seed=13, n_boot=800)
        out[m] = {
            "n": len(sub),
            "n_tasks": len(set(parents)),
            "R_pass": bp["mean"], "R_pass_lo": bp["lo"], "R_pass_hi": bp["hi"],
            "R0": b0["mean"], "R0_lo": b0["lo"], "R0_hi": b0["hi"],
            "R1": b1["mean"], "R1_lo": b1["lo"], "R1_hi": b1["hi"],
            "mean_c_star_repaired": float(np.mean(cstar)) if cstar else None,
            "n_repaired": len(cstar),
        }
    return out


def _b_grid(rows: list[dict], results: Path, methods: list[str], split: str, b_max: float = 1.0) -> np.ndarray:
    """Breakpoint B grid, sparsified and capped for plotting speed."""
    all_b = {0.0}
    for r in rows:
        if r.get("split") != split or r["method"] not in methods:
            continue
        for c in _verified(r, results):
            if bool(c.get("hard_pass")) and np.isfinite(float(c["j_dev"])):
                d = float(c["j_dev"])
                if d <= b_max + 1e-12:
                    all_b.add(d)
    all_b.add(b_max)
    grid = np.asarray(sorted(all_b), dtype=np.float64)
    # keep ~60 points: always ends + uniform subsample of interior
    if grid.size <= 64:
        return grid
    keep = {0, grid.size - 1}
    idx = np.linspace(0, grid.size - 1, 60).astype(int)
    keep.update(int(i) for i in idx)
    return grid[sorted(keep)]


def curves_b(rows: list[dict], results: Path, methods: list[str], split: str, grid: np.ndarray | None = None):
    if grid is None:
        grid = _b_grid(rows, results, methods, split)
    trial = {}
    for r in rows:
        if r.get("split") != split or r["method"] not in methods:
            continue
        trial[(r["method"], r["task_id"], int(r["seed"]))] = {
            "parent_id": r["task_id"], "verified": _verified(r, results),
        }
    out = {}
    for m in methods:
        keys = [k for k in trial if k[0] == m]
        if not keys:
            out[m] = None
            continue
        P, R0, R1, parents = [], [], [], []
        for key in keys:
            t = trial[key]
            parents.append(t["parent_id"])
            prow, r0row, r1row = [], [], []
            for b in grid:
                sel = select_under_budget(t["verified"], float(b))
                prow.append(0.0 if sel is None else 1.0)
                if sel is None:
                    r0row.append(0.0)
                    r1row.append(0.0)
                else:
                    cs = float(sel["c_star"])
                    r0row.append(1.0 if cs == 0.0 else 0.0)
                    r1row.append(1.0 if cs == 1.0 else 0.0)
            P.append(prow); R0.append(r0row); R1.append(r1row)
        P = np.asarray(P); R0 = np.asarray(R0); R1 = np.asarray(R1)
        plo, phi, rlo, rhi, r1lo, r1hi = [], [], [], [], [], []
        for j in range(grid.size):
            bp = parent_cluster_bootstrap(parents, P[:, j].tolist(), seed=j, n_boot=300)
            br = parent_cluster_bootstrap(parents, R0[:, j].tolist(), seed=1000 + j, n_boot=300)
            b1 = parent_cluster_bootstrap(parents, R1[:, j].tolist(), seed=2000 + j, n_boot=300)
            plo.append(bp["lo"]); phi.append(bp["hi"])
            rlo.append(br["lo"]); rhi.append(br["hi"])
            r1lo.append(b1["lo"]); r1hi.append(b1["hi"])
        out[m] = {
            "R_pass": np.mean(P, axis=0),
            "R_pass_lo": np.asarray(plo), "R_pass_hi": np.asarray(phi),
            "R0": np.mean(R0, axis=0),
            "R0_lo": np.asarray(rlo), "R0_hi": np.asarray(rhi),
            "R1": np.mean(R1, axis=0),
            "R1_lo": np.asarray(r1lo), "R1_hi": np.asarray(r1hi),
            "n": len(keys),
        }
    return grid, out


def _setup_mpl(fs: int = 15):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_dir = Path("/usr/share/fonts/truetype/msttcorefonts")
    for name in (
        "Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf",
        "Times_New_Roman_Italic.ttf", "Times_New_Roman_Bold_Italic.ttf",
    ):
        p = font_dir / name
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 12,
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return plt


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)


def _nice_ylim(hi: float, floor: float = 0.05) -> float:
    """Round y-max up to a clean tick."""
    m = max(float(hi), floor)
    steps = (0.02, 0.05, 0.1, 0.2, 0.25) if m <= 0.25 else (0.05, 0.1, 0.2, 0.25)
    for step in steps:
        if m <= 1.0:
            return float(np.ceil(m / step + 1e-9) * step)
    return min(1.05, float(np.ceil(m * 20) / 20))


def _ylim_from_curves(curves: dict, methods: list[str], key: str, hi_key: str) -> float:
    means, his = [], []
    for m in methods:
        cur = curves.get(m)
        if cur is None:
            continue
        means.append(float(np.nanmax(cur[key])))
        his.append(float(np.nanmax(cur[hi_key])))
    if not means:
        return 0.1
    mmax = max(means)
    if mmax <= 0.12:
        target = max(mmax * 2.2, 0.05)
    else:
        target = max(mmax * 1.18, float(np.percentile(his, 50)))
    return _nice_ylim(target)


def _bottom_legend(fig, axes, handles, labels):
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    y_lab = min(
        ax.xaxis.get_label().get_window_extent(renderer).transformed(to_fig).y0
        for ax in axes
    )
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, y_lab - 0.01),
        ncol=max(1, len(handles)), frameon=False, columnspacing=1.05,
        handletextpad=0.35, handlelength=2.0, borderaxespad=0.0, fontsize=12,
    )


def _dual_panel(out_stem: Path, grid, curves, methods, xlabel: str,
                ylim_pass: float | None = None, ylim_r0: float | None = None,
                ylim_r1: float | None = None):
    """(a)/(b): R_pass / R0 / R1 vs B."""
    plt = _setup_mpl()
    n_m = sum(1 for m in methods if curves.get(m) is not None)
    fig, axes = plt.subplots(1, 3, figsize=(16.5 if n_m >= 5 else 13.5, 4.8))
    ax_p, ax_r0, ax_r1 = axes
    for ax in axes:
        _clean(ax)
    if ylim_pass is None:
        ylim_pass = _ylim_from_curves(curves, methods, "R_pass", "R_pass_hi")
    if ylim_r0 is None:
        ylim_r0 = 0.12
    else:
        ylim_r0 = min(float(ylim_r0), 0.12)
    if ylim_r1 is None:
        ylim_r1 = _ylim_from_curves(curves, methods, "R1", "R1_hi")
    handles, labels = [], []
    for m in methods:
        cur = curves.get(m)
        if cur is None:
            continue
        c = COLORS[m]
        h, = ax_p.plot(grid, cur["R_pass"], "-", color=c, lw=2.5)
        ax_p.fill_between(grid, cur["R_pass_lo"], cur["R_pass_hi"], color=c, alpha=0.15)
        ax_r0.plot(grid, cur["R0"], "-", color=c, lw=2.5)
        ax_r0.fill_between(grid, cur["R0_lo"], cur["R0_hi"], color=c, alpha=0.15)
        ax_r1.plot(grid, cur["R1"], "-", color=c, lw=2.5)
        ax_r1.fill_between(grid, cur["R1_lo"], cur["R1_hi"], color=c, alpha=0.15)
        handles.append(h)
        labels.append(LABELS[m])
    ax_p.set_ylabel(r"$R_{\mathrm{pass}}$")
    ax_r0.set_ylabel(r"$R_0$")
    ax_r1.set_ylabel(r"$R_1$")
    ax_p.set_ylim(0.0, ylim_pass)
    ax_r0.set_ylim(0.0, ylim_r0)
    ax_r1.set_ylim(0.0, ylim_r1)
    for ax in axes:
        ax.set_xlabel(xlabel, labelpad=4)
        ax.set_xlim(left=0.0)
        ax.tick_params(axis="both", pad=4)
    _bottom_legend(fig, axes, handles, labels)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {out_stem}.{{pdf,png}}")


def _soft_runtime_curve(row: dict, blob: dict, hs: list[int]) -> list[float]:
    cr = blob.get("curve_runtime") or {}
    if cr.get("H") and cr.get("runtime_s"):
        idx = {int(h): i for i, h in enumerate(cr["H"])}
        if all(h in idx for h in hs):
            return [float(cr["runtime_s"][idx[h]]) for h in hs]
    base = float(row.get("proposal_runtime_s", 0.0)) + float(row.get("shortlist_runtime_s", 0.0))
    hard10 = float(row.get("hard_runtime_s") or 0.0)
    n_hard = max(1, int(row.get("n_hard") or 10))
    return [base + hard10 * (float(min(h, n_hard)) / float(n_hard)) for h in hs]


def _hard_runtime_curve(row: dict, blob: dict, hs: list[int]) -> list[float]:
    cr = blob.get("curve_runtime") or {}
    if cr.get("H") and cr.get("runtime_s"):
        idx = {int(h): i for i, h in enumerate(cr["H"])}
        if all(h in idx for h in hs):
            return [float(cr["runtime_s"][idx[h]]) for h in hs]
    n_hard = max(1, int(row.get("n_hard") or 110))
    total = float(row.get("hard_runtime_s") or row.get("runtime_s") or 0.0)
    return [total * (float(min(h, n_hard)) / float(n_hard)) for h in hs]


def _cstar_by_id(blob: dict) -> dict[str, float]:
    out = {}
    for c in list(blob.get("verified_anytime") or []) + list(blob.get("verified") or []):
        cid = str(c.get("candidate_id"))
        cs = c.get("c_star")
        if cid and cs is not None and np.isfinite(float(cs)):
            out[cid] = float(cs)
    return out


def curves_h(rows: list[dict], results: Path, split: str) -> dict:
    """R_pass / R0 / R1 vs HG-DP budget H (and runtime). Soft uses H=10; Hard uses full prefixes."""
    hs = [10, 30, 60, 110]
    out = {"H": hs, "methods": {}}
    for method in FIG3:
        sub = [r for r in rows if r["method"] == method and r.get("split") == split]
        if not sub:
            out["methods"][method] = None
            continue
        pass_mat, r0_mat, r1_mat, rt_mat, parents = [], [], [], [], []
        for r in sub:
            blob = _candidate_blob(results, r["candidate_json"])
            ch = blob.get("curve_h") or {}
            if not ch.get("H"):
                continue
            idx = {int(h): i for i, h in enumerate(ch["H"])}
            if not all(h in idx for h in hs):
                continue
            ids = ch.get("selected_ids") or [None] * len(ch["H"])
            r0s = ch.get("R0") or [0.0] * len(ch["H"])
            by_cs = _cstar_by_id(blob)
            prow, r0row, r1row = [], [], []
            for h in hs:
                sid = ids[idx[h]]
                prow.append(1.0 if sid is not None else 0.0)
                r0row.append(float(r0s[idx[h]]))
                cs = by_cs.get(str(sid)) if sid is not None else None
                r1row.append(1.0 if cs is not None and float(cs) == 1.0 else 0.0)
            pass_mat.append(prow)
            r0_mat.append(r0row)
            r1_mat.append(r1row)
            if method == "cma_hard":
                rt_mat.append(_hard_runtime_curve(r, blob, hs))
            else:
                rt_mat.append(_soft_runtime_curve(r, blob, hs))
            parents.append(r["task_id"])
        if not pass_mat:
            out["methods"][method] = None
            continue
        P = np.asarray(pass_mat)
        R0 = np.asarray(r0_mat)
        R1 = np.asarray(r1_mat)
        rt = np.asarray(rt_mat)
        plo, phi, rlo, rhi, r1lo, r1hi = [], [], [], [], [], []
        for j in range(len(hs)):
            bp = parent_cluster_bootstrap(parents, P[:, j].tolist(), seed=j, n_boot=500)
            br = parent_cluster_bootstrap(parents, R0[:, j].tolist(), seed=1000 + j, n_boot=500)
            b1 = parent_cluster_bootstrap(parents, R1[:, j].tolist(), seed=2000 + j, n_boot=500)
            plo.append(bp["lo"]); phi.append(bp["hi"])
            rlo.append(br["lo"]); rhi.append(br["hi"])
            r1lo.append(b1["lo"]); r1hi.append(b1["hi"])
        out["methods"][method] = {
            "R_pass": np.mean(P, axis=0).tolist(),
            "R_pass_lo": plo, "R_pass_hi": phi,
            "R0": np.mean(R0, axis=0).tolist(),
            "R0_lo": rlo, "R0_hi": rhi,
            "R1": np.mean(R1, axis=0).tolist(),
            "R1_lo": r1lo, "R1_hi": r1hi,
            "runtime_s": np.mean(rt, axis=0).tolist(),
            "n": len(pass_mat),
        }
    return out


def _runtime_panel(out_stem: Path, ch: dict,
                   ylim_pass: float | None = None, ylim_r0: float | None = None,
                   ylim_r1: float | None = None):
    """Panel (c): R_pass / R0 / R1 vs mean runtime; Soft at H=10, Hard at H=10/30/60/110."""
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    ax_p, ax_r0, ax_r1 = axes
    for ax in axes:
        _clean(ax)
    hs = [int(h) for h in ch["H"]]
    fake = {}
    for m in FIG3:
        cur = ch["methods"].get(m)
        if cur is None:
            continue
        fake[m] = {
            "R_pass": np.asarray(cur["R_pass"]),
            "R_pass_hi": np.asarray(cur["R_pass_hi"]),
            "R0": np.asarray(cur["R0"]),
            "R0_hi": np.asarray(cur["R0_hi"]),
            "R1": np.asarray(cur["R1"]),
            "R1_hi": np.asarray(cur["R1_hi"]),
        }
    if ylim_pass is None:
        ylim_pass = _ylim_from_curves(fake, FIG3, "R_pass", "R_pass_hi")
    if ylim_r0 is None:
        ylim_r0 = 0.12
    else:
        ylim_r0 = min(float(ylim_r0), 0.12)
    if ylim_r1 is None:
        ylim_r1 = _ylim_from_curves(fake, FIG3, "R1", "R1_hi")
    handles, labels = [], []
    for m in FIG3:
        cur = ch["methods"].get(m)
        if cur is None:
            continue
        c = COLORS[m]
        rt = np.asarray(cur["runtime_s"], dtype=np.float64)
        series = (
            (ax_p, np.asarray(cur["R_pass"]), np.asarray(cur["R_pass_lo"]), np.asarray(cur["R_pass_hi"])),
            (ax_r0, np.asarray(cur["R0"]), np.asarray(cur["R0_lo"]), np.asarray(cur["R0_hi"])),
            (ax_r1, np.asarray(cur["R1"]), np.asarray(cur["R1_lo"]), np.asarray(cur["R1_hi"])),
        )
        idx = [hs.index(10)] if m == "cma_j_esdp" else list(range(len(hs)))
        for ax, y, ylo, yhi in series:
            yy = np.concatenate([[0.0], y[idx]])
            x = np.concatenate([[0.0], rt[idx]])
            h, = ax.plot(x, yy, "-", color=c, lw=2.5)
            ax.plot(rt[idx], y[idx], "o", color=c, ms=8)
            if len(idx) > 1:
                ax.fill_between(rt[idx], ylo[idx], yhi[idx], color=c, alpha=0.15)
            else:
                ax.errorbar(
                    rt[idx[0]], y[idx[0]],
                    yerr=[[y[idx[0]] - ylo[idx[0]]], [yhi[idx[0]] - y[idx[0]]]],
                    fmt="none", ecolor=c, alpha=0.5, capsize=3,
                )
            for j in idx:
                ax.annotate(str(hs[j]), (rt[j], y[j]), textcoords="offset points",
                            xytext=(6, 6), fontsize=12, color=c)
        handles.append(h)
        labels.append(LABELS[m])
    ax_p.set_ylabel(r"$R_{\mathrm{pass}}$")
    ax_r0.set_ylabel(r"$R_0$")
    ax_r1.set_ylabel(r"$R_1$")
    ax_p.set_ylim(0.0, ylim_pass)
    ax_r0.set_ylim(0.0, ylim_r0)
    ax_r1.set_ylim(0.0, ylim_r1)
    for ax in axes:
        ax.set_xlabel(r"mean runtime (s)", labelpad=4)
        ax.set_xlim(left=0.0)
        ax.tick_params(axis="both", pad=4)
    _bottom_legend(fig, axes, handles, labels)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {out_stem}.{{pdf,png}}")

def _compose_fig6(out_dir: Path, panel_stems: list[tuple[Path, str]], out_name: str = "fig_e04_repair"):
    """Stack panels like paper Fig.6: image + (a)/(b)/(c) caption under each."""
    from PIL import Image, ImageDraw, ImageFont

    rows = []
    target_w = None
    for stem, cap in panel_stems:
        png = stem.with_suffix(".png")
        if not png.is_file():
            continue
        im = Image.open(png).convert("RGB")
        if target_w is None:
            target_w = im.width
        elif im.width != target_w:
            nh = int(round(im.height * target_w / im.width))
            im = im.resize((target_w, nh), Image.Resampling.LANCZOS)
        rows.append((im, cap))
    if not rows:
        return

    gap = 18
    cap_h = 70
    pad_x = 20
    total_h = sum(im.height + cap_h for im, _ in rows) + gap * (len(rows) - 1) + 20
    canvas = Image.new("RGB", (target_w + 2 * pad_x, total_h), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf", 36
        )
    except OSError:
        font = ImageFont.load_default()

    y = 10
    for i, (im, cap) in enumerate(rows):
        canvas.paste(im, (pad_x, y))
        y += im.height + 8
        # center caption
        bbox = draw.textbbox((0, 0), cap, font=font)
        tw = bbox[2] - bbox[0]
        draw.text(((canvas.width - tw) // 2, y), cap, fill="black", font=font)
        y += cap_h - 8
        if i < len(rows) - 1:
            y += gap - 10

    out = out_dir / out_name
    canvas.save(out.with_suffix(".png"), dpi=(300, 300))
    # also pdf via matplotlib for paper use
    plt = _setup_mpl()
    fig = plt.figure(figsize=(canvas.width / 300, canvas.height / 300))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(canvas)
    ax.axis("off")
    fig.savefig(out.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"wrote {out}.{{png,pdf}}")


def plot(results: Path, out_dir: Path, split: str = "repair_test") -> None:
    rows = _load_rows(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = unlimited_summary(rows, results, ALL, split)
    write_json(out_dir / "e04_repair_summary.json", summary)

    # shared ylims across a/b; c uses its own
    have_ab = [m for m in (*FIG1, *FIG2) if any(r["method"] == m and r.get("split") == split for r in rows)]
    grid_all, cur_all = curves_b(rows, results, have_ab, split)
    ylim_pass = _ylim_from_curves(cur_all, have_ab, "R_pass", "R_pass_hi")
    ylim_r0 = 0.12
    ylim_r1 = _ylim_from_curves(cur_all, have_ab, "R1", "R1_hi")
    print(f"shared ylim R_pass={ylim_pass:.2f} R0={ylim_r0:.2f} R1={ylim_r1:.2f}")

    panels: list[tuple[Path, str]] = []
    for tag, methods, cap in (
        ("fig2_search", FIG2, "(a) ESDP-CMA / Langevin / Random under J_esdp"),
        ("fig1_objectives", FIG1, "(b) Soft objectives under ESDP-CMA"),
    ):
        have = [m for m in methods if cur_all.get(m) is not None]
        if not have:
            print(f"skip {tag}: no rows yet")
            continue
        curves = {m: cur_all[m] for m in have}
        write_json(out_dir / f"{tag}_curves.json", {
            "B": grid_all.tolist(),
            "methods": {
                m: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in curves[m].items()}
                for m in have
            },
        })
        stem = out_dir / tag
        _dual_panel(
            stem, grid_all, curves, have, r"$B$",
            ylim_pass=ylim_pass, ylim_r0=ylim_r0, ylim_r1=ylim_r1,
        )
        panels.append((stem, cap))

    ch = curves_h(rows, results, split)
    write_json(out_dir / "fig3_hard_cma_curves.json", ch)
    if any(ch["methods"].get(m) for m in FIG3):
        _runtime_panel(out_dir / "fig3_hard_cma", ch, ylim_r0=0.12)
        panels.append((
            out_dir / "fig3_hard_cma",
            "(c) ESDP-CMA (H=10) vs Hard CMA (H in {10,30,60,110}): R_pass / R0 / R1 vs mean runtime",
        ))
    else:
        print("skip fig3_hard_cma: no rows yet")

    if panels:
        _compose_fig6(out_dir, panels)

    for m in ALL:
        s = summary.get(m)
        if not s:
            print(f"  {m}: pending")
            continue
        mc = s["mean_c_star_repaired"]
        print(f"  {m}: n={s['n']} R_pass={s['R_pass']:.3f} R0={s['R0']:.3f} R1={s['R1']:.3f} "
              f"meanC*={mc if mc is None else round(mc,3)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--split", default="repair_test")
    args = ap.parse_args()
    plot(Path(args.results), Path(args.output_dir), split=args.split)


if __name__ == "__main__":
    main()
