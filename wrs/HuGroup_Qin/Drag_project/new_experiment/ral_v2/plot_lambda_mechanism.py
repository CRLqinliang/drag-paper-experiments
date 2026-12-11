"""Lambda mechanism figure: what Λ controls.

(a) Prior-weighted path mass q_k(Λ)
(b) Fixed-candidate ΔJ(Λ)−J(0.25), stratified by C*
(c–d) Soft-CMA refinement: selected C* mix / paired ΔJ025 + C* flip
(e–f) Soft-CMA repair: R_pass/R0/R1 / jointly-repaired paired ΔJ025
(g–i) Fixed-pool per-task argmin J^(Λ): selected C* rates / selected q_k / ID&C* flip
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from new_experiment.common.bootstrap import parent_cluster_bootstrap
from new_experiment.core.hgdp_spectrum import log_w_by_rs, s_h_from_log_w
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.transition_prior import layer_probabilities, num_release_layers, prior_lambdas
from new_experiment.experiments.cal_joint.e04_pareto_lib import select_under_budget
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.rescore_lambda_offline import (
    _j_from_log_w,
    _load_mask,
    _mode_index,
    load_pool_tasks,
)

ensure_pythonpath()

LAMBDAS = (0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
REF_LAM = 0.25
LAM_DIR = {
    0.005: "0.005", 0.01: "0.01", 0.05: "0.05", 0.1: "0.1",
    0.25: "0.25", 0.5: "0.5", 1.0: "1.0",
    2.0: "2.0", 5.0: "5.0", 10.0: "10.0",
}


def _lam_key(lam: float) -> str:
    return LAM_DIR[float(lam)]


def _setup_mpl():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in (
        "Times_New_Roman.ttf",
        "Times_New_Roman_Bold.ttf",
    ):
        p = Path("/usr/share/fonts/truetype/msttcorefonts") / name
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 15,
        "axes.labelsize": 15,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return plt


def _resolve_mask(pool_dir: Path, task: dict, cm: dict) -> Path | None:
    curve_dir = pool_dir / "curve_masks"
    bank_dir = pool_dir.parent / "straight_bank"
    if cm.get("mask_npz"):
        p = Path(str(cm["mask_npz"]))
        if p.is_file():
            return p
        if (pool_dir / p).is_file():
            return pool_dir / p
    cid = str(cm.get("candidate_id") or "")
    for cand in (curve_dir / f"{cid}.npz", curve_dir / cid):
        if cand.is_file():
            return cand
    eid = str(task.get("endpoint_id") or task.get("task_id") or "")
    if str(cm.get("traj_type")) in ("straight", "input", "tau0"):
        bank = bank_dir / f"{eid}.npz"
        if bank.is_file():
            return bank
    # e08 live: {endpoint}_c{k}.npz
    for alt in curve_dir.glob(f"{eid}*.npz"):
        if cid and cid in alt.name:
            return alt
    return None


def collect_pool_candidates(
    object_id: str,
    pool_dir: Path,
    *,
    lambdas: tuple[float, ...] = LAMBDAS,
    grasp_subset: str = "G10",
    max_tasks: int | None = None,
    split_filter: str | None = "cal",
) -> list[dict]:
    """Per hard-pass candidate: c_star, j(Λ), q_k(Λ)."""
    mode_index = _mode_index(object_id, grasp_subset)
    tasks = load_pool_tasks(pool_dir)
    if split_filter:
        tasks = [t for t in tasks if str(t.get("split", "")).find(split_filter) >= 0]
    if max_tasks is not None:
        tasks = tasks[: int(max_tasks)]

    out = []
    for task in tasks:
        tid = str(task.get("task_id") or task.get("endpoint_id"))
        for i, cm in enumerate(task.get("candidates") or []):
            cid = str(cm.get("candidate_id") or f"c{i}")
            mask_path = _resolve_mask(pool_dir, task, cm)
            if mask_path is None:
                continue
            valid, drag, c_star, _ = _load_mask(mask_path)
            if not bool(valid.any()) or not math.isfinite(float(c_star)):
                continue
            n_modes = int(valid.shape[1])
            if n_modes != int(mode_index.num_modes):
                mode_index = ModeIndex(num_grasps=n_modes // 8, num_families=8)
            m_layers = num_release_layers(int(valid.shape[0]))
            log_w = log_w_by_rs(valid, drag, mode_index, max_r=8, max_s=8)
            entry = {
                "task_id": tid,
                "candidate_id": cid,
                "c_star": float(c_star),
                "j": {},
                "q_k": {},
                "E_C": {},
            }
            for lam in lambdas:
                entry["j"][_lam_key(lam)] = _j_from_log_w(log_w, lam, mode_index, m_layers)
                lam_rg, lam_sw = prior_lambdas(float(lam))
                prior = layer_probabilities(lam_rg, lam_sw, mode_index, m_layers)
                sc = s_h_from_log_w(log_w, prior, num_modes=int(mode_index.num_modes))
                # collapse s_h_rs to k=r+s
                s_rs = sc.s_h_rs
                k_max = s_rs.shape[0] + s_rs.shape[1] - 2
                mass = np.zeros(k_max + 1, dtype=np.float64)
                for r in range(s_rs.shape[0]):
                    for s in range(s_rs.shape[1]):
                        mass[r + s] += float(s_rs[r, s])
                tot = float(mass.sum())
                if tot > 0:
                    q = (mass / tot).tolist()
                    e_c = float(np.dot(np.arange(len(mass)), mass / tot))
                else:
                    q = mass.tolist()
                    e_c = float("nan")
                entry["q_k"][_lam_key(lam)] = q
                entry["E_C"][_lam_key(lam)] = e_c
            if math.isfinite(entry["j"][_lam_key(REF_LAM)]):
                out.append(entry)
    return out


def panel_a_delta_j(cands: list[dict], lambdas: tuple[float, ...]):
    """mean ΔJ = J(Λ)-J(0.25) by C* stratum."""
    by_c = defaultdict(lambda: {_lam_key(lam): [] for lam in lambdas})
    for c in cands:
        cs = int(round(float(c["c_star"])))
        if cs > 2:
            continue
        j_ref = float(c["j"][_lam_key(REF_LAM)])
        if not math.isfinite(j_ref):
            continue
        for lam in lambdas:
            j = float(c["j"][_lam_key(lam)])
            if math.isfinite(j):
                by_c[cs][_lam_key(lam)].append(j - j_ref)
    xs = list(lambdas)
    series = {}
    for cs in sorted(by_c):
        means, los, his, ns = [], [], [], []
        for lam in lambdas:
            v = np.asarray(by_c[cs][_lam_key(lam)], dtype=np.float64)
            ns.append(int(v.size))
            if v.size == 0:
                means.append(np.nan); los.append(np.nan); his.append(np.nan)
                continue
            means.append(float(np.mean(v)))
            se = float(np.std(v, ddof=1) / math.sqrt(v.size)) if v.size > 1 else 0.0
            los.append(means[-1] - 1.96 * se)
            his.append(means[-1] + 1.96 * se)
        series[cs] = {"mean": means, "lo": los, "hi": his, "n": ns}
    return xs, series


def panel_b_qk(cands: list[dict], lambdas: tuple[float, ...], k_max: int = 2):
    """Mean path-mass fraction q_k(Λ) and E[C](Λ)."""
    q_series = {k: [] for k in range(k_max + 1)}
    e_series = []
    for lam in lambdas:
        key = _lam_key(lam)
        q_acc = [[] for _ in range(k_max + 1)]
        e_acc = []
        for c in cands:
            q = c["q_k"].get(key) or []
            e = c["E_C"].get(key)
            if e is None or not math.isfinite(float(e)):
                continue
            e_acc.append(float(e))
            for k in range(k_max + 1):
                q_acc[k].append(float(q[k]) if k < len(q) else 0.0)
        for k in range(k_max + 1):
            q_series[k].append(float(np.mean(q_acc[k])) if q_acc[k] else float("nan"))
        e_series.append(float(np.mean(e_acc)) if e_acc else float("nan"))
    return list(lambdas), q_series, e_series


def panel_fixed_pool_argmin(
    cands: list[dict],
    lambdas: tuple[float, ...] = LAMBDAS,
    *,
    ref_lam: float = REF_LAM,
    k_max: int = 2,
):
    """Per-task argmin J^(Λ) on a fixed hard-pass pool.

    Returns selected C* rates, selected-trajectory q_k, and ID / C* flip
    rates relative to ref_lam. Also reports how many tasks have mixed C*.
    """
    by_task: dict[str, list[dict]] = defaultdict(list)
    for c in cands:
        jmap = c.get("j") or {}
        if not any(math.isfinite(float(v)) for v in jmap.values()):
            continue
        by_task[str(c["task_id"])].append(c)

    n_tasks = len(by_task)
    n_mixed = 0
    for vs in by_task.values():
        cs_set = {int(round(float(c["c_star"]))) for c in vs if math.isfinite(float(c["c_star"]))}
        if len(cs_set) > 1:
            n_mixed += 1

    def _pick(vs: list[dict], lam: float) -> dict | None:
        key = _lam_key(lam)
        ok = []
        for c in vs:
            j = float((c.get("j") or {}).get(key, math.inf))
            cs = float(c.get("c_star", math.inf))
            if math.isfinite(j) and math.isfinite(cs):
                ok.append((j, str(c["candidate_id"]), c))
        if not ok:
            return None
        ok.sort(key=lambda t: (t[0], t[1]))
        return ok[0][2]

    ref_sel = {tid: _pick(vs, ref_lam) for tid, vs in by_task.items()}

    out = {
        "p0": [], "p1": [], "p2": [],
        "q_k": {str(k): [] for k in range(k_max + 1)},
        "E_C": [],
        "id_flip": [], "c_flip": [],
        "n_tasks": [], "n_mixed": n_mixed, "n_pool": len(cands),
    }
    for lam in lambdas:
        key = _lam_key(lam)
        cs_acc, id_flip, c_flip = [], [], []
        q_acc = [[] for _ in range(k_max + 1)]
        e_acc = []
        for tid, vs in by_task.items():
            sel = _pick(vs, lam)
            if sel is None:
                continue
            cs = float(sel["c_star"])
            cs_acc.append(cs)
            q = (sel.get("q_k") or {}).get(key) or []
            e = (sel.get("E_C") or {}).get(key)
            if e is not None and math.isfinite(float(e)):
                e_acc.append(float(e))
            for k in range(k_max + 1):
                q_acc[k].append(float(q[k]) if k < len(q) else 0.0)
            ref = ref_sel.get(tid)
            if ref is not None:
                id_flip.append(
                    1.0 if str(sel["candidate_id"]) != str(ref["candidate_id"]) else 0.0
                )
                c_flip.append(
                    1.0 if int(round(cs)) != int(round(float(ref["c_star"]))) else 0.0
                )
        n = len(cs_acc)
        out["n_tasks"].append(n)
        if n == 0:
            for kk in ("p0", "p1", "p2", "E_C", "id_flip", "c_flip"):
                out[kk].append(float("nan"))
            for k in range(k_max + 1):
                out["q_k"][str(k)].append(float("nan"))
            continue
        cs_a = np.asarray(cs_acc, dtype=np.float64)
        out["p0"].append(float(np.mean(cs_a == 0.0)))
        out["p1"].append(float(np.mean(cs_a == 1.0)))
        out["p2"].append(float(np.mean(cs_a >= 2.0)))
        out["E_C"].append(float(np.mean(cs_a)))
        out["id_flip"].append(float(np.mean(id_flip)) if id_flip else float("nan"))
        out["c_flip"].append(float(np.mean(c_flip)) if c_flip else float("nan"))
        for k in range(k_max + 1):
            out["q_k"][str(k)].append(float(np.mean(q_acc[k])) if q_acc[k] else float("nan"))
    return list(lambdas), out


def _soft_topk_pool(blob: dict, k: int) -> list[dict]:
    """Match refinement_run: rank ALL eligible soft by j_pr, take top-K, map to verified."""
    soft = list(blob.get("soft") or [])
    eligible = [s for s in soft if s.get("eligible") and not s.get("duplicate")]
    eligible.sort(key=lambda s: (float(s["j_pr"]), str(s["candidate_id"])))
    verified = list(blob.get("verified") or [])
    by_id = {str(v["candidate_id"]): v for v in verified}

    pool: list[dict] = []
    if verified and str(verified[0].get("candidate_id")) == "tau0":
        pool.append(verified[0])
    for s in eligible[: int(k)]:
        v = by_id.get(str(s["candidate_id"]))
        if v is not None:
            pool.append(v)
    return pool


def _soft_cma_select_one(blob: dict, k: int = 10) -> dict | None:
    """Soft top-K → min native J_shgdp among hard-pass (incl. tau0)."""
    pool = _soft_topk_pool(blob, k)
    cands = []
    for c in pool:
        if not c.get("hard_pass"):
            continue
        j = float(c.get("j_shgdp", math.inf))
        cs = float(c.get("c_star", math.inf))
        if not (math.isfinite(j) and math.isfinite(cs)):
            continue
        cands.append({
            "candidate_id": c.get("candidate_id"),
            "hard_pass": True,
            "c_star": cs,
            "j_shgdp": j,
            "j_shgdp_025": float(c.get("j_shgdp_025", j)),
            "j_dev": float(c.get("j_dev", 0.0)),
        })
    return select_under_budget(cands, float("inf"))


def _load_soft_cma_selections(
    soft_root: Path,
    lam: float,
    *,
    k: int = 10,
) -> dict[tuple[str, int], dict]:
    """Map (task_id, seed) → selected outcome under Soft-CMA + HG-DP."""
    res = soft_root / f"lam_{_lam_key(lam)}"
    path = res / "trials.jsonl"
    if not path.is_file():
        return {}
    out: dict[tuple[str, int], dict] = {}
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("method") == "cma_j_esdp"]
    for r in rows:
        blob = json.loads((res / r["candidate_json"]).read_text())
        sel = _soft_cma_select_one(blob, k=k)
        key = (str(r["task_id"]), int(r["seed"]))
        if sel is None:
            out[key] = {
                "ok": False,
                "c_star": float("nan"),
                "j025": float("nan"),
                "candidate_id": None,
            }
            continue
        out[key] = {
            "ok": True,
            "c_star": float(sel["c_star"]),
            "j025": float(sel.get("j_shgdp_025", sel["j_shgdp"])),
            "candidate_id": str(sel["candidate_id"]),
        }
    return out


def panel_soft_cma_tradeoff(
    soft_root: Path,
    lambdas: tuple[float, ...] = LAMBDAS,
    *,
    ref_lam: float = REF_LAM,
    k: int = 10,
    n_boot: int = 800,
):
    """End-to-end Soft-CMA (J_esdp)+HG-DP on refinement: C*/J trade-off vs Λ.

    Selection protocol matches main experiments: soft top-K by j_pr, then
    argmin native J_shgdp. Quality is always reported at the fixed meter
    J^(0.25). Paired ΔJ / C*-change use the same (task, seed) at ref_lam.
    """
    ref_map = _load_soft_cma_selections(soft_root, ref_lam, k=k)
    out = {
        "p0": [], "p1": [], "p2": [],
        "dJ025": [], "dJ025_lo": [], "dJ025_hi": [],
        "E_C": [], "E_J025": [],
        "c_flip": [], "n": [], "n_paired": [],
    }
    for i_lam, lam in enumerate(lambdas):
        cur = _load_soft_cma_selections(soft_root, lam, k=k)
        if not cur:
            for key in out:
                out[key].append(0 if key in ("n", "n_paired") else float("nan"))
            continue
        cs_acc, j025_acc = [], []
        dj_acc, cflip_acc, dj_parents = [], [], []
        for key, s in cur.items():
            if not s["ok"]:
                continue
            cs_acc.append(float(s["c_star"]))
            j025_acc.append(float(s["j025"]))
            ref = ref_map.get(key)
            if ref is not None and ref["ok"]:
                dj_acc.append(float(s["j025"]) - float(ref["j025"]))
                dj_parents.append(str(key[0]))
                cflip_acc.append(
                    1.0 if int(round(float(s["c_star"]))) != int(round(float(ref["c_star"]))) else 0.0
                )
        n = len(cs_acc)
        out["n"].append(n)
        out["n_paired"].append(len(dj_acc))
        if n == 0:
            for key in ("p0", "p1", "p2", "dJ025", "dJ025_lo", "dJ025_hi", "E_C", "E_J025", "c_flip"):
                out[key].append(float("nan"))
            continue
        cs_a = np.asarray(cs_acc, dtype=np.float64)
        out["p0"].append(float(np.mean(cs_a == 0.0)))
        out["p1"].append(float(np.mean(cs_a == 1.0)))
        out["p2"].append(float(np.mean(cs_a >= 2.0)))
        out["E_C"].append(float(np.mean(cs_a)))
        out["E_J025"].append(float(np.mean(j025_acc)))
        if dj_acc:
            boot = parent_cluster_bootstrap(
                dj_parents, dj_acc, seed=1000 + i_lam, n_boot=n_boot,
            )
            out["dJ025"].append(float(boot["mean"]))
            out["dJ025_lo"].append(float(boot["lo"]))
            out["dJ025_hi"].append(float(boot["hi"]))
        else:
            out["dJ025"].append(float("nan"))
            out["dJ025_lo"].append(float("nan"))
            out["dJ025_hi"].append(float("nan"))
        out["c_flip"].append(float(np.mean(cflip_acc)) if cflip_acc else float("nan"))
    return list(lambdas), out


def panel_repair_outcomes(
    repair_root: Path,
    lambdas: tuple[float, ...] = LAMBDAS,
    *,
    ref_lam: float = REF_LAM,
    k: int = 10,
    n_boot: int = 800,
):
    """End-to-end Soft-CMA repair rates and jointly-repaired ΔJ^(0.25).

    Failures count in the denominator of R_pass/R0/R1. Paired ΔJ uses only
    (task, seed) pairs that repair successfully under both Λ and ref_lam.
    """
    ref_map = _load_soft_cma_selections(repair_root, ref_lam, k=k)
    out = {
        "R_pass": [], "R0": [], "R1": [],
        "dJ025": [], "dJ025_lo": [], "dJ025_hi": [],
        "n": [], "n_pass": [], "n_joint": [],
    }
    for i_lam, lam in enumerate(lambdas):
        cur = _load_soft_cma_selections(repair_root, lam, k=k)
        if not cur:
            for key in out:
                out[key].append(0 if key.startswith("n") else float("nan"))
            continue
        n = len(cur)
        n_pass = sum(1 for s in cur.values() if s["ok"])
        r0 = sum(1 for s in cur.values() if s["ok"] and float(s["c_star"]) == 0.0) / n
        r1 = sum(1 for s in cur.values() if s["ok"] and float(s["c_star"]) == 1.0) / n
        dj_acc, dj_parents = [], []
        for key, s in cur.items():
            ref = ref_map.get(key)
            if s["ok"] and ref is not None and ref["ok"]:
                dj_acc.append(float(s["j025"]) - float(ref["j025"]))
                dj_parents.append(str(key[0]))
        out["n"].append(n)
        out["n_pass"].append(n_pass)
        out["n_joint"].append(len(dj_acc))
        out["R_pass"].append(n_pass / n)
        out["R0"].append(float(r0))
        out["R1"].append(float(r1))
        if dj_acc:
            boot = parent_cluster_bootstrap(
                dj_parents, dj_acc, seed=2000 + i_lam, n_boot=n_boot,
            )
            out["dJ025"].append(float(boot["mean"]))
            out["dJ025_lo"].append(float(boot["lo"]))
            out["dJ025_hi"].append(float(boot["hi"]))
        else:
            out["dJ025"].append(float("nan"))
            out["dJ025_lo"].append(float("nan"))
            out["dJ025_hi"].append(float("nan"))
    return list(lambdas), out


def _style_lambda_xaxis(ax, lambdas: tuple[float, ...]) -> None:
    xs = list(lambdas)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:g}" for x in xs], rotation=35, ha="right")
    ax.set_xlim(min(xs) * 0.85, max(xs) * 1.15)
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.15)


def _ylim_data(vals, *, pad_frac=0.15, floor0=False):
    fin = [float(v) for v in vals if math.isfinite(float(v))]
    if not fin:
        return (0.0, 1.0)
    lo, hi = min(fin), max(fin)
    pad = max(0.02, pad_frac * (hi - lo + 1e-9))
    y0 = 0.0 if floor0 and lo >= 0 else lo - pad
    return (y0, hi + pad)


def plot_from_dump(dump: dict, out_stem: Path) -> None:
    """Redraw figure from precomputed lambda_mechanism.json (no rescoring)."""
    plt = _setup_mpl()
    has_fixed = bool(dump.get("fixed_pool"))
    nrows = 4 if has_fixed else 3
    fig = plt.figure(figsize=(13.5, 17.8 if has_fixed else 13.2))
    # 6-col grid so bottom row can host three panels (g)(h)(i)
    gs = fig.add_gridspec(nrows, 6, height_ratios=[1.0] * nrows, hspace=0.58, wspace=0.55)
    lambdas = tuple(float(x) for x in (dump.get("lambdas") or LAMBDAS))

    def _legend_below(ax, handles=None, labels=None, *, ncol=3, fontsize=9):
        kw = dict(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.26),
            ncol=ncol,
            frameon=False,
            fontsize=fontsize,
            handlelength=1.6,
            columnspacing=1.0,
            handletextpad=0.4,
        )
        if handles is None:
            ax.legend(**kw)
        else:
            ax.legend(handles, labels, **kw)

    # --- (a) ---
    pa = dump["panel_a_mass"]
    xs = list(pa["Lambda"])
    ax = fig.add_subplot(gs[0, 0:3])
    styles = {0: ("-", "#2ca02c"), 1: ("-", "#1f77b4"), 2: ("-", "#d62728")}
    for k, q in pa["q_k"].items():
        ki = int(k)
        ls, col = styles.get(ki, ("-", "k"))
        ax.plot(xs, q, ls, color=col, lw=2.2, marker="o", ms=5, label=rf"$q_{ki}(\Lambda)$")
    ax2 = ax.twinx()
    ax2.plot(xs, pa["E_C"], "--", color="#7f7f7f", lw=2.0, marker="s", ms=5, label=r"$\mathbb{E}[C]$")
    ax.set_xlabel(r"$\Lambda$")
    ax.set_ylabel(r"path-mass fraction $q_k$")
    ax2.set_ylabel(r"$\mathbb{E}_\Lambda[C]$")
    ax.set_title(r"(a) Release mass reweighting")
    _style_lambda_xaxis(ax, lambdas)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    _legend_below(ax, h1 + h2, l1 + l2, ncol=4, fontsize=9)

    # --- (b) ---
    pb = dump["panel_b_score"]
    xs = list(pb["Lambda"])
    colors = {0: "#2ca02c", 1: "#1f77b4", 2: "#d62728"}
    ax = fig.add_subplot(gs[0, 3:6])
    for cs, st in pb["by_cstar"].items():
        csi = int(cs)
        ax.plot(xs, st["mean"], "-o", color=colors.get(csi, "k"), lw=2.2, ms=6,
                label=rf"$C^\star={csi}$ (n≈{int(np.median(st['n']))})")
        ax.fill_between(xs, st["lo"], st["hi"], color=colors.get(csi, "k"), alpha=0.15)
    ax.axhline(0.0, color="#888", lw=1.0, ls="--")
    ax.set_xlabel(r"$\Lambda$")
    ax.set_ylabel(r"$J^{(\Lambda)}-J^{(0.25)}$")
    ax.set_title(r"(b) Score shift by $C^\star$")
    _style_lambda_xaxis(ax, lambdas)
    _legend_below(ax, ncol=3, fontsize=9)

    # --- (c–d) ---
    soft_out = dump["refinement"]
    xs = list(soft_out["Lambda"])
    mask = [int(n) > 0 for n in soft_out["n"]]
    n_tr = next((int(n) for n in soft_out["n"] if int(n) > 0), 0)
    n_hi = max((int(n) for n in soft_out["n"]), default=0)
    n_label = f"{n_tr}" if n_tr == n_hi else f"{n_tr}–{n_hi}"
    xs_m = [x for x, m in zip(xs, mask) if m]

    ax = fig.add_subplot(gs[1, 0:3])
    if xs_m:
        xs_a = np.asarray(xs_m, float)
        for y_all, col, lab, mk in (
            (soft_out["p0"], "#2ca02c", r"$R_0$", "s"),
            (soft_out["p1"], "#1f77b4", r"$R_1$", "^"),
            (soft_out["p2"], "#d62728", r"$R_{\geq 2}$", "o"),
        ):
            yy = np.asarray([v for v, m in zip(y_all, mask) if m], float)
            ax.plot(xs_a, yy, "-" + mk, color=col, lw=2.0, ms=6, label=lab)
    else:
        ax.text(0.5, 0.5, "refinement pending", ha="center", va="center",
                transform=ax.transAxes, color="#666")
    ax.set_xlabel(r"$\Lambda$")
    ax.set_ylabel("rate")
    ax.set_title(rf"(c) Refinement: $R_0$ / $R_1$ / $R_{{\geq 2}}$ (K=10, n={n_label})")
    ax.set_ylim(0.0, 1.05)
    _style_lambda_xaxis(ax, lambdas)
    _legend_below(ax, ncol=3, fontsize=9)

    ax = fig.add_subplot(gs[1, 3:6])
    ax.axhline(0.0, color="#888", lw=1.0, ls="--")
    y_dj = np.asarray([v if m else float("nan") for v, m in zip(soft_out["dJ025"], mask)], float)
    y_lo = np.asarray([v if m else float("nan") for v, m in zip(soft_out["dJ025_lo"], mask)], float)
    y_hi = np.asarray([v if m else float("nan") for v, m in zip(soft_out["dJ025_hi"], mask)], float)
    xs_a = np.asarray(xs, float)
    m_dj = np.isfinite(y_dj) & np.isfinite(y_lo) & np.isfinite(y_hi)
    l_dj, = ax.plot(xs_a[m_dj], y_dj[m_dj], "-o", color="#ff7f0e", lw=2.2, ms=6, label=r"$\Delta J^{(0.25)}$")
    ax.fill_between(xs_a[m_dj], y_lo[m_dj], y_hi[m_dj], color="#ff7f0e", alpha=0.22, linewidth=0)
    ax.set_xlabel(r"$\Lambda$")
    ax.set_ylabel(r"paired $\Delta J^{(0.25)}$")
    ax.set_title(r"(d) Refinement: paired $\Delta J^{(0.25)}$ (95\% CI)")
    ax.set_ylim(*_ylim_data(
        [float(v) for v in list(y_dj[m_dj]) + list(y_lo[m_dj]) + list(y_hi[m_dj])],
        pad_frac=0.20,
    ))
    _style_lambda_xaxis(ax, lambdas)
    _legend_below(ax, [l_dj], [l_dj.get_label()], ncol=1, fontsize=9)

    # --- (e–f) ---
    ax = fig.add_subplot(gs[2, 0:3])
    ax2 = fig.add_subplot(gs[2, 3:6])
    repair_out = dump.get("repair") or {}
    if repair_out.get("n"):
        xs = list(repair_out["Lambda"])
        rmask = [int(n) > 0 for n in repair_out["n"]]
        n_r = next((int(n) for n in repair_out["n"] if int(n) > 0), 0)
        n_rj = max((int(n) for n in repair_out.get("n_joint", []) if int(n) > 0), default=0)
        for y, col, lab, mk in (
            (repair_out["R_pass"], "#d62728", r"$R_{\mathrm{pass}}$", "o"),
            (repair_out["R0"], "#2ca02c", r"$R_0$", "s"),
            (repair_out["R1"], "#1f77b4", r"$R_1$", "^"),
        ):
            yy = [v if m else float("nan") for v, m in zip(y, rmask)]
            ax.plot(xs, yy, "-" + mk, color=col, lw=2.0, ms=6, label=lab)
        ax.set_xlabel(r"$\Lambda$")
        ax.set_ylabel("rate")
        ax.set_title(rf"(e) Repair: $R_{{\mathrm{{pass}}}}$ / $R_0$ / $R_1$ (n={n_r})")
        ax.set_ylim(0.0, 1.05)
        _style_lambda_xaxis(ax, lambdas)
        _legend_below(ax, ncol=3, fontsize=9)

        ax2.axhline(0.0, color="#888", lw=1.0, ls="--")
        y_rdj = np.asarray([v if m else float("nan") for v, m in zip(repair_out["dJ025"], rmask)], float)
        y_rlo = np.asarray([v if m else float("nan") for v, m in zip(repair_out["dJ025_lo"], rmask)], float)
        y_rhi = np.asarray([v if m else float("nan") for v, m in zip(repair_out["dJ025_hi"], rmask)], float)
        xs_r = np.asarray(xs, float)
        m_r = np.isfinite(y_rdj) & np.isfinite(y_rlo) & np.isfinite(y_rhi)
        ax2.plot(xs_r[m_r], y_rdj[m_r], "-o", color="#ff7f0e", lw=2.2, ms=6)
        ax2.fill_between(xs_r[m_r], y_rlo[m_r], y_rhi[m_r], color="#ff7f0e", alpha=0.22, linewidth=0)
        ax2.set_xlabel(r"$\Lambda$")
        ax2.set_ylabel(r"paired $\Delta J^{(0.25)}$")
        ax2.set_title(
            rf"(f) Repair: jointly repaired $\Delta J^{{(0.25)}}$ "
            rf"($n_{{\mathrm{{joint}}}}$≈{n_rj}, 95\% CI)"
        )
        fin = [float(v) for v in list(y_rdj[m_r]) + list(y_rlo[m_r]) + list(y_rhi[m_r])]
        ax2.set_ylim(*_ylim_data(fin if fin else [0.0], pad_frac=0.20))
        _style_lambda_xaxis(ax2, lambdas)
    else:
        for a, title in (
            (ax, r"(e) Repair: $R_{\mathrm{pass}}$ / $R_0$ / $R_1$"),
            (ax2, r"(f) Repair: jointly repaired $\Delta J^{(0.25)}$"),
        ):
            a.text(0.5, 0.5, "repair results pending", ha="center", va="center",
                   transform=a.transAxes, color="#666")
            a.set_title(title)
            a.set_xlabel(r"$\Lambda$")
            _style_lambda_xaxis(a, lambdas)

    # --- (g–i) fixed-pool per-task argmin ---
    if has_fixed:
        fp = dump["fixed_pool"]
        xs = list(fp["Lambda"])
        n_t = next((int(n) for n in fp.get("n_tasks", []) if int(n) > 0), 0)
        n_mix = int(fp.get("n_mixed", 0))

        ax = fig.add_subplot(gs[3, 0:2])
        for y, col, lab, mk in (
            (fp["p0"], "#2ca02c", r"$R_0$", "s"),
            (fp["p1"], "#1f77b4", r"$R_1$", "^"),
            (fp["p2"], "#d62728", r"$R_{\geq 2}$", "o"),
        ):
            ax.plot(xs, y, "-" + mk, color=col, lw=2.0, ms=5, label=lab)
        ax.set_xlabel(r"$\Lambda$")
        ax.set_ylabel("rate")
        ax.set_title(rf"(g) Fixed-pool $\arg\min J$: $C^\star$ (n={n_t}, mixed={n_mix})")
        ax.set_ylim(0.0, 1.05)
        _style_lambda_xaxis(ax, lambdas)
        _legend_below(ax, ncol=3, fontsize=8)

        ax = fig.add_subplot(gs[3, 2:4])
        styles = {0: ("-", "#2ca02c"), 1: ("-", "#1f77b4"), 2: ("-", "#d62728")}
        for k, q in (fp.get("q_k") or {}).items():
            ki = int(k)
            ls, col = styles.get(ki, ("-", "k"))
            ax.plot(xs, q, ls, color=col, lw=2.0, marker="o", ms=5, label=rf"$q_{ki}$")
        ax.set_xlabel(r"$\Lambda$")
        ax.set_ylabel(r"selected $q_k$")
        ax.set_title(r"(h) Fixed-pool: selected $q_k$")
        ax.set_ylim(0.0, 1.05)
        _style_lambda_xaxis(ax, lambdas)
        _legend_below(ax, ncol=3, fontsize=8)

        ax = fig.add_subplot(gs[3, 4:6])
        ax.plot(xs, fp["id_flip"], "-o", color="#9467bd", lw=2.0, ms=5, label=r"ID flip")
        ax.plot(xs, fp["c_flip"], "-s", color="#8c564b", lw=2.0, ms=5, label=r"$C^\star$ flip")
        ax.set_xlabel(r"$\Lambda$")
        ax.set_ylabel(r"flip rate vs $\Lambda{=}0.25$")
        ax.set_title(r"(i) Fixed-pool: selection flips")
        ax.set_ylim(-0.02, 1.05)
        _style_lambda_xaxis(ax, lambdas)
        _legend_below(ax, ncol=2, fontsize=8)

    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"wrote {out_stem}.{{png,pdf}}")


def plot_figure(
    cands: list[dict],
    soft_root: Path,
    out_stem: Path,
    lambdas: tuple[float, ...] = LAMBDAS,
    repair_root: Path | None = None,
    cands_b: list[dict] | None = None,
    pool_rank_cands: list[dict] | None = None,
) -> None:
    del pool_rank_cands
    base = cands_b if cands_b is not None else cands
    xs, q_series, e_series = panel_b_qk(base, lambdas)
    dump = {
        "n": len(cands),
        "n_b": len(base),
        "lambdas": list(lambdas),
        "panel_a_mass": {"Lambda": xs, "q_k": {str(k): v for k, v in q_series.items()}, "E_C": e_series},
        "panel_b_score": {},
        "refinement": {},
        "repair": {},
    }
    xs, series = panel_a_delta_j(cands, lambdas)
    dump["panel_b_score"] = {"Lambda": xs, "by_cstar": {str(k): v for k, v in series.items()}}
    xs, soft_out = panel_soft_cma_tradeoff(soft_root, lambdas, k=10)
    dump["refinement"] = {"Lambda": xs, **soft_out}
    if repair_root is not None and Path(repair_root).is_dir():
        xs, repair_out = panel_repair_outcomes(Path(repair_root), lambdas, k=10)
        dump["repair"] = {"Lambda": xs, **repair_out}
    plot_from_dump(dump, out_stem)


def _merge_cands(base: list[dict], extra: list[dict], *, only_cstar: int | None = None) -> list[dict]:
    seen = {(c["task_id"], c["candidate_id"]) for c in base}
    out = list(base)
    for c in extra:
        if only_cstar is not None and int(round(float(c["c_star"]))) != int(only_cstar):
            continue
        key = (c["task_id"], c["candidate_id"])
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="bottle")
    ap.add_argument("--pool", default="ral_v2/bottle/e08_pool_fixed_m")
    ap.add_argument(
        "--cstar2-pool",
        default="ral_v2/bottle/e08_pool_cstar2_m",
        help="extra pool; only C*=2 hard-pass cands are merged into (a)/(b)",
    )
    ap.add_argument("--soft-root", default="ral_v2/bottle/results/RAL_E03_lambda_soft_cma_hc10")
    ap.add_argument("--repair-root", default="ral_v2/bottle/results/RAL_E04_lambda_soft_cma_hc10")
    ap.add_argument("--grasp-subset", default="G10")
    ap.add_argument("--split-filter", default="cal")
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--out", default="paper/imgs/appendix/lambda_mechanism")
    ap.add_argument("--dump-json", default="")
    args = ap.parse_args()

    print("collecting pool candidates (offline rescore)...")
    cache = Path(args.out).with_name(Path(args.out).name + "_cands.json")
    if cache.is_file() and not args.refresh_cache:
        print("loading cache", cache)
        raw = json.loads(cache.read_text())
        cands = raw["cands"]
        base = raw.get("cands_b") or [c for c in cands if int(round(float(c["c_star"]))) != 2]
    else:
        base = collect_pool_candidates(
            args.object_id,
            Path(args.pool),
            grasp_subset=args.grasp_subset,
            max_tasks=args.max_tasks,
            split_filter=args.split_filter or None,
        )
        cands = list(base)
        if args.cstar2_pool:
            extra = collect_pool_candidates(
                args.object_id,
                Path(args.cstar2_pool),
                grasp_subset=args.grasp_subset,
                max_tasks=args.max_tasks,
                split_filter=args.split_filter or None,
            )
            n0 = len(cands)
            cands = _merge_cands(cands, extra, only_cstar=2)
            print(f"merged C*=2 from {args.cstar2_pool}: +{len(cands) - n0}")
        cache.write_text(json.dumps({
            "cands": cands,
            "cands_b": base,
            "pools": [args.pool, args.cstar2_pool],
        }) + "\n")
        print("wrote cache", cache)
    print(f"n hard-pass cands={len(cands)} (panel_b n={len(base)})")
    from collections import Counter
    print("C* hist", Counter(int(round(c["c_star"])) for c in cands))

    repair_root = Path(args.repair_root)
    dump = {
        "n": len(cands),
        "n_b": len(base),
        "lambdas": list(LAMBDAS),
        "panel_a_mass": {},
        "panel_b_score": {},
        "refinement": {},
        "repair": {},
    }
    xs, q_series, e_series = panel_b_qk(base, LAMBDAS)
    dump["panel_a_mass"] = {"Lambda": xs, "q_k": {str(k): v for k, v in q_series.items()}, "E_C": e_series}
    xs, series = panel_a_delta_j(cands, LAMBDAS)
    dump["panel_b_score"] = {
        "Lambda": xs,
        "by_cstar": {str(k): v for k, v in series.items()},
    }
    xs, soft_out = panel_soft_cma_tradeoff(Path(args.soft_root), LAMBDAS, k=10)
    dump["refinement"] = {"Lambda": xs, **soft_out}
    if repair_root.is_dir():
        xs, repair_out = panel_repair_outcomes(repair_root, LAMBDAS, k=10)
        dump["repair"] = {"Lambda": xs, **repair_out}
    xs, fixed_out = panel_fixed_pool_argmin(cands, LAMBDAS)
    dump["fixed_pool"] = {"Lambda": xs, **fixed_out}
    out_stem = Path(args.out)
    dump_path = Path(args.dump_json) if args.dump_json else out_stem.with_suffix(".json")
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    def _clean(o):
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        return o
    dump_path.write_text(json.dumps(_clean(dump), indent=2) + "\n")
    print("wrote", dump_path)

    plot_from_dump(dump, out_stem)


if __name__ == "__main__":
    main()
