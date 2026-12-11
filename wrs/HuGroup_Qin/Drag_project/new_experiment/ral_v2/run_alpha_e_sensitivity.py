"""Appendix: α_e (=gamma_e) sensitivity on frozen RAL-E02 candidate pools.

For each object and each α_e, recompute sequence-calibrated J_esdp on the
existing E02 candidates (hard labels reused) and report Spearman ρ vs
J_shgdp, hard-pass AP, and G_10 on the diagnostic test cohort.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.ebm_bridge import (
    load_calibrated_runtime,
    load_grasp_features,
    make_local_cost_fn,
)
from new_experiment.core.mode_index import ModeIndex
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2 import GAMMA_E_PROPOSED
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.rescore_e02_hseq import HSEQ_MARGIN_OFFSET, _hseq_h
from new_experiment.ral_v2.rescore_e02_without_beta import (
    _amplitude_grid_for_rows,
    _pool_by_hash,
)
from new_experiment.ral_v2.run_e02_surrogate import _ordered_task_ids, _soft_scores
from new_experiment.ral_v2.summarize_e02 import COHORT_TASK_LIMITS, _ap

ensure_pythonpath()

OBJECTS = ("bottle", "bunny", "big_screwer", "mug", "pitcher")
OBJECT_LABEL = {
    "bottle": "Bottle", "bunny": "Bunny", "big_screwer": "Pentagon",
    "mug": "Mug", "pitcher": "Pitcher",
}
# Around frozen α_e=32; includes protocol grid {16,32,64,128}.
ALPHA_GRID = (4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)


def _rank_rho(soft: np.ndarray, hard: np.ndarray) -> float:
    if soft.size < 3 or np.unique(hard).size < 2:
        return float("nan")
    rho = spearmanr(soft, hard).correlation
    return float(rho) if rho == rho else float("nan")


def _task_metrics(rows: list[dict], soft: list[float], *, k: int = 10) -> dict:
    soft_a = np.asarray(soft, dtype=np.float64)
    hard_j = np.asarray([
        float(r["j_shgdp"]) if math.isfinite(float(r["j_shgdp"])) else 1e6
        for r in rows
    ], dtype=np.float64)
    hard_pass = np.asarray([bool(r["hard_pass"]) for r in rows], dtype=bool)
    order = np.argsort(soft_a)
    top = order[: min(k, len(order))]
    finite_top = [
        float(rows[i]["j_shgdp"])
        for i in top
        if bool(rows[i]["hard_pass"]) and math.isfinite(float(rows[i]["j_shgdp"]))
    ]
    return {
        "rho_j": _rank_rho(soft_a, hard_j),
        "ap": _ap(order, hard_pass),
        "g10": float(min(finite_top)) if finite_top else float("nan"),
        "s10": float(hard_pass[top].any()),
    }


def _mean_finite(vals: list[float]) -> float:
    x = [float(v) for v in vals if math.isfinite(float(v))]
    return float(np.mean(x)) if x else float("nan")


def sweep_object(
    object_id: str,
    alphas: tuple[float, ...] = ALPHA_GRID,
    *,
    device: str | None = None,
) -> dict:
    cfg = load_config(
        f"new_experiment/configs/experiment_ral_v2_{object_id}.yaml",
        data_mode="full",
    )
    e02_dir = RAL_V2_ROOT / object_id / "results" / "RAL_E02_paired_G20"
    if not (e02_dir / "e02_run_meta.json").is_file():
        e02_dir = RAL_V2_ROOT / object_id / "results" / "RAL_E02"
    meta = json.loads((e02_dir / "e02_run_meta.json").read_text())
    cfg = replace(cfg, stretch_max=float(meta["candidate_protocol"]["stretch_max"]))
    if device:
        cfg = replace(cfg, device=device)

    spec = get_object(object_id)
    manifest = load_grasp_manifest(object_id)
    coh = RAL_V2_ROOT / object_id / "e02_diagnostic_cohorts.json"
    if not coh.is_file():
        coh = RAL_V2_ROOT / object_id / "cohorts.json"
    cohorts = json.loads(coh.read_text())
    ordered_ids = _ordered_task_ids(
        cohorts, ("diagnostic_calibration", "diagnostic_test")
    )
    order_index = {eid: i for i, eid in enumerate(ordered_ids)}
    task_ids = list(
        cohorts["diagnostic_test"][: COHORT_TASK_LIMITS["diagnostic_test"]]
    )
    test_ids = list(task_ids)
    subset_idxs = list(manifest["G20_indices"])
    k_num = len(subset_idxs)
    mode_index = ModeIndex(num_grasps=k_num, num_families=8)
    rcfg = make_repair_config(cfg)
    bank = RAL_V2_ROOT / object_id / "e02_diagnostic_bank_v1"
    if not (bank / "endpoints.json").is_file():
        bank = RAL_V2_ROOT / object_id / "straight_bank"
    rows_path = e02_dir / "e02_candidates.jsonl"
    rows = [
        json.loads(line)
        for line in rows_path.read_text().splitlines()
        if line.strip()
    ]
    by_eid: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_eid[row["endpoint_id"]].append(row)
    for eid in by_eid:
        by_eid[eid].sort(key=lambda r: int(r["candidate_i"]))
    missing = [eid for eid in task_ids if eid not in by_eid]
    if missing:
        raise RuntimeError(f"{object_id}: missing E02 rows for {missing[:3]}")

    fallback_amplitudes = _amplitude_grid_for_rows(rows)
    # Always load weights onto the requested device; fall back to CPU if CUDA
    # is unavailable in this process.
    req = str(device or cfg.device)
    if req.startswith("cuda") and not torch.cuda.is_available():
        req = "cpu"
    fa_rt, h_e, t_e = load_calibrated_runtime(
        cfg.paths.family_aware_checkpoint, torch.device(req)
    )
    grasp_feat = torch.as_tensor(
        load_grasp_features(str(spec.grasp_fps40_path)), dtype=torch.float32
    )[subset_idxs]
    fa_h = _hseq_h(h_e, t_e)

    # soft[eid][alpha] = list of j_esdp aligned with by_eid[eid]
    soft: dict[str, dict[float, list[float]]] = {
        eid: {float(a): [] for a in alphas} for eid in task_ids
    }

    for ti, eid in enumerate(task_ids):
        task_rows = by_eid[eid]
        npz = dict(np.load(bank / f"{eid}.npz", allow_pickle=False))
        se2_line = np.asarray(npz["se2"], dtype=np.float64)
        pos0 = torch.as_tensor(npz["pos0"], dtype=torch.float32)
        rot0 = torch.as_tensor(npz["rot0"], dtype=torch.float32)
        need = {r["candidate_hash"] for r in task_rows}
        task_amps = sorted(
            {
                float(r["candidate_meta"]["amplitude"])
                for r in task_rows
                if "amplitude" in (r.get("candidate_meta") or {})
            }
        )
        amplitudes = (
            np.asarray(task_amps, dtype=np.float64)
            if task_amps
            else fallback_amplitudes
        )
        by_hash = _pool_by_hash(
            se2_line,
            cfg,
            object_radius=float(spec.object_radius),
            seed=int(cfg.seed) + 1000 * int(order_index[eid]),
            amplitudes=amplitudes,
            max_direction_trial=3000,
            need_hashes=need,
        )
        with torch.no_grad():
            for alpha in alphas:
                fn = make_local_cost_fn(
                    fa_rt,
                    grasp_feat,
                    list(range(k_num)),
                    pos0,
                    rot0,
                    fa_h,
                    t_e,
                    gamma_e=float(alpha),
                )
                js = []
                for row in task_rows:
                    se2, s_values = by_hash[row["candidate_hash"]]
                    js.append(
                        float(
                            _soft_scores(se2, s_values, fn, mode_index, rcfg)["j_esdp"]
                        )
                    )
                soft[eid][float(alpha)] = js
        print(
            f"[{object_id} {ti + 1}/{len(task_ids)}] {eid[:8]} n={len(task_rows)}",
            flush=True,
        )

    by_alpha = []
    for alpha in alphas:
        task_vals = []
        for eid in test_ids:
            task_vals.append(
                _task_metrics(by_eid[eid], soft[eid][float(alpha)], k=10)
            )
        by_alpha.append({
            "alpha_e": float(alpha),
            "n_tasks": len(task_vals),
            "rho_j": _mean_finite([v["rho_j"] for v in task_vals]),
            "ap": _mean_finite([v["ap"] for v in task_vals]),
            "g10": _mean_finite([v["g10"] for v in task_vals]),
            "s10": _mean_finite([v["s10"] for v in task_vals]),
            "per_task": task_vals,
        })

    return {
        "object_id": object_id,
        "label": OBJECT_LABEL.get(object_id, object_id),
        "n_test": len(test_ids),
        "hseq_margin_offset": HSEQ_MARGIN_OFFSET,
        "h_e": float(h_e),
        "t_e": float(t_e),
        "h_e_hseq": float(fa_h),
        "frozen_alpha_e": float(GAMMA_E_PROPOSED),
        "alphas": [float(a) for a in alphas],
        "by_alpha": by_alpha,
    }


def plot_dump(dump: dict, out_stem: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from PIL import Image

    for _p in (
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
    ):
        p = Path(_p)
        if p.is_file():
            font_manager.fontManager.addfont(str(p))

    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 14,
        "axes.labelsize": 15,
        "axes.titlesize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    objs = dump["objects"]
    alphas = list(dump["alphas"])
    frozen = float(dump["frozen_alpha_e"])
    colors = {
        "Bottle": "#1f77b4",
        "Bunny": "#ff7f0e",
        "Pentagon": "#2ca02c",
        "Mug": "#d62728",
        "Pitcher": "#9467bd",
    }
    metrics = (
        ("rho_j", r"Spearman $\rho$ vs $J_{\mathrm{shgdp}}$", (0.0, 1.0)),
        ("ap", r"hard-pass AP", (0.0, 1.05)),
        ("g10", r"$G_{10}$ (lower better)", None),
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, (key, ylab, ylim) in zip(axes, metrics):
        for obj in objs:
            ys = [float(row[key]) for row in obj["by_alpha"]]
            lab = obj["label"]
            ax.plot(
                alphas, ys, "-o", color=colors.get(lab, "k"), lw=2.0, ms=5, label=lab,
            )
        ax.axvline(frozen, color="#888", ls="--", lw=1.2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(alphas)
        ax.set_xticklabels([f"{a:g}" for a in alphas])
        ax.set_xlabel(r"$\alpha_e$")
        ax.set_ylabel(ylab)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()

    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png = out_stem.with_suffix(".png")
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    Image.open(png).convert("RGB").save(out_stem.with_suffix(".jpg"), quality=95)
    png.unlink(missing_ok=True)
    print("wrote", out_stem.with_suffix(".jpg"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="+", default=list(OBJECTS))
    ap.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=list(ALPHA_GRID),
    )
    ap.add_argument("--device", default="")
    ap.add_argument(
        "--out-dir",
        default="ral_v2/results/alpha_e_sensitivity_paired_v1",
    )
    ap.add_argument(
        "--fig",
        default="paper/imgs/paired_v1/alpha_e_sensitivity",
    )
    args = ap.parse_args()
    alphas = tuple(float(a) for a in args.alphas)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    objects = []
    for oid in args.objects:
        print(f"=== {oid} ===", flush=True)
        res = sweep_object(oid, alphas, device=args.device or None)
        (out_dir / f"{oid}.json").write_text(json.dumps(res, indent=2) + "\n")
        objects.append(res)

    dump = {
        "alphas": list(alphas),
        "frozen_alpha_e": float(GAMMA_E_PROPOSED),
        "hseq_margin_offset": HSEQ_MARGIN_OFFSET,
        "objects": [
            {
                "object_id": o["object_id"],
                "label": o["label"],
                "n_test": o["n_test"],
                "by_alpha": [
                    {
                        "alpha_e": r["alpha_e"],
                        "rho_j": r["rho_j"],
                        "ap": r["ap"],
                        "g10": r["g10"],
                        "s10": r["s10"],
                    }
                    for r in o["by_alpha"]
                ],
            }
            for o in objects
        ],
    }
    dump_path = out_dir / "alpha_e_sensitivity.json"
    dump_path.write_text(json.dumps(dump, indent=2) + "\n")
    print("wrote", dump_path)
    plot_dump(dump, Path(args.fig))


if __name__ == "__main__":
    main()
