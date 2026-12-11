"""Analyze prior-v7 Exp1: exact Q_k / F_K release spectrum + dual-panel figure."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiment.protocol_v2.prior_v7_protocol import PriorV7Manifest
from experiment.protocol_v2.prior_v7_spectrum import (
    SpectrumEntry,
    offline_lambda_sensitivity,
    stratify_and_group,
    summarize_groups,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="prior-v7 Exp1 spectrum analysis")
    p.add_argument("--manifest", required=True)
    p.add_argument("--pools", default=None, help="defaults to common_pool/test_pools.json")
    p.add_argument("--out_dir", default=None, help="defaults to <root>/exp1_utility")
    p.add_argument(
        "--num_release_layers", type=int, default=None,
        help="optional override for representative M used only to choose K_max; "
             "default = median M inferred from stored log_s_h_by_k",
    )
    p.add_argument("--min_stratum_n", type=int, default=5)
    return p


def _load_entries(pools_path: Path) -> list[SpectrumEntry]:
    blob = json.loads(pools_path.read_text(encoding="utf-8"))
    out: list[SpectrumEntry] = []
    for task in blob:
        tid = str(task["task_id"])
        for e in task.get("pool") or []:
            if not e.get("hard_pass"):
                continue
            log_s = e.get("log_s_h_by_k")
            if not log_s:
                continue
            n_rg = e.get("n_rg_star")
            n_sw = e.get("n_sw_star")
            if n_rg is None or n_sw is None:
                continue
            j = float(e["j_shgdp"])
            if not math.isfinite(j):
                continue
            log_s_h = e.get("log_s_h")
            if log_s_h is None:
                finite = [v for v in log_s if math.isfinite(float(v))]
                log_s_h = float(np.logaddexp.reduce(np.asarray(finite))) if finite else float("-inf")
            out.append(SpectrumEntry(
                task_id=tid,
                proposal_id=str(e["proposal_id"]),
                j_shgdp=j,
                c_star=int(n_rg) + int(n_sw),
                log_s_h_by_k=tuple(float(v) for v in log_s),
                log_s_h=float(log_s_h),
                log_n_paths_by_k=(
                    tuple(float(v) for v in e["log_n_paths_by_k"])
                    if e.get("log_n_paths_by_k") is not None else None
                ),
            ))
    return out


def write_spectrum_figure(summary: dict, out_dir: Path) -> Path:
    import matplotlib.pyplot as plt

    k_max = int(summary["k_max"])
    ks = np.arange(k_max + 1)
    colors = {"low": "#1a7a40", "mid": "#4a9f8a", "high": "#1f5fa8"}
    labels = {
        "low": r"low $J_{\mathrm{shgdp}}$",
        "mid": r"mid $J_{\mathrm{shgdp}}$",
        "high": r"high $J_{\mathrm{shgdp}}$",
    }
    fs = 18
    with plt.rc_context({
        "font.family": "serif",
        "font.size": fs,
        "mathtext.fontset": "stix",
    }):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
        for name in ("low", "mid", "high"):
            g = summary["groups"].get(name) or {}
            if not g:
                continue
            q = np.asarray(g["Q_k_mean"], dtype=np.float64)
            f = np.asarray(g["F_K_mean"], dtype=np.float64)
            q_ci = np.asarray(g["Q_k_ci95"], dtype=np.float64)
            f_ci = np.asarray(g["F_K_ci95"], dtype=np.float64)
            c = colors[name]
            axes[0].plot(ks, q, "o-", lw=2.5, ms=8, color=c, label=labels[name])
            axes[0].fill_between(ks, q_ci[:, 0], q_ci[:, 1], color=c, alpha=0.15)
            axes[1].plot(ks, f, "o-", lw=2.5, ms=8, color=c, label=labels[name])
            axes[1].fill_between(ks, f_ci[:, 0], f_ci[:, 1], color=c, alpha=0.15)
        axes[0].set_ylabel(r"$Q_k = S_{h,k}/\pi_M(k)$")
        axes[0].set_title(r"Prior-favored support fraction")
        axes[1].set_ylabel(r"$F_K$")
        axes[1].set_title(r"Cumulative prior-mass contribution")
        axes[1].set_ylim(-0.02, 1.02)
        for ax in axes:
            ax.set_xticks(ks)
            ax.set_xlabel(r"release level $k=N_{\mathrm{rg}}+N_{\mathrm{sw}}$")
            ax.grid(True, ls=":", alpha=0.35)
            ax.legend(frameon=False, fontsize=14)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        fig.tight_layout()
        out = out_dir / "exp1_qk_fk_spectrum"
        fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
    return out.with_suffix(".pdf")


def main() -> None:
    args = _build_parser().parse_args()
    manifest = PriorV7Manifest.load(Path(args.manifest))
    root = Path(args.manifest).parent
    pools_path = Path(args.pools or (root / "common_pool" / "test_pools.json"))
    out_dir = Path(args.out_dir or (root / "exp1_utility"))
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = _load_entries(pools_path)
    groups = stratify_and_group(entries, min_stratum_n=args.min_stratum_n)
    summary = summarize_groups(
        groups,
        lambda_rg=manifest.lambda_rg,
        lambda_sw=manifest.lambda_sw,
        num_release_layers=args.num_release_layers,
        mass_threshold=manifest.prior_mass_coverage,
    )
    summary["protocol_tag"] = manifest.protocol_tag
    summary["protocol_version"] = manifest.protocol_version
    summary["n_hard_pass_entries"] = len(entries)
    summary["pools_path"] = str(pools_path)

    sens = offline_lambda_sensitivity(
        entries,
        lambdas=(0.5, 1.0, 2.0),
        num_release_layers=int(summary["num_release_layers"]),
        mass_threshold=manifest.prior_mass_coverage,
    )

    (out_dir / "exp1_spectrum_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    (out_dir / "exp1_lambda_sensitivity.json").write_text(
        json.dumps(sens, indent=2) + "\n", encoding="utf-8",
    )
    fig = write_spectrum_figure(summary, out_dir)
    print(json.dumps({
        "n_entries": len(entries),
        "k_max": summary["k_max"],
        "group_sizes": {k: v["n_proposals"] for k, v in summary["groups"].items()},
        "figure": str(fig),
        "summary": str(out_dir / "exp1_spectrum_summary.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
