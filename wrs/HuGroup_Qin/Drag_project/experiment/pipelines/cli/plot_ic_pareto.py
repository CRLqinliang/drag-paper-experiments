"""Plot IC Stage-2 recovery-gated Pareto front and knee.

Supports classic ``bo_ic`` layout and compact Union campaign:
  --bo_dir experiment/results/paper/bo_ic/ic_repair_compact_v2_raw/weight_search
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def _load_stage2_and_pareto(bo_dir: Path):
    # Compact layout
    s2_compact = bo_dir / "stage2_union_results.json"
    p_compact = bo_dir / "stage2_pareto.json"
    if s2_compact.exists() and p_compact.exists():
        stage2 = json.loads(s2_compact.read_text(encoding="utf-8"))
        pareto = json.loads(p_compact.read_text(encoding="utf-8"))
        return stage2, pareto, "compact"
    stage2 = json.loads((bo_dir / "stage2_results.json").read_text(encoding="utf-8"))
    pareto = json.loads((bo_dir / "stage2_pareto.json").read_text(encoding="utf-8"))
    return stage2, pareto, "classic"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bo_dir", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    bo_dir = Path(args.bo_dir)
    stage2, pareto, mode = _load_stage2_and_pareto(bo_dir)
    out = Path(args.out) if args.out else bo_dir / "figures" / "ic_pareto.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = stage2["results"]
    gated = set(pareto["gated_config_ids"])
    front = set(pareto["pareto_config_ids"])
    knee_id = pareto.get("knee_config_id")
    conn_id = pareto.get("connectivity_endpoint_id")
    preserve_id = pareto.get("preserve_endpoint_id")

    xs, ys, rs, colors, sizes, labels = [], [], [], [], [], []
    for r in rows:
        m = r["metrics"]
        xs.append(float(m["mean_j_shgdp_rec_n"]))
        ys.append(float(m["mean_j_dev_rec_n"]))
        rs.append(float(m.get("R_raw", m.get("R_5", m.get("R_clean", 0.0)))))
        cid = r["config_id"]
        if cid == knee_id:
            colors.append("crimson")
            sizes.append(140)
        elif cid == conn_id:
            colors.append("darkorange")
            sizes.append(100)
        elif cid == preserve_id:
            colors.append("mediumpurple")
            sizes.append(100)
        elif cid in front:
            colors.append("steelblue")
            sizes.append(80)
        elif cid in gated:
            colors.append("seagreen")
            sizes.append(50)
        else:
            colors.append("0.7")
            sizes.append(30)
        labels.append(cid)

    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    ax.scatter(xs, ys, c=colors, s=sizes, edgecolors="k", linewidths=0.4, zorder=3)
    for x, y, r_raw, cid in zip(xs, ys, rs, labels):
        if cid in front or cid == knee_id or cid in (conn_id, preserve_id):
            tag = cid
            if cid == knee_id:
                tag = f"{cid} (knee)"
            elif cid == conn_id:
                tag = f"{cid} (conn)"
            elif cid == preserve_id:
                tag = f"{cid} (preserve)"
            ax.annotate(
                f"{tag}\n$R_{{\\mathrm{{raw}}}}$={r_raw:.2f}", (x, y),
                textcoords="offset points", xytext=(4, 4), fontsize=7,
            )
    front_pts = [(x, y) for x, y, cid in zip(xs, ys, labels) if cid in front]
    if front_pts:
        front_pts = sorted(front_pts, key=lambda t: t[0])
        ax.plot(
            [p[0] for p in front_pts], [p[1] for p in front_pts],
            "-.", color="steelblue", lw=1.0, alpha=0.7, label="Pareto front",
        )
    # Gate-out markers (grey) already plotted; annotate legend-like note.
    ax.set_xlabel(r"Connectivity: mean $\widetilde J_{\mathrm{shgdp}}$ (raw-recovered)")
    ax.set_ylabel(r"Preserve: mean $\widetilde J_{\mathrm{dev}}$ (raw-recovered)")
    gate = pareto.get("gate_metric", "R_raw")
    title = (
        f"IC Union repair: {gate}-gated CP Pareto"
        if mode == "compact"
        else "IC Stage-2 recovery-gated Pareto"
    )
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    pdf = out.with_suffix(".pdf")
    fig2, ax2 = plt.subplots(figsize=(5.4, 4.3))
    ax2.scatter(xs, ys, c=colors, s=sizes, edgecolors="k", linewidths=0.4, zorder=3)
    if front_pts:
        ax2.plot(
            [p[0] for p in front_pts], [p[1] for p in front_pts],
            "-.", color="steelblue", lw=1.0, alpha=0.7, label="Pareto front",
        )
    for x, y, r_raw, cid in zip(xs, ys, rs, labels):
        if cid in front or cid == knee_id or cid in (conn_id, preserve_id):
            tag = cid
            if cid == knee_id:
                tag = f"{cid} (knee)"
            elif cid == conn_id:
                tag = f"{cid} (conn)"
            elif cid == preserve_id:
                tag = f"{cid} (preserve)"
            ax2.annotate(
                f"{tag}\n$R_{{\\mathrm{{raw}}}}$={r_raw:.2f}", (x, y),
                textcoords="offset points", xytext=(4, 4), fontsize=7,
            )
    ax2.set_xlabel(r"Connectivity: mean $\widetilde J_{\mathrm{shgdp}}$ (raw-recovered)")
    ax2.set_ylabel(r"Preserve: mean $\widetilde J_{\mathrm{dev}}$ (raw-recovered)")
    ax2.set_title(title)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best", fontsize=8)
    fig2.tight_layout()
    fig2.savefig(pdf)
    plt.close(fig)
    plt.close(fig2)
    print(f"[plot_ic_pareto] wrote {out} and {pdf}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
