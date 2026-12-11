"""Publish compact IC results: Pareto plot + two compact tables (+ optional overlays)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", default="experiment/results/paper/bo_ic/ic_repair_compact_v2_raw")
    p.add_argument("--paper_fig_dir", default="experiment/results/paper/figures")
    args = p.parse_args(argv)

    out_root = Path(args.out_root)
    fig_dir = Path(args.paper_fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = out_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Pareto plot
    from experiment.pipelines.cli.plot_ic_pareto import main as plot_main
    plot_out = fig_dir / "ic_pareto_compact.png"
    ws = out_root / "weight_search"
    if (ws / "stage2_union_results.json").exists() and (ws / "stage2_pareto.json").exists():
        plot_main(["--bo_dir", str(ws), "--out", str(plot_out)])
    else:
        print("[publish] skip plot: stage2/pareto missing", flush=True)

    # Table 1: surrogate ablation
    abl_path = out_root / "surrogate_ablation" / "surrogate_ablation.json"
    if abl_path.exists():
        abl = json.loads(abl_path.read_text(encoding="utf-8"))
        rows = []
        md_rows = []
        for arm in abl["arms"]:
            m = arm["metrics"]
            rows.append({
                "arm_id": arm["arm_id"],
                "params": arm.get("params"),
                "R_raw": m["R_raw"],
                "R_clean": m["R_clean"],
                "mean_j_shgdp": m.get("mean_j_shgdp_raw", m.get("mean_j_shgdp_rec")),
                "mean_j_dev": m.get("mean_j_dev_raw", m.get("mean_j_dev_rec")),
                "self_intersect_rate": m["self_intersect_rate"],
                "runtime_sec": m["total_elapsed_sec"],
            })
            j = m.get("mean_j_shgdp_raw", m.get("mean_j_shgdp_rec", float("inf")))
            d = m.get("mean_j_dev_raw", m.get("mean_j_dev_rec", float("inf")))
            md_rows.append([
                arm["arm_id"],
                f"{m['R_raw']:.3f}",
                f"{m['R_clean']:.3f}",
                f"{j:.1f}" if j < 1e8 else "—",
                f"{d:.3f}" if d < 1e8 else "—",
                f"{m['self_intersect_rate']:.3f}",
            ])
        blob = {
            "caption": "Fair surrogate tune (primary 13-task, seed 0; lambda_dev=lambda_cmp=0)",
            "winner_arm_id": abl["decision"]["winner_arm_id"],
            "rows": rows,
        }
        (tables_dir / "table_surrogate_ablation.json").write_text(
            json.dumps(blob, indent=2) + "\n", encoding="utf-8",
        )
        (tables_dir / "table_surrogate_ablation.md").write_text(
            _md_table(
                ["arm", "R_raw", "R_clean", "mean J_shgdp_raw", "mean J_dev_raw", "SI rate"],
                md_rows,
            ),
            encoding="utf-8",
        )

    # Table 2: final knee + holdout
    knee_path = out_root / "final_knee.json"
    hold_path = out_root / "holdout_summary.json"
    if knee_path.exists() and hold_path.exists():
        knee = json.loads(knee_path.read_text(encoding="utf-8"))
        hold = json.loads(hold_path.read_text(encoding="utf-8"))
        bp = knee["best_params"]
        blob = {
            "caption": "Final knee weights and holdout metrics",
            "winner_arm_id": knee["winner_arm_id"],
            "config_id": knee["config_id"],
            "best_params": bp,
            "calibration_mean": knee["metrics"],
            "holdout_mean": hold["mean"],
            "holdout_seeds": hold["seeds"],
        }
        (tables_dir / "table_final_knee_holdout.json").write_text(
            json.dumps(blob, indent=2) + "\n", encoding="utf-8",
        )
        md = _md_table(
            ["split", "R_clean", "R_raw", "mean J_shgdp", "mean J_dev", "SI rate"],
            [
                [
                    "calibration (3 seeds)",
                    f"{knee['metrics']['R_clean']:.3f}",
                    f"{knee['metrics']['R_raw']:.3f}",
                    f"{knee['metrics']['mean_j_shgdp_rec']:.1f}",
                    f"{knee['metrics']['mean_j_dev_rec']:.3f}",
                    f"{knee['metrics']['self_intersect_rate']:.3f}",
                ],
                [
                    "holdout (3 seeds)",
                    f"{hold['mean']['R_clean']:.3f}",
                    f"{hold['mean']['R_raw']:.3f}",
                    f"{hold['mean']['mean_j_shgdp_rec']:.1f}",
                    f"{hold['mean']['mean_j_dev_rec']:.3f}",
                    f"{hold['mean']['self_intersect_rate']:.3f}",
                ],
            ],
        )
        md += "\nWeights: " + ", ".join(f"{k}={v}" for k, v in bp.items()) + "\n"
        md += f"Winner surrogate: {knee['winner_arm_id']}\n"
        (tables_dir / "table_final_knee_holdout.md").write_text(md, encoding="utf-8")

    print(f"[publish_ic_compact] tables -> {tables_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
