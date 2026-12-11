"""Sync prior-v7 Exp1/2/3 numeric summaries into paper TBD placeholders / imgs."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sync prior-v7 results into paper/")
    p.add_argument("--prior_root", default="experiment/results/paper/prior_v7")
    p.add_argument("--paper_dir", default="paper")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    root = Path(args.prior_root)
    paper = Path(args.paper_dir)
    imgs = paper / "imgs"
    imgs.mkdir(parents=True, exist_ok=True)

    copies = [
        (root / "exp1_utility" / "exp1_aligned_spectrum.pdf", imgs / "exp1_j_path_spectrum.pdf"),
        (root / "exp2_surrogate" / "exp2_surrogate_scatter.pdf", imgs / "exp2_surrogate_scatter.pdf"),
        (root / "exp2_surrogate" / "exp2_topk_sweep.pdf", imgs / "exp2_topk_sweep.pdf"),
    ]
    done = []
    for src, dst in copies:
        if src.is_file():
            shutil.copy2(src, dst)
            done.append(str(dst))

    report = {
        "copied_figures": done,
        "exp1": _load(root / "exp1_utility" / "exp1_spectrum_summary.json"),
        "exp2": _load(root / "exp2_surrogate" / "exp2_surrogate_summary.json"),
        "exp12_frozen": _load(root / "EXP12_FROZEN.json"),
        "ic_summary": _find_ic_summary(root / "ic_repair_compact_v3_prior"),
    }
    out = root / "paper_sync_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(out), "copied": done}, indent=2))


def _load(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _find_ic_summary(ic_root: Path):
    for name in ("summary.json", "campaign_summary.json", "STATUS.json"):
        p = ic_root / name
        if p.is_file():
            return _load(p)
    return None


if __name__ == "__main__":
    main()
