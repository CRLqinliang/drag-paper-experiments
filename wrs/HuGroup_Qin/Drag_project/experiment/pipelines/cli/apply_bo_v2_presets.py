#!/usr/bin/env python3
"""Merge four ``run_bo_v2`` ``*_best.json`` files into ``preset_weights_v2.json``."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.protocol_v2.bo_weights import write_preset_weights_json


def main() -> None:
    p = argparse.ArgumentParser(description="Wire BO v2 bests into preset_weights_v2.json")
    p.add_argument(
        "--bo_dir",
        default="experiment/results/paper/bo_v4_dbs",
        help="Directory containing feasible_preserve/, feasible_connectivity/, ...",
    )
    p.add_argument(
        "--out",
        default="experiment/results/paper/bo_v4_dbs/preset_weights_v2.json",
    )
    p.add_argument(
        "--allow_partial",
        action="store_true",
        help="Write presets only for cases that already have *_best.json",
    )
    args = p.parse_args()
    bo_dir = Path(args.bo_dir)
    out_path = Path(args.out)
    data = write_preset_weights_json(
        bo_dir, out_path, require_all=not args.allow_partial,
    )
    print(f"[apply_bo_v2_presets] wrote {out_path} ({len(data)} cases)")


if __name__ == "__main__":
    main()
