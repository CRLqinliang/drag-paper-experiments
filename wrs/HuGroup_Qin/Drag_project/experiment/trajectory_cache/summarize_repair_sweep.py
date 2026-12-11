"""Summarize repair sweep manifest: pick best Rec@K / HCP@K per run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _best_rec(manifest: dict) -> dict | None:
    best = None
    for run in manifest.get("runs", []):
        props = (run.get("metrics") or {}).get("proposed", {})
        inf = props.get("infeasible") or {}
        rec = inf.get("Rec@K")
        hcp = inf.get("HCP@K")
        if rec is None:
            continue
        score = float(rec) * 100.0 + float(hcp or 0.0)
        if best is None or score > best["score"]:
            best = {"name": run["name"], "Rec@K": rec, "HCP@K": hcp, "score": score, "run_dir": run.get("run_dir")}
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    best = _best_rec(manifest)
    print(json.dumps({"manifest": str(args.manifest), "best": best}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
