"""Pick frozen s_max from calibration-only stretch grid."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _parse_grid(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _score_group(rows: list[dict]) -> tuple[float, float, float]:
    if not rows:
        return 0.0, 0.0, float("inf")
    recovery = [bool(r["recovery"]) for r in rows]
    zero_release = [bool(r["zero_release"]) for r in rows]
    rec_rate = float(sum(recovery) / len(recovery))
    zr_rate = float(sum(zero_release) / len(zero_release))
    stretches = [float(r["stretch"]) for r in rows if bool(r["recovery"])]
    mean_stretch = float(sum(stretches) / len(stretches)) if stretches else float("inf")
    return rec_rate, zr_rate, mean_stretch


def pick_s_max(rows: list[dict], grid: list[float]) -> dict:
    allowed = {float(g) for g in grid}
    by_s: dict[float, list[dict]] = defaultdict(list)
    for row in rows:
        s = float(row["s_max"])
        if s in allowed:
            by_s[s].append(row)
    if not by_s:
        raise ValueError(f"no calibration rows for grid {sorted(allowed)}")

    scored = []
    for s in sorted(by_s):
        rec, zr, stretch = _score_group(by_s[s])
        scored.append({
            "s_max": s,
            "n_rows": len(by_s[s]),
            "recovery_rate": rec,
            "zero_release_rate": zr,
            "mean_stretch_success": stretch,
        })
    scored.sort(key=lambda x: (-x["recovery_rate"], -x["zero_release_rate"], x["mean_stretch_success"]))
    chosen = scored[0]
    return {
        "s_max": chosen["s_max"],
        "selection_rule": "max recovery, then zero_release, then min mean stretch (successes only)",
        "grid": sorted(allowed),
        "candidates": scored,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Freeze s_max from calibration rows")
    ap.add_argument("--cal-rows-json", required=True)
    ap.add_argument("--grid", default="1.1,1.2,1.3,1.5,2.0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with Path(args.cal_rows_json).open("r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError("--cal-rows-json must be a JSON list")
    artifact = pick_s_max(rows, _parse_grid(args.grid))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
        f.write("\n")
    print("wrote", out, "s_max=", artifact["s_max"])


if __name__ == "__main__":
    main()
