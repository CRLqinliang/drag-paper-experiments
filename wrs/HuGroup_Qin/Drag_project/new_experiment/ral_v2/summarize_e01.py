"""Aggregate RAL-E01 connectivity tables from e01_results.json."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

ensure_pythonpath()


def _finite(x) -> bool:
    return x is not None and math.isfinite(float(x))


def summarize_object(object_id: str) -> dict:
    path = RAL_V2_ROOT / object_id / "results" / "RAL_E01" / "e01_results.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in payload.get("rows", []) if r.get("status") == "ok"]
    by_k: dict[int, list] = defaultdict(list)
    for r in rows:
        by_k[int(r["K"])].append(r)

    tables = {}
    for k, rs in sorted(by_k.items()):
        buckets = Counter(r["natural_cstar_bucket"] for r in rs)
        n = len(rs)
        cvals = [float(r["c_star"]) for r in rs if _finite(r.get("c_star"))]
        jvals = [float(r["j_shgdp"]) for r in rs if _finite(r.get("j_shgdp"))]
        rt = [float(r["runtime_s"]) for r in rs if r.get("runtime_s") is not None]
        tables[f"G{k}"] = {
            "n": n,
            "buckets": dict(buckets),
            "bucket_rate": {b: buckets[b] / n for b in buckets},
            "mean_c_star_finite": float(sum(cvals) / len(cvals)) if cvals else None,
            "mean_j_shgdp_finite": float(sum(jvals) / len(jvals)) if jvals else None,
            "mean_runtime_s": float(sum(rt) / len(rt)) if rt else None,
            "hard_pass_rate": float(sum(1 for r in rs if r.get("hard_pass")) / n) if n else 0.0,
        }
    out = {
        "object_id": object_id,
        "status": payload.get("status"),
        "n_rows": len(rows),
        "by_subset": tables,
        "natural_distribution": payload.get("natural_distribution"),
    }
    out_path = path.parent / "e01_summary.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", action="append", default=[])
    args = ap.parse_args()
    oids = args.object_id or ["bottle", "bunny", "big_screwer"]
    macro = {}
    for oid in oids:
        s = summarize_object(oid)
        macro[oid] = s["by_subset"]
        print(oid, json.dumps(s["by_subset"], indent=2))
    (RAL_V2_ROOT / "e01_macro_summary.json").write_text(
        json.dumps(macro, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
