"""Reselect E03/E04 soft (and existing hard) outputs by lexmin(C*, J_shgdp)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from new_experiment.paths import DRAG_PROJECT_ROOT
from new_experiment.ral_v2.refinement_run import _curve_vs_b, _curve_vs_h, _select_j_shgdp

RAL_V2 = DRAG_PROJECT_ROOT / "ral_v2"
HARD = {"cma_hard", "cma_hard_lex"}


def _apply(blob: dict) -> dict | None:
    verified = list(blob.get("verified") or [])
    if not verified:
        return None
    c0 = float(blob.get("c_star0", verified[0].get("c_star", float("inf"))))
    j0 = float(blob.get("j0", verified[0].get("j_shgdp", float("inf"))))
    if any("shortlist" in c for c in verified[1:]):
        select_pool = [verified[0]] + [c for c in verified[1:] if c.get("shortlist")]
    else:
        select_pool = verified
    sel = _select_j_shgdp(select_pool)
    n_cand = max(0, len(verified) - 1)
    blob["curve_b"] = _curve_vs_b(select_pool, c0, j0)
    blob["curve_h"] = _curve_vs_h(lambda h: verified[: 1 + min(int(h), n_cand)], c0, j0)
    blob["selected_id"] = None if sel is None else sel["candidate_id"]
    blob["lexmin"] = True
    return sel


def rescore_dir(results: Path, *, skip_hard: bool) -> dict:
    trials = results / "trials.jsonl"
    rows = [json.loads(l) for l in trials.read_text().splitlines() if l.strip()]
    n = n_flip = 0
    out_rows = []
    for r in rows:
        if skip_hard and r.get("method") in HARD:
            out_rows.append(r)
            continue
        rel = r.get("candidate_json")
        if not rel:
            out_rows.append(r)
            continue
        path = results / rel
        if not path.is_file():
            out_rows.append(r)
            continue
        blob = json.loads(path.read_text())
        old = r.get("selected_id")
        sel = _apply(blob)
        path.write_text(json.dumps(blob, indent=2, sort_keys=True) + "\n")
        n += 1
        if sel is None:
            r["selected_id"] = None
            r["final_hard_pass"] = False
            r["final_c_star"] = float("inf")
            r["final_j_shgdp"] = float("inf")
            r["zero_release"] = False
            r["failure_reason"] = "no_hard_pass"
        else:
            r["selected_id"] = sel["candidate_id"]
            r["final_c_star"] = float(sel["c_star"])
            r["final_j_shgdp"] = float(sel["j_shgdp"])
            r["final_hard_pass"] = True
            r["zero_release"] = float(sel["c_star"]) == 0.0
            r["failure_reason"] = None
        if old != r.get("selected_id"):
            n_flip += 1
        out_rows.append(r)
    bak = trials.with_suffix(".jsonl.bak_pre_lexmin")
    if not bak.is_file():
        bak.write_bytes(trials.read_bytes())
    trials.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in out_rows))
    return {"dir": str(results), "rescored": n, "flipped": n_flip, "rows": len(out_rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="+", default=["bottle", "bunny", "big_screwer"])
    ap.add_argument("--skip-hard", action="store_true", default=True)
    args = ap.parse_args()
    for oid in args.objects:
        for tag in ("RAL_E03_matched_v3", "RAL_E04_scalar"):
            d = RAL_V2 / oid / "results" / tag
            if not (d / "trials.jsonl").is_file():
                print("skip", d)
                continue
            print(json.dumps(rescore_dir(d, skip_hard=args.skip_hard), sort_keys=True))


if __name__ == "__main__":
    main()
