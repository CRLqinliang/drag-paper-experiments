"""Offline Lambda sweep on fixed hard-valid candidate pools (no new IK).

For each task pool of mixed-C* hard-pass trajectories with cached masks,
compute log W_{r,s} once and rescore J_shgdp(Lambda) analytically.
Reports selected C* distribution, improved/unchanged/worsened vs input,
agreement with Lambda=0.25 and lexmin, and optional W_k.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from new_experiment.core.hgdp_spectrum import collapse_k, log_w_by_rs, s_h_from_log_w
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.transition_prior import layer_probabilities, num_release_layers, prior_lambdas
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest

ensure_pythonpath()

LAMBDAS = (0.005, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 5.0, 10.0)


def _finite(x) -> bool:
    return x is not None and math.isfinite(float(x))


def _load_mask(path: Path) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    z = np.load(path, allow_pickle=False)
    valid = torch.as_tensor(z["valid"], dtype=torch.bool)
    drag = torch.as_tensor(z["drag_valid"], dtype=torch.bool)
    c_star = float(z["c_star"]) if "c_star" in z.files else float("inf")
    j = float(z["j_shgdp"]) if "j_shgdp" in z.files else float("inf")
    return valid, drag, c_star, j


def _mode_index(object_id: str, grasp_subset: str = "G20") -> ModeIndex:
    manifest = load_grasp_manifest(object_id)
    subset = list(manifest[f"{grasp_subset}_indices"])
    return ModeIndex(num_grasps=len(subset), num_families=8)


def _j_from_log_w(log_w: np.ndarray, lam: float, mode_index: ModeIndex, m_layers: int) -> float:
    lam_rg, lam_sw = prior_lambdas(float(lam))
    prior = layer_probabilities(lam_rg, lam_sw, mode_index, m_layers)
    sc = s_h_from_log_w(log_w, prior, num_modes=int(mode_index.num_modes))
    if not math.isfinite(sc.log_s_h):
        return float("inf")
    return float(-sc.log_s_h)


def _pick_min_j(cands: list[dict], j_key: str) -> dict | None:
    ok = [c for c in cands if c.get("hard_pass") and _finite(c.get(j_key))]
    if not ok:
        return None
    return min(ok, key=lambda c: (float(c[j_key]), str(c["candidate_id"])))


def _pick_lex(cands: list[dict], j_key: str) -> dict | None:
    ok = [c for c in cands if c.get("hard_pass") and _finite(c.get("c_star")) and _finite(c.get(j_key))]
    if not ok:
        return None
    return min(ok, key=lambda c: (float(c["c_star"]), float(c[j_key]), str(c["candidate_id"])))


def _cstar_change(c0: float, c1: float) -> str:
    if not _finite(c1):
        return "fail"
    if c1 < c0:
        return "improved"
    if c1 == c0:
        return "unchanged"
    return "worsened"


def load_pool_tasks(pool_dir: Path) -> list[dict]:
    tasks_path = pool_dir / "tasks.json"
    blob = json.loads(tasks_path.read_text())
    tasks = blob["tasks"] if isinstance(blob, dict) and "tasks" in blob else blob
    return list(tasks)


def rescore_pool(
    object_id: str,
    pool_dir: Path,
    *,
    lambdas: tuple[float, ...] = LAMBDAS,
    grasp_subset: str = "G20",
    max_tasks: int | None = None,
    max_r: int = 8,
    max_s: int = 8,
    split_filter: str | None = None,
) -> dict:
    mode_index = _mode_index(object_id, grasp_subset)
    tasks = load_pool_tasks(pool_dir)
    if split_filter:
        tasks = [t for t in tasks if str(t.get("split", "")).find(split_filter) >= 0]
    if max_tasks is not None:
        tasks = tasks[: int(max_tasks)]

    per_task = []
    for task in tasks:
        cands_meta = list(task.get("candidates") or [])
        if not cands_meta:
            continue
        scored = []
        input_c = None
        input_id = None
        for i, cm in enumerate(cands_meta):
            cid = str(cm.get("candidate_id") or f"c{i}")
            curve_dir = pool_dir / "curve_masks"
            bank_dir = pool_dir.parent / "straight_bank"
            mask_path = None
            if cm.get("mask_npz"):
                p = Path(str(cm["mask_npz"]))
                if p.is_file():
                    mask_path = p
            if mask_path is None and task.get("mask_npz") and str(cm.get("traj_type")) in (
                "straight", "input", "tau0",
            ):
                p = Path(str(task["mask_npz"]))
                if p.is_file():
                    mask_path = p
            for cand in (
                curve_dir / f"{cid}.npz",
                *sorted(curve_dir.glob(f"{cid}_*.npz")),
            ):
                if mask_path is not None:
                    break
                if cand.is_file():
                    mask_path = cand
                    break
            if mask_path is None and str(cm.get("traj_type")) in ("straight", "input", "tau0"):
                eid = str(task.get("endpoint_id") or task.get("task_id") or "")
                bank_mask = bank_dir / f"{eid}.npz"
                if bank_mask.is_file():
                    mask_path = bank_mask
            if mask_path is None:
                # e08 live masks often use {endpoint}_c{k}.npz
                eid = str(task.get("endpoint_id") or "")
                suffix = cid.split("_")[-1] if "_" in cid else ""
                alt = curve_dir / f"{eid}_{suffix}.npz"
                if alt.is_file():
                    mask_path = alt
            if mask_path is None:
                continue
            valid, drag, c_star, j_stored = _load_mask(mask_path)
            if not bool(valid.any()) or not _finite(c_star):
                continue
            # Masks may be G40 even if CLI default is G20; rebuild mode index if needed.
            n_modes = int(valid.shape[1])
            if n_modes != int(mode_index.num_modes):
                n_g = n_modes // 8
                mode_index = ModeIndex(num_grasps=n_g, num_families=8)
            m_layers = num_release_layers(int(valid.shape[0]))
            log_w = log_w_by_rs(valid, drag, mode_index, max_r=max_r, max_s=max_s)
            entry = {
                "candidate_id": cid,
                "hard_pass": True,
                "c_star": float(c_star),
                "j_stored": float(j_stored),
                "log_w": log_w,
                "m_layers": int(m_layers),
                "W_k": [float(math.exp(v)) if math.isfinite(v) else 0.0 for v in collapse_k(log_w)],
            }
            for lam in lambdas:
                entry[f"j_lam_{lam:g}"] = _j_from_log_w(log_w, lam, mode_index, m_layers)
            scored.append(entry)
            if i == 0 or cm.get("is_input") or cm.get("traj_type") in ("straight", "input", "tau0"):
                if input_c is None:
                    input_c = float(c_star)
                    input_id = cid
        if len(scored) < 2 or input_c is None:
            # fallback: treat first as input
            if not scored:
                continue
            input_c = float(scored[0]["c_star"])
            input_id = scored[0]["candidate_id"]

        row = {
            "task_id": str(task.get("task_id") or task.get("endpoint_id")),
            "split": task.get("split"),
            "input_id": input_id,
            "input_c_star": float(input_c),
            "n_cands": len(scored),
            "selections": {},
        }
        lex = _pick_lex(scored, "j_lam_0.25")
        row["lexmin"] = None if lex is None else {
            "candidate_id": lex["candidate_id"],
            "c_star": float(lex["c_star"]),
            "j": float(lex["j_lam_0.25"]),
        }
        for lam in lambdas:
            key = f"j_lam_{lam:g}"
            sel = _pick_min_j(scored, key)
            if sel is None:
                continue
            ch = _cstar_change(float(input_c), float(sel["c_star"]))
            has_zero = any(float(c["c_star"]) == 0.0 for c in scored)
            missed_zero = bool(has_zero and float(sel["c_star"]) > 0.0)
            row["selections"][f"{lam:g}"] = {
                "candidate_id": sel["candidate_id"],
                "c_star": float(sel["c_star"]),
                "j": float(sel[key]),
                "change": ch,
                "missed_zero_release": missed_zero,
                "W_at_cstar": float(sel["W_k"][int(sel["c_star"])]) if int(sel["c_star"]) < len(sel["W_k"]) else None,
            }
        ref025 = row["selections"].get("0.25")
        for sel_row in row["selections"].values():
            sel_row["agree_lambda_0.25"] = bool(
                ref025 is not None and sel_row["candidate_id"] == ref025["candidate_id"]
            )
            sel_row["agree_lexmin"] = bool(
                row["lexmin"] is not None and sel_row["candidate_id"] == row["lexmin"]["candidate_id"]
            )
        per_task.append(row)

    summary = {"object_id": object_id, "pool": str(pool_dir), "n_tasks": len(per_task), "lambdas": list(lambdas), "by_lambda": {}}
    for lam in lambdas:
        key = f"{lam:g}"
        sels = [t["selections"][key] for t in per_task if key in t["selections"]]
        if not sels:
            continue
        cdist = Counter(float(s["c_star"]) for s in sels)
        changes = Counter(s["change"] for s in sels)
        summary["by_lambda"][key] = {
            "n": len(sels),
            "mean_c_star": float(np.mean([s["c_star"] for s in sels])),
            "R0": float(np.mean([1.0 if s["c_star"] == 0.0 else 0.0 for s in sels])),
            "c_star_hist": {str(k): int(v) for k, v in sorted(cdist.items())},
            "improved": changes.get("improved", 0) / len(sels),
            "unchanged": changes.get("unchanged", 0) / len(sels),
            "worsened": changes.get("worsened", 0) / len(sels),
            "agree_lambda_0.25": float(np.mean([1.0 if s["agree_lambda_0.25"] else 0.0 for s in sels])),
            "agree_lexmin": float(np.mean([1.0 if s["agree_lexmin"] else 0.0 for s in sels])),
            "missed_zero_rate": float(np.mean([1.0 if s["missed_zero_release"] else 0.0 for s in sels])),
        }
    return {"summary": summary, "tasks": per_task}


def rescore_refinement_verified(
    object_id: str,
    results_dir: Path,
    *,
    lambdas: tuple[float, ...] = LAMBDAS,
    split: str = "refinement_calibration",
    methods: tuple[str, ...] = ("cma_j_esdp",),
) -> dict:
    """Risk check on already-verified shortlists (fixed Lambda scores only for 0.25).

    Without masks we cannot change Lambda; this path reports C* risk under
    argmin J_shgdp at the stored Lambda=0.25 and agreement with lexmin.
    """
    rows = [json.loads(l) for l in (results_dir / "trials.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("split") == split and r.get("method") in methods]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)

    per_task = []
    for tid, trials in by_task.items():
        # use first seed's verified pool + input
        r0 = trials[0]
        blob = json.loads((results_dir / r0["candidate_json"]).read_text())
        verified = list(blob.get("verified") or [])
        c0 = float(r0["initial_c_star"])
        for lam in lambdas:
            # only stored j is valid; mark other lambdas unavailable
            if abs(float(lam) - 0.25) > 1e-12:
                continue
            for c in verified:
                c["j_lam_0.25"] = float(c["j_shgdp"])
            sel = _pick_min_j(verified, "j_lam_0.25")
            lex = _pick_lex(verified, "j_lam_0.25")
            if sel is None:
                continue
            per_task.append({
                "task_id": tid,
                "input_c_star": c0,
                "selected_c_star": float(sel["c_star"]),
                "change": _cstar_change(c0, float(sel["c_star"])),
                "agree_lexmin": bool(lex is not None and lex["candidate_id"] == sel["candidate_id"]),
                "missed_zero": bool(
                    any(bool(c.get("hard_pass")) and float(c.get("c_star", math.inf)) == 0.0 for c in verified)
                    and float(sel["c_star"]) > 0.0
                ),
                "R0": float(sel["c_star"]) == 0.0,
            })
    n = len(per_task)
    summary = {
        "object_id": object_id,
        "source": str(results_dir),
        "split": split,
        "n_tasks": n,
        "lambda": 0.25,
        "mean_c_star": float(np.mean([t["selected_c_star"] for t in per_task])) if n else None,
        "R0": float(np.mean([1.0 if t["R0"] else 0.0 for t in per_task])) if n else None,
        "improved": float(np.mean([1.0 if t["change"] == "improved" else 0.0 for t in per_task])) if n else None,
        "unchanged": float(np.mean([1.0 if t["change"] == "unchanged" else 0.0 for t in per_task])) if n else None,
        "worsened": float(np.mean([1.0 if t["change"] == "worsened" else 0.0 for t in per_task])) if n else None,
        "agree_lexmin": float(np.mean([1.0 if t["agree_lexmin"] else 0.0 for t in per_task])) if n else None,
        "missed_zero_rate": float(np.mean([1.0 if t["missed_zero"] else 0.0 for t in per_task])) if n else None,
    }
    return {"summary": summary, "tasks": per_task}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="bottle")
    ap.add_argument("--pool", default="", help="e08-style pool with curve_masks")
    ap.add_argument("--refinement-results", default="", help="RAL_E03 results for Lambda=0.25 risk check")
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--grasp-subset", default="G10")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {"object_id": args.object_id}
    if args.pool:
        pool = Path(args.pool)
        split_filter = "cal" if args.split == "calibration" else ("test" if args.split == "test" else None)
        payload["pool_rescore"] = rescore_pool(
            args.object_id, pool,
            grasp_subset=args.grasp_subset,
            max_tasks=args.max_tasks,
            split_filter=split_filter,
        )
    if args.refinement_results:
        rd = Path(args.refinement_results)
        split = "refinement_calibration" if args.split == "calibration" else "refinement_test"
        payload["refinement_risk"] = rescore_refinement_verified(
            args.object_id, rd, split=split,
        )
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("wrote", out)
    if "refinement_risk" in payload:
        print("risk", json.dumps(payload["refinement_risk"]["summary"], indent=2))
    if "pool_rescore" in payload:
        print("pool", json.dumps(payload["pool_rescore"]["summary"]["by_lambda"], indent=2))


if __name__ == "__main__":
    main()
