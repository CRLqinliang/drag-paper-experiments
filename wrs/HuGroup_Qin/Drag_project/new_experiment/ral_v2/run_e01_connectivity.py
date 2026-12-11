"""RAL-E01 connectivity / hard-score from annotated straight bank."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2 import PROTOCOL_VERSION
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.straight_bank import natural_cstar_bucket

ensure_pythonpath()

RAL_E01_COLUMNS = (
    "endpoint_id", "K", "endpoint_valid", "c_star", "j_shgdp", "hard_pass",
    "n_rg_star", "n_sw_star", "natural_cstar_bucket", "straight_length",
    "n_waypoints", "runtime_s", "masks_present", "status",
)


def run_e01(object_id: str, bank_dir: Path | None, out_dir: Path) -> Path:
    manifest = load_grasp_manifest(object_id)
    endpoints = []
    if bank_dir is not None and (bank_dir / "endpoints.json").is_file():
        endpoints = json.loads((bank_dir / "endpoints.json").read_text(encoding="utf-8"))

    rows = []
    for ep in endpoints:
        eid = ep["endpoint_id"]
        npz = bank_dir / f"{eid}.npz" if bank_dir else None
        has_masks = False
        if npz is not None and npz.is_file():
            data = np.load(npz)
            has_masks = "valid" in data and "drag_valid" in data
        if not has_masks:
            rows.append({
                "endpoint_id": eid, "K": None, "endpoint_valid": None, "c_star": None,
                "j_shgdp": None, "hard_pass": None, "n_rg_star": None, "n_sw_star": None,
                "natural_cstar_bucket": None, "straight_length": ep.get("straight_length"),
                "n_waypoints": ep.get("n_waypoints"), "runtime_s": None,
                "masks_present": False, "status": "pending_masks",
            })
            continue
        subset_scores = ep.get("subset_scores") or {}
        for subset in ("G10", "G20", "G40"):
            sc = subset_scores.get(subset) or {}
            c = sc.get("c_star", float(ep.get("c_star", "nan")))
            ev = bool(ep.get("endpoint_valid", False))
            rows.append({
                "endpoint_id": eid,
                "K": int(subset[1:]),
                "endpoint_valid": ev,
                "c_star": c,
                "j_shgdp": sc.get("j_shgdp", ep.get("j_shgdp")),
                "hard_pass": sc.get("hard_pass", ep.get("hard_pass")),
                "n_rg_star": sc.get("n_rg_star"),
                "n_sw_star": sc.get("n_sw_star"),
                "natural_cstar_bucket": natural_cstar_bucket(float(c) if c is not None else float("nan"), ev),
                "straight_length": ep.get("straight_length"),
                "n_waypoints": ep.get("n_waypoints"),
                "runtime_s": ep.get("runtime_s"),
                "masks_present": True,
                "status": "ok",
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    dist_path = bank_dir / "natural_cstar_distribution.json" if bank_dir else None
    natural = json.loads(dist_path.read_text()) if dist_path and dist_path.is_file() else None
    payload = {
        "experiment_id": "RAL_E01",
        "protocol_version": PROTOCOL_VERSION,
        "object_id": object_id,
        "master_grasp_hash": manifest["master_grasp_hash"],
        "bank_dir": str(bank_dir) if bank_dir else None,
        "columns": list(RAL_E01_COLUMNS),
        "natural_distribution": natural,
        "status": "ok" if rows and all(r["status"] == "ok" for r in rows) else "pending",
        "n_rows": len(rows),
        "rows": rows,
    }
    out_path = out_dir / "e01_results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="RAL-E01 connectivity")
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--bank-dir", default="")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    bank = Path(args.bank_dir) if args.bank_dir else RAL_V2_ROOT / args.object_id / "smoke_bank"
    out = Path(args.out_dir) if args.out_dir else RAL_V2_ROOT / args.object_id / "results" / "RAL_E01"
    path = run_e01(args.object_id, bank if bank.is_dir() else None, out)
    print("wrote", path)


if __name__ == "__main__":
    main()
