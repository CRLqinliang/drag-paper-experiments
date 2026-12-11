"""Export witness-hidden optimizer bank from the audit pool."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from new_experiment.ral_v2.atomic_io import write_json_atomic, write_npz_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.paired_schema import (
    AUDIT_DIRNAME,
    STRAIGHT_BANK_DIRNAME,
    assert_no_witness_npz,
    strip_witness,
)


def export_bank(object_id: str, audit_dir: Path, out_dir: Path) -> Path:
    rows = [json.loads(l) for l in (audit_dir / "tasks.jsonl").read_text().splitlines() if l.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    hidden = []
    for r in rows:
        blob = dict(np.load(audit_dir / r["npz"]))
        write_npz_atomic(
            out_dir / f"{r['task_id']}.npz",
            se2=np.asarray(blob["straight_se2"]),
            pos0=np.asarray(blob["pos0"]),
            rot0=np.asarray(blob["rot0"]),
            start=np.asarray(blob["start"]),
            goal=np.asarray(blob["goal"]),
        )
        chk = np.load(out_dir / f"{r['task_id']}.npz")
        assert_no_witness_npz(chk.files)
        hidden.append(strip_witness(r))
    (out_dir / "tasks.jsonl").write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in hidden))
    write_json_atomic(out_dir / "endpoints.json", hidden)
    write_json_atomic(out_dir / "export_manifest.json", {
        "object_id": object_id,
        "n": len(hidden),
        "witness_hidden": True,
    })
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    args = ap.parse_args()
    audit = RAL_V2_ROOT / args.object_id / AUDIT_DIRNAME
    out = RAL_V2_ROOT / args.object_id / STRAIGHT_BANK_DIRNAME
    print("wrote", export_bank(args.object_id, audit, out))


if __name__ == "__main__":
    main()
