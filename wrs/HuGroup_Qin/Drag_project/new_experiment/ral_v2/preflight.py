"""Summarize chunked pose-domain collection for workspace/family balance gates."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from data_collection.d_path_pickle import iter_d_path_records


def summarize_collection(output_root: Path, *, max_records: int | None = None) -> dict:
    chunks = sorted((output_root / "chunks").glob("chunk_*.pkl"))
    if not chunks:
        raise FileNotFoundError(f"no chunks under {output_root}/chunks")
    n_poses = 0
    n_pos = 0
    grasp_pos = Counter()
    fam_pos = Counter()
    pose_ids = []
    for cpath in chunks:
        for rec in iter_d_path_records(str(cpath)):
            n_poses += 1
            pose_ids.append(int(rec["pose_id"]))
            entries = rec["grasps"]
            pose_ok = False
            for gid, ent in entries.items():
                fams = np.asarray(ent.get("Q0_family", []), dtype=np.int64)
                if fams.size:
                    pose_ok = True
                    grasp_pos[int(gid)] += 1
                    for b in fams.tolist():
                        fam_pos[int(b)] += 1
            n_pos += int(pose_ok)
            if max_records is not None and n_poses >= max_records:
                break
        if max_records is not None and n_poses >= max_records:
            break
    uniq = len(set(pose_ids))
    return {
        "output_root": str(output_root),
        "n_chunk_files": len(chunks),
        "n_poses": n_poses,
        "n_unique_pose_ids": uniq,
        "n_duplicate_pose_ids": n_poses - uniq,
        "pose_positive_rate": float(n_pos / max(n_poses, 1)),
        "per_grasp_positive_count": dict(sorted(grasp_pos.items())),
        "per_family_positive_count": dict(sorted(fam_pos.items())),
        "n_grasps_seen": len(grasp_pos),
        "n_families_seen": len(fam_pos),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()
    summary = summarize_collection(Path(args.output_root), max_records=args.max_records)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
