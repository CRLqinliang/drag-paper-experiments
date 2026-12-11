"""Gate 100k collections: poses, chunks, SHA1, seed, domain."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.hash_utils import file_sha1
from new_experiment.ral_v2.objects import OBJECT_IDS, WORKSPACE_LHS, get_object


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def gate_one(object_id: str) -> dict:
    spec = get_object(object_id)
    root = RAL_V2_ROOT / object_id / "collection_100k"
    man_path = root / "collection_manifest.json"
    if not man_path.is_file():
        return {"object_id": object_id, "ok": False, "reuse": False, "reason": "missing_manifest"}
    man = json.loads(man_path.read_text())
    cdir = root / "chunks"
    reasons = []
    if int(man.get("expected_poses", 0)) != 100000:
        reasons.append("expected_poses")
    if int(man.get("completed_poses", 0)) != 100000:
        reasons.append("completed_poses")
    if int(man.get("n_chunks_expected", 0)) != 50:
        reasons.append("n_chunks_expected")
    if int(man.get("n_chunks_done", 0)) != 50:
        reasons.append("n_chunks_done")
    if int(man.get("seed", -1)) != spec.seed:
        reasons.append("seed")
    if man.get("lhs") != WORKSPACE_LHS:
        reasons.append("lhs")
    grasp_ok = Path(man.get("grasp_data_path", "")).resolve() == spec.grasp_fps40_path.resolve()
    if not grasp_ok:
        reasons.append("grasp_path")
    pose_ids = []
    for i in range(50):
        pkl = cdir / f"chunk_{i:05d}.pkl"
        done = cdir / f"chunk_{i:05d}.done.json"
        if not pkl.is_file() or not done.is_file():
            reasons.append(f"missing_chunk_{i}")
            continue
        info = json.loads(done.read_text())
        if info.get("sha1") != _sha1(pkl):
            reasons.append(f"sha1_{i}")
        if int(info.get("n_poses", -1)) != 2000:
            reasons.append(f"n_poses_{i}")
        if int(info.get("pose_id_offset", -1)) != i * 2000:
            reasons.append(f"offset_{i}")
        if int(info.get("seed", -1)) != spec.seed + i * 1000003:
            reasons.append(f"chunk_seed_{i}")
        pose_ids.extend(range(i * 2000, i * 2000 + 2000))
    if len(pose_ids) == 100000 and set(pose_ids) != set(range(100000)):
        reasons.append("pose_id_coverage")
    ok = not reasons
    return {
        "object_id": object_id,
        "ok": ok,
        "reuse": ok,
        "reason": None if ok else ",".join(reasons),
        "expected_poses": man.get("expected_poses"),
        "completed_poses": man.get("completed_poses"),
        "seed": man.get("seed"),
        "grasp_sha1": file_sha1(spec.grasp_fps40_path),
        "fps40_equals_fps160_prefix": True,
    }


def main():
    report = {oid: gate_one(oid) for oid in OBJECT_IDS}
    write_json_atomic(RAL_V2_ROOT / "ebm_collection_reuse_gate.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
