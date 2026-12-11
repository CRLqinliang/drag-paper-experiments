"""Chunked pose-domain collection with resume-safe per-chunk files.

Each chunk writes:
  {output_root}/chunks/chunk_{i:05d}.pkl
  {output_root}/chunks/chunk_{i:05d}.done.json

Never appends to a shared pickle. --resume skips completed hash-valid chunks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_COLLECTION = _DIR / "feasiblegrasp4drag_family_aware.py"

_BUILTIN = {
    "iterations_per_process": 1000,
    "seed": 42,
    "seed_stride": 1000003,
    "family_joints": "0,2,4",
    "save_batch": 0,
    "lhs": {"x": [-0.7, 0.7], "y": [0.1, 1.0], "theta": [0.0, 6.283185307179586]},
}


def _merge(base, override):
    out = dict(base)
    for k, v in override.items():
        if k == "lhs" and isinstance(v, dict) and isinstance(out.get("lhs"), dict):
            lhs = dict(out["lhs"])
            lhs.update(v)
            out["lhs"] = lhs
        else:
            out[k] = v
    return out


def _load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    defaults = _merge(_BUILTIN, data.get("defaults") or {})
    jobs = data.get("jobs")
    if not jobs:
        raise ValueError("config needs defaults+jobs")
    return defaults, jobs


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _chunk_paths(output_root: Path, chunk_idx: int):
    cdir = output_root / "chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    stem = f"chunk_{chunk_idx:05d}"
    return cdir / f"{stem}.pkl", cdir / f"{stem}.done.json", cdir / f"{stem}.pkl.tmp"


def _job_argv(job, total_iters, pose_id_offset, seed, save_path):
    lhs = job.get("lhs") or {}
    x = lhs.get("x", [-0.7, 0.7])
    y = lhs.get("y", [0.1, 1.0])
    th = lhs.get("theta", [0.0, 6.283185307179586])
    return [
        sys.executable, str(_COLLECTION),
        "--total_iterations", str(int(total_iters)),
        "--pose_id_offset", str(int(pose_id_offset)),
        "--seed", str(int(seed)),
        "--grasp_data_path", str(job["grasp_data_path"]),
        "--save_path", str(save_path),
        "--object_mesh_path", str(job["object_mesh_path"]),
        "--lhs_x_min", str(float(x[0])), "--lhs_x_max", str(float(x[1])),
        "--lhs_y_min", str(float(y[0])), "--lhs_y_max", str(float(y[1])),
        "--lhs_theta_min", str(float(th[0])), "--lhs_theta_max", str(float(th[1])),
        "--family_joints", str(job["family_joints"]),
        "--save_batch", str(int(job.get("save_batch", 0))),
        "--gravity_ray_mode", str(job.get("gravity_ray_mode", "com_to_normal")),
        "--max_grasps", str(int(job.get("max_grasps", 0))),
    ]


def _write_manifest(output_root: Path, job: dict, chunks_meta: list):
    expected = int(job["total_iterations"])
    completed = sum(int(c["n_poses"]) for c in chunks_meta if c.get("status") == "done")
    manifest = {
        "schema": "pose_domain_chunked_v1",
        "object_id": job.get("object_id"),
        "grasp_data_path": job["grasp_data_path"],
        "object_mesh_path": job["object_mesh_path"],
        "output_root": str(output_root),
        "expected_poses": expected,
        "completed_poses": completed,
        "n_chunks_expected": len(chunks_meta),
        "n_chunks_done": sum(1 for c in chunks_meta if c.get("status") == "done"),
        "chunks": chunks_meta,
        "lhs": job.get("lhs"),
        "seed": job.get("seed"),
        "gravity_ray_mode": job.get("gravity_ray_mode", "com_to_normal"),
        "max_grasps": int(job.get("max_grasps", 0)),
    }
    path = output_root / "collection_manifest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return path


def run_one_job(job, *, resume=True, force_chunks=None, dry_run=False):
    total = int(job["total_iterations"])
    per = max(1, int(job["iterations_per_process"]))
    base_seed = int(job["seed"])
    stride = int(job.get("seed_stride", 1000003))
    n_chunks = math.ceil(total / per)
    output_root = Path(job["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    force = set(force_chunks or [])
    name = job.get("name", job.get("object_id", "job"))
    print(f"[job] {name} total={total} chunk={per} n_chunks={n_chunks} root={output_root}")

    chunks_meta = []
    offset = 0
    for c in range(n_chunks):
        chunk_iters = min(per, total - offset)
        seed = base_seed + c * stride
        pkl, done, tmp = _chunk_paths(output_root, c)
        meta = {
            "chunk_idx": c,
            "pose_id_offset": offset,
            "n_poses": chunk_iters,
            "seed": seed,
            "pkl": str(pkl),
            "done": str(done),
        }
        skip = False
        if resume and c not in force and done.is_file() and pkl.is_file():
            info = json.loads(done.read_text(encoding="utf-8"))
            if info.get("sha1") == _file_sha1(pkl) and int(info.get("n_poses", -1)) == chunk_iters:
                meta.update({"status": "done", "sha1": info["sha1"], "resumed": True})
                skip = True
                print(f"  chunk {c+1}/{n_chunks} resume-skip")
        if not skip:
            if dry_run:
                print(f"  chunk {c+1}/{n_chunks} would run seed={seed} offset={offset}")
                meta["status"] = "dry_run"
            else:
                if tmp.exists():
                    tmp.unlink()
                if pkl.exists() and c in force:
                    pkl.unlink()
                if done.exists() and c in force:
                    done.unlink()
                argv = _job_argv(job, chunk_iters, offset, seed, tmp)
                print(f"  chunk {c+1}/{n_chunks} iters={chunk_iters} offset={offset} seed={seed}")
                t0 = time.time()
                hb = output_root / "heartbeat.json"
                hb.write_text(json.dumps({"chunk": c, "t": time.time()}) + "\n")
                last_rc = 1
                for attempt in range(3):
                    if tmp.exists():
                        tmp.unlink()
                    from new_experiment.ral_v2.watchdog import run_watched
                    last_rc = run_watched(
                        argv,
                        rss_limit_mb=float(job.get("rss_mb", 20000)),
                        mem_floor_mb=float(job.get("mem_floor_mb", 4000)),
                        gpu_limit_mb=0.0,
                        timeout_s=float(job.get("chunk_timeout_s", 3600)),
                        heartbeat=hb,
                        heartbeat_max_age_s=900,
                        cwd=_DIR,
                    )
                    if last_rc == 0 and tmp.is_file():
                        break
                    if tmp.exists():
                        tmp.unlink()
                    print(f"  chunk {c} retry {attempt} rc={last_rc}", flush=True)
                if last_rc != 0:
                    raise RuntimeError(f"chunk {c} failed code={last_rc}")
                if not tmp.is_file():
                    raise RuntimeError(f"chunk {c} missing temp output {tmp}")
                os.replace(tmp, pkl)
                sha1 = _file_sha1(pkl)
                done_payload = {
                    "chunk_idx": c,
                    "n_poses": chunk_iters,
                    "pose_id_offset": offset,
                    "seed": seed,
                    "sha1": sha1,
                    "seconds": time.time() - t0,
                }
                with done.open("w", encoding="utf-8") as f:
                    json.dump(done_payload, f, indent=2, sort_keys=True)
                    f.write("\n")
                meta.update({"status": "done", "sha1": sha1, "resumed": False})
        chunks_meta.append(meta)
        offset += chunk_iters

    man = _write_manifest(output_root, job, chunks_meta)
    print(f"  manifest {man}")
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--job", type=int, default=None)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--force", type=str, default="", help="comma chunk indices to overwrite")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    defaults, jobs = _load_config(args.config)
    resume = False if args.no_resume else True
    force = [int(x) for x in args.force.split(",") if x.strip() != ""]
    indices = [args.job] if args.job is not None else list(range(len(jobs)))
    for i in indices:
        job = _merge(defaults, jobs[i])
        if "output_root" not in job:
            raise ValueError(f"job[{i}] missing output_root")
        run_one_job(job, resume=resume, force_chunks=force, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
