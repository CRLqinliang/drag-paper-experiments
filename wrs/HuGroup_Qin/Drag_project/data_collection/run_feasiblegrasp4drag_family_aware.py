"""
从 data_collection_family_aware.json 读取配置，按块启动子进程多次运行
feasiblegrasp4drag_family_aware.py (pose-domain 采集, 无 motion segment).

每完成一次子进程，解释器进程退出，由 OS 回收该进程的内存；主进程只负责排队
启动下一块，适合长时间大规模采集。

用法:
  python run_feasiblegrasp4drag_family_aware.py --config data_collection_family_aware.json
  python run_feasiblegrasp4drag_family_aware.py --config data_collection_family_aware.json --job 0
  python run_feasiblegrasp4drag_family_aware.py --config data_collection_family_aware.json --dry-run

说明:
  - 同一条 job 内 save_path 相同; 各块通过 append_save 向同一文件顺序追加 pickle batch（无整文件 .temp 拷贝）.
  - pose_id 使用 --pose_id_offset 保证跨块唯一.
  - 每块使用不同 --seed (base_seed + chunk_index * seed_stride), 避免 LHS 设计重复.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_COLLECTION = _DIR / "feasiblegrasp4drag_family_aware.py"

# 当 JSON 无 defaults 或 list-only 时补齐 (与 collection 脚本 argparse default 一致)
_BUILTIN = {
    "iterations_per_process": 2000,
    "seed": 42,
    "seed_stride": 1000003,
    "family_joints": "0,2,4",
    "save_batch": 0,
    "lhs": {
        "x": [-0.65, 0.65],
        "y": [0.1, 1.0],
        "theta": [0.0, 6.283185307179586],
    },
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
    if isinstance(data, list):
        return _merge(_BUILTIN, {}), data
    defaults = _merge(_BUILTIN, data.get("defaults") or {})
    jobs = data.get("jobs")
    if not jobs:
        raise ValueError("config 需为 {defaults, jobs} 或顶层的非空 list[job]")
    return defaults, jobs


def _job_to_argv(job, total_iters, pose_id_offset, seed):
    lhs = job.get("lhs") or {}
    x = lhs.get("x", [-0.45, 0.45])
    y = lhs.get("y", [0.1, 0.6])
    th = lhs.get("theta", [0.0, 6.283185307179586])
    argv = [
        sys.executable,
        str(_COLLECTION),
        "--total_iterations",
        str(int(total_iters)),
        "--pose_id_offset",
        str(int(pose_id_offset)),
        "--seed",
        str(int(seed)),
        "--grasp_data_path",
        str(job["grasp_data_path"]),
        "--save_path",
        str(job["save_path"]),
        "--object_mesh_path",
        str(job["object_mesh_path"]),
        "--lhs_x_min",
        str(float(x[0])),
        "--lhs_x_max",
        str(float(x[1])),
        "--lhs_y_min",
        str(float(y[0])),
        "--lhs_y_max",
        str(float(y[1])),
        "--lhs_theta_min",
        str(float(th[0])),
        "--lhs_theta_max",
        str(float(th[1])),
        "--family_joints",
        str(job["family_joints"]),
        "--save_batch",
        str(int(job["save_batch"])),
    ]
    return argv


def run_one_job(job_merged, dry_run=False):
    total = int(job_merged["total_iterations"])
    per = max(1, int(job_merged["iterations_per_process"]))
    base_seed = int(job_merged["seed"])
    stride = int(job_merged.get("seed_stride", 1000003))
    n_chunks = math.ceil(total / per)
    name = job_merged.get("name", "(no name)")
    print(
        f"[job] {name}  total_iterations={total}  chunk_size={per}  chunks={n_chunks}  save_path={job_merged['save_path']}"
    )
    offset = 0
    for c in range(n_chunks):
        chunk_iters = min(per, total - offset)
        seed = base_seed + c * stride
        argv = _job_to_argv(job_merged, chunk_iters, offset, seed)
        print(f"  chunk {c + 1}/{n_chunks}  iters={chunk_iters}  pose_id_offset={offset}  seed={seed}")
        if dry_run:
            print("    ", " ".join(argv))
        else:
            r = subprocess.run(argv, cwd=str(_DIR))
            if r.returncode != 0:
                print(f"  subprocess failed with code {r.returncode}, stop job.")
                sys.exit(r.returncode)
        offset += chunk_iters
    print(f"  done job {name}")


def main():
    ap = argparse.ArgumentParser(description="分块子进程运行 path D_path 采集")
    ap.add_argument(
        "--config",
        type=str,
        default=str(_DIR / "data_collection_family_aware.json"),
        help="JSON 配置路径 (含 defaults + jobs, 或仅 jobs 数组)",
    )
    ap.add_argument("--job", type=int, default=None, help="只跑 jobs[job] 的下标; 默认跑全部")
    ap.add_argument("--dry-run", action="store_true", help="只打印子进程参数, 不执行")
    args = ap.parse_args()

    if not _COLLECTION.is_file():
        print("missing:", _COLLECTION, file=sys.stderr)
        sys.exit(1)

    defaults, jobs = _load_config(args.config)
    if args.job is not None:
        if not (0 <= args.job < len(jobs)):
            print("job index out of range", file=sys.stderr)
            sys.exit(1)
        jobs = [jobs[args.job]]

    for raw in jobs:
        merged = _merge(defaults, raw)
        for k in ("object_mesh_path", "grasp_data_path", "save_path", "total_iterations"):
            if k not in merged:
                print(f"missing key in job: {k}", file=sys.stderr)
                sys.exit(1)
        run_one_job(merged, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
