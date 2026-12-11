"""G10 J_shgdp downstream on the frozen e08_g10gate_pool_v1 tasks."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from new_experiment.paths import DRAG_PROJECT_ROOT, NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.campaign import (
    CAMPAIGN,
    downstream_dir,
    write_job_done,
)
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.rescore_e08_g10gate_pool import rescore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--max-new-tasks", type=int, default=1)
    ap.add_argument("--campaign", default=CAMPAIGN)
    ap.add_argument("--lin-distance", type=float, default=0.07)
    ap.add_argument("--with-home", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--skeleton-budget", type=int, default=0)
    ap.add_argument("--scan-cap", type=int, default=256)
    ap.add_argument("--evaluation-objective", default="quality")
    args = ap.parse_args()
    spec = get_object(args.object_id)
    pool = rescore(args.object_id, args.campaign)
    out = downstream_dir(args.object_id, args.campaign)
    if args.tag:
        out = out.with_name(f"{out.name}_{args.tag}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{args.object_id}.yaml"
    rc = subprocess.run([
        sys.executable, "-m", "new_experiment.experiments.e08_downstream_robot.run_fixed_m",
        "--config", str(cfg),
        "--pool", str(pool),
        "--output", str(out),
        "--object-id", args.object_id,
        "--seed", str(spec.seed),
        "--grasp-subsets", "G10",
        "--groups", "Min-J-C1,Random-C1,Max-J-C1",
        "--evaluation-objective", args.evaluation_objective,
        "--rrt-max-time", "30",
        "--lin-distance", str(args.lin_distance),
        *(["--with-home"] if args.with_home else []),
        "--skeleton-budget", str(args.skeleton_budget),
        "--scan-cap", str(args.scan_cap),
        "--n-replicates", "1",
        "--max-new-tasks", str(args.max_new_tasks),
    ], cwd=str(DRAG_PROJECT_ROOT))
    if rc.returncode not in (0, 75):
        raise SystemExit(rc.returncode)
    print("wrote", out, "pool", pool)
    if rc.returncode == 75:
        raise SystemExit(75)
    tasks = json.loads((pool / "tasks.json").read_text()).get("tasks") or []
    summary = out / "e08_fixed_m_summary.json"
    write_job_done(
        out / "downstream.done.json",
        job=f"downstream_equal_cstar_{args.object_id}",
        artifact=summary,
        n=len(tasks),
        extra={"object_id": args.object_id, "n_tasks": len(tasks), "scan_cap": 256},
    )


if __name__ == "__main__":
    main()
