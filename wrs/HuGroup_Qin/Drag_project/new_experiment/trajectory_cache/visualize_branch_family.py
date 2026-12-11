"""从 v2 pkl 画单条 (trajectory, grasp) 的 branch family 随 pose 变化。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_drag_project = Path(__file__).resolve().parent.parent.parent
if str(_drag_project) not in sys.path:
    sys.path.insert(0, str(_drag_project))

from experiment.lib.io.exp1_precomputed import load_v2_cache
from experiment.lib.visualization.plot_branch_family import find_trajectory, plot_branch_family_trajectory

'''
python -m experiment.trajectory_cache.visualize_branch_family \
  --cache experiment/trajectory_cache/data/exp1_v2_bottle_109.pkl \
  --trajectory_id trj_00000 \
  --grasp_id 46 \
  --out experiment/trajectory_cache/figures/branch_family_trj00000_g46.png
'''


def main():
    p = argparse.ArgumentParser(description="Plot branch family along trajectory (v2 cache)")
    p.add_argument("--cache", type=str, required=True, help="v2 .pkl")
    p.add_argument("--trajectory_id", type=str, required=True)
    p.add_argument("--grasp_id", type=int, required=True)
    p.add_argument(
        "--out",
        type=str,
        default="experiment/trajectory_cache/figures/branch_family.png",
    )
    p.add_argument("--family_joints", type=str, default="0,2,4")
    args = p.parse_args()
    fam = tuple(int(x) for x in args.family_joints.split(","))
    blob = load_v2_cache(args.cache)
    tr = find_trajectory(blob, args.trajectory_id)
    plot_branch_family_trajectory(tr, int(args.grasp_id), args.out, family_joints=fam)
    print("saved", args.out)


if __name__ == "__main__":
    main()
