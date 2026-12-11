"""Draw one Jacobian walk vs its SE(2) straight chord."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

DRAG = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project")
sys.path[:0] = [str(Path("/home/lqin/Desktop/wrs")), str(DRAG)]

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.generate_known_feasible_tasks import _sample_walk
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.stretch import se2_path_length


def _stats(walk, radius):
    xy = walk[:, :2]
    chord = float(np.linalg.norm(xy[-1] - xy[0]))
    arc = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    se2_len = float(se2_path_length(walk, radius))
    span = xy.max(axis=0) - xy.min(axis=0)
    return chord, arc, se2_len, span


def _draw_mpl(walk, out_png):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(walk[:, 0], walk[:, 1], color="C0", lw=1.0)
    ax.plot([walk[0, 0], walk[-1, 0]], [walk[0, 1], walk[-1, 1]], color="C3", lw=1.4)
    ax.scatter([walk[0, 0]], [walk[0, 1]], c="C2", s=28, zorder=3)
    ax.scatter([walk[-1, 0]], [walk[-1, 1]], c="k", s=28, zorder=3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.72, 0.72)
    ax.set_ylim(0.08, 1.02)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def _draw_panda(robot, walk, pos0):
    import wrs.modeling.geometric_model as mgm
    import wrs.visualization.panda.world as wd
    from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env_without_wall import (
        attach_sample_xy_bbox,
    )

    z = float(pos0.numpy()[2])
    base = wd.World(cam_pos=(-0.15, 1.50, 0.60), lookat_pos=(-0.12, 0.35, 0.08))
    mgm.gen_frame().attach_to(base)
    robot.body.gen_meshmodel(alpha=1.0).attach_to(base)
    attach_sample_xy_bbox(base)
    pts = np.column_stack([walk[:, 0], walk[:, 1], np.full(len(walk), z + 0.002)])
    edges = np.column_stack([np.arange(len(walk) - 1), np.arange(1, len(walk))])
    mgm.gen_wireframe(
        vertices=lambda i: pts[int(i)], edges=edges,
        thickness=0.003, rgb=np.array([0.15, 0.35, 0.95]),
    ).attach_to(base)
    chord = np.array([pts[0], pts[-1]])
    mgm.gen_wireframe(
        vertices=lambda i: chord[int(i)], edges=np.array([[0, 1]]),
        thickness=0.005, rgb=np.array([0.90, 0.15, 0.15]),
    ).attach_to(base)
    print("blue=walk  red=straight")
    base.run()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="bottle")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--png", default=str(DRAG / "paper/imgs/known_feasible_walk.png"))
    ap.add_argument("--gui", action="store_true")
    args = ap.parse_args()
    spec = get_object(args.object_id)
    cfg = load_config(f"new_experiment/configs/experiment_ral_v2_{args.object_id}.yaml", data_mode="full")
    rcfg = make_repair_config(cfg)
    robot, obj, grasps, _, stables, rm = _load_robot_and_object(args.object_id)
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest, subset_indices
    gids = subset_indices(load_grasp_manifest(args.object_id), "G20")
    rng = np.random.default_rng(args.seed)
    sampled = None
    for _ in range(20):
        sampled = _sample_walk(
            rng, robot, obj, grasps, gids, stables[int(rng.integers(0, len(stables)))],
            rm, rcfg, args.min_steps, args.max_steps,
        )
        if sampled is not None:
            break
    if sampled is None:
        raise RuntimeError("no walk")
    walk, pos0, rot0, active = sampled
    chord, arc, se2_len, span = _stats(walk, spec.object_radius)
    print(
        f"steps={len(walk)-1} modes={len(active)} "
        f"chord_xy={chord:.3f}m arc_xy={arc:.3f}m se2={se2_len:.3f}m "
        f"bbox={span[0]:.3f}x{span[1]:.3f} arc/chord={arc/max(chord,1e-6):.1f}",
        flush=True,
    )
    _draw_mpl(walk, args.png)
    print(f"png={args.png}", flush=True)
    if args.gui:
        _draw_panda(robot, walk, pos0)


if __name__ == "__main__":
    main()
