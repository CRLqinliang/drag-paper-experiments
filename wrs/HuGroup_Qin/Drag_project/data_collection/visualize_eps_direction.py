"""
Interactive 3D plot of one-step eps = clip( (step_xy*ux, step_xy*uy, step_rz*utheta) ) from
Jacobian principal directions (4) + random unit directions.

Does not import feasiblegrasp4drag_path_collection (avoids Panda3D World side effects).
"""
import argparse
import os
import sys

import numpy as np

sys.path.append("/home/lqin/Desktop/wrs")
from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env import nova2_gripper_v3


def wrap_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def jacobian_table(robot, q):
    q = np.asarray(q, dtype=np.float64).flatten()
    robot.goto_given_conf(jnt_values=q)
    J6 = robot.jacobian(jnt_values=None)
    return np.vstack([J6[0:2, :], J6[5:6, :]])


def jacobian_eigvecs(robot, q):
    Jt = jacobian_table(robot, q)
    _, v = np.linalg.eigh(Jt @ Jt.T)
    return v


def unit(v):
    n = float(np.linalg.norm(v))
    return v if n < 1e-12 else v / n


def propose_directions(eigvecs):
    u_min, u_max = eigvecs[:, 0], eigvecs[:, -1]
    return [unit(u) for u in (u_max, -u_max, u_min, -u_min)]


def random_unit_vectors(rng, n):
    return [unit(rng.normal(size=3)) for _ in range(n)]


def clip_epsilon(eps, mdx, mdy, md):
    e = eps.copy()
    e[0] = np.clip(e[0], -mdx, mdx)
    e[1] = np.clip(e[1], -mdy, mdy)
    e[2] = np.clip(wrap_pi(e[2]), -md, md)
    return e


def collect_tagged(robot, q, rng, num_random_dirs, step_xy, step_rz, mdx, mdy, md):
    scale = np.array([step_xy, step_xy, step_rz], dtype=np.float64)
    v = jacobian_eigvecs(robot, q)
    items = []
    for u in propose_directions(v):
        w = u * scale
        items.append((w, clip_epsilon(w, mdx, mdy, md), 0))
    for u in random_unit_vectors(rng, num_random_dirs):
        w = u * scale
        items.append((w, clip_epsilon(w, mdx, mdy, md), 1))
    return items


def main():
    p = argparse.ArgumentParser(description="Interactive 3D visualization of single-step espilon samples.")
    p.add_argument("--num_random_dirs", type=int, default=8)
    p.add_argument("--step_xy", type=float, default=0.02)
    p.add_argument("--step_rz", type=float, default=0.1)
    p.add_argument("--max_dx", type=float, default=0.08)
    p.add_argument("--max_dy", type=float, default=0.08)
    p.add_argument("--max_dtheta", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="", help="Optional PNG path (e.g. /tmp/eps_3d.png).")
    p.add_argument("--no_show", action="store_true", help="Do not open GUI; use with --out for headless.")
    args = p.parse_args()

    if args.no_show and not args.out:
        p.error("--no_show requires --out")

    rng = np.random.default_rng(args.seed)
    init = np.array([-90, -18.18, 136.37, -28.1, -90.09, -350.7]) * np.pi / 180
    robot = nova2_gripper_v3(enable_cc=False)
    robot.goto_given_conf(jnt_values=init)
    items = collect_tagged(
        robot, init, rng, args.num_random_dirs, args.step_xy, args.step_rz,
        args.max_dx, args.max_dy, args.max_dtheta,
    )

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    jac_color, rnd_color = (0.2, 0.45, 0.9), (0.95, 0.4, 0.1)
    o = (0, 0, 0)
    for raw, clp, tag in items:
        c = jac_color if tag == 0 else rnd_color
        ax.quiver(*o, *clp, color=c, alpha=0.9, arrow_length_ratio=0.12)
        if (np.abs(raw - clp) > 1e-9).any():
            ax.plot([raw[0], clp[0]], [raw[1], clp[1]], [raw[2], clp[2]], c="0.4", alpha=0.5, ls="--")

    mx, my, mt = args.max_dx, args.max_dy, args.max_dtheta
    ax.set_xlabel("dx (m)")
    ax.set_ylabel("dy (m)")
    ax.set_zlabel("dtheta (rad)")
    ax.set_title("Single-step espilon (tip = quiver head); blue=Jacobian x4, orange=random; gray dash=raw to clipped")
    ax.set_xlim(-mx, mx)
    ax.set_ylim(-my, my)
    ax.set_zlim(-mt, mt)
    fig.tight_layout()

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        fig.savefig(args.out, dpi=150)
        print("saved", args.out, "N=", len(items))
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
