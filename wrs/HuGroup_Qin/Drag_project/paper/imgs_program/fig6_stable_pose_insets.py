"""Stable-pose miniatures for the six frozen Fig.6 trajectory examples."""
from pathlib import Path
import hashlib
import json

import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
import trimesh

from new_experiment.ral_v2.objects import get_object

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / 'ral_v2/analytic_g20_100k80_20261126'
OUT = ROOT / 'paper/updates/20261130_fig6_stable_pose_insets'
ALPHA = 0.6
INSET_TOP = 0.36
PATH_BOTTOM = 0.46


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_pose(oid, tid):
    """Read the task's stable face, removing its planar start yaw only."""
    bank = CAMPAIGN / f'artifacts/freeze_{oid}/replacement_pool/{tid}.npz'
    with np.load(bank) as z:
        position, rot0, start = z['pos0'], z['rot0'], z['start']
    c, s = np.cos(start[2]), np.sin(start[2])
    undo_yaw = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    rotation = undo_yaw @ rot0
    translation = np.array([0., 0., position[2]])
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
    mesh_path = get_object(oid).mesh_path
    mesh = trimesh.load_mesh(mesh_path, process=False)
    vertices = np.asarray(mesh.vertices) @ rotation.T + translation
    triangles = vertices[np.asarray(mesh.faces)]
    extent = np.ptp(vertices, axis=0).max()
    # The reference origin and axis directions are those of the object mesh.
    axis_length = extent * .48
    tips = translation + rotation.T * axis_length
    bounds = np.vstack([vertices, translation, tips])
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    centre = (lo + hi) / 2
    radius = np.ptp(bounds, axis=0).max() * .60

    fig = plt.figure(figsize=(1.25, 1.25), dpi=400)
    ax = fig.add_axes([0, 0, 1, 1], projection='3d', computed_zorder=False)
    ax.set_proj_type('ortho')
    # View the mugs from the side of the handle rather than along it.
    azimuth = np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0])) - 75 if oid == 'mug' else -58
    ax.view_init(elev=25, azim=azimuth)
    ax.set_box_aspect((1, 1, 1), zoom=1.23)
    # Soft face shading preserves shape without wireframe clutter.
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
    shade = .50 + .40 * LightSource(azdeg=300, altdeg=45).shade_normals(normal)
    rgba = np.column_stack([shade * .86, shade * .92, shade, np.full(len(shade), ALPHA)])
    surface = Poly3DCollection(triangles, facecolors=rgba, edgecolors='none',
                               linewidths=0, zorder=2)
    ax.add_collection3d(surface)
    for i, (color, label) in enumerate(zip(['#d62828', '#169b45', '#225bd1'], ['x', 'y', 'z'])):
        direction = rotation[:, i] * axis_length
        ax.quiver(*translation, *direction, color=color, linewidth=1.3,
                  arrow_length_ratio=.20, normalize=False, zorder=5)
        label_pos = translation + direction * 1.18
        ax.text(*label_pos, label, color=color, fontsize=13, fontstyle='italic',
                ha='center', va='center', zorder=7)
    for setter, mid in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], centre):
        setter(mid-radius, mid+radius)
    ax.set_axis_off()
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    dest = OUT / 'poses' / f'{oid}_{tid}.png'
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=400, transparent=True)
    plt.close(fig)
    # Trim canvas padding while keeping every RGB frame label.
    image = Image.open(dest).convert('RGBA')
    bbox = image.getchannel('A').getbbox()
    image = image.crop(bbox)
    image.save(dest)
    return np.asarray(image), dict(
        object_id=oid, task_id=tid, bank=str(bank), bank_sha256=sha(bank),
        mesh=str(mesh_path), mesh_sha256=sha(mesh_path), mesh_alpha=ALPHA,
        stable_rotation=rotation.tolist(), stable_translation=translation.tolist(),
        local_axes='mesh origin and rotated object x/y/z axes', camera_azimuth=float(azimuth),
        pose_png=str(dest), pose_png_sha256=sha(dest))


def decorate(fig, axes, contexts):
    """Reserve the lower plot region, keeping trajectories at equal xy scale."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    records = []
    for ax, context in zip(axes[0], contexts):
        xy = np.vstack(context['path_extents'])
        ymin, ymax = xy[:, 1].min(), xy[:, 1].max()
        old_xlim, old_ylim = ax.get_xlim(), ax.get_ylim()
        xcentre = np.mean(old_xlim)
        ratio = ax.bbox.height / ax.bbox.width
        yspan = max(old_ylim[1]-old_ylim[0], (ymax-ymin) / .42)
        xspan = yspan / ratio
        bottom = ymin - PATH_BOTTOM * yspan
        ax.set_xlim(xcentre-xspan/2, xcentre+xspan/2)
        ax.set_ylim(bottom, bottom+yspan)
        ax.set_aspect('equal', adjustable='box')
        # A white inset band separates this reference miniature from xy data.
        ax.add_patch(Rectangle((0, 0), 1, INSET_TOP+.015,
                              transform=ax.transAxes, facecolor='white',
                              edgecolor='none', zorder=20))
        inset = ax.inset_axes([.035, .015, .93, INSET_TOP-.015], zorder=21)
        pixels, record = render_pose(context['object_id'], context['task_id'])
        inset.imshow(pixels, interpolation='antialiased')
        inset.set_axis_off()
        fig.canvas.draw()
        lowest = float(ax.transAxes.inverted().transform(ax.transData.transform(xy))[:, 1].min())
        assert lowest > INSET_TOP + .075, (context['object_id'], lowest)
        record.update(path_lower_bound_axes=lowest, inset_top_axes=INSET_TOP,
                      separation_axes=lowest-INSET_TOP,
                      xy_equal_scale=True, initial_y_limits=list(old_ylim),
                      final_y_limits=list(ax.get_ylim()))
        records.append(record)
    (OUT / 'inset_data.json').write_text(json.dumps(dict(
        mesh_alpha=ALPHA, trajectories_and_selections_unchanged=True,
        pose_convention='Task stable face with start yaw removed, actual object frame retained',
        panels=records), indent=2) + '\n')
