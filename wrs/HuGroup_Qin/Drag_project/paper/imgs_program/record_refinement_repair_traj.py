"""Record the existing refinement/repair presets without a desktop window.

Uses refinement_repair_traj_anim.load_all and Player unchanged. Each video
shows the straight endpoints, initial trajectory, optimization history, and
the requested saved home -> drag -> home sequences. No research artifacts are
changed. Run a separate process for each preset to release the Panda3D scene.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/drag-video-mpl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_world(width, height):
    from panda3d.core import (
        AmbientLight, AntialiasAttrib, PerspectiveLens, Point3, PointLight,
        Vec3, Vec4, loadPrcFileData,
    )
    loadPrcFileData("recording", f"""
load-display pandagl
window-type offscreen
win-size {width} {height}
audio-library-name null
sync-video false
framebuffer-multisample true
multisamples 4
notify-level warning
""")
    from direct.showbase.ShowBase import ShowBase
    import wrs.visualization.panda.filter as flt

    base = ShowBase(windowType="offscreen")
    if base.win is None:
        raise RuntimeError("Unable to create offscreen Panda3D render buffer")
    base.disableMouse()
    base.setBackgroundColor(1, 1, 1)
    base.render.setAntialias(AntialiasAttrib.MAuto)
    lens = PerspectiveLens()
    lens.setFov(40)
    lens.setNearFar(.001, 5000)
    lens.setAspectRatio(width / height)
    base.cam.node().setLens(lens)
    # The camera, light positions, and ink filter match the original main().
    base.cam.setPos(-3.1831, .5455, 2.3071)
    base.cam.lookAt(Point3(-.2128, .3585, .2182), Vec3(0, 0, 1))
    ambient = AmbientLight("ambientlight")
    ambient.setColor(Vec4(.2, .2, .2, 1))
    base.render.setLight(base.cam.attachNewNode(ambient))
    distance = base.cam.getPos().length()
    for name, color, pos in (
        ("pointlight0", (1, 1, 1, 1), (0, 0, 0)),
        ("pointlight1", (.4, .4, .4, 1), (distance, 0, distance)),
        ("pointlight2", (.3, .3, .3, 1), (-distance, 0, distance)),
    ):
        light = PointLight(name)
        light.setColor(Vec4(*color))
        node = base.cam.attachNewNode(light)
        node.setPos(*pos)
        base.render.setLight(node)
    base.video_filter = flt.Filter(base.win, base.cam)
    if not base.video_filter.setCartoonInk(separation=1):
        raise RuntimeError("The original cartoon-ink rendering filter is unavailable")
    return base


class TextSink:
    """Keep Player's interactive HUD out of the exported video."""
    def setText(self, text):
        self.last_text = text


def validate_motion(anim, args, data):
    saved = anim.SAVED_PLANS / f"{args.preset}.npz"
    if not saved.is_file():
        raise RuntimeError("Recording requires the preset's existing saved motion")
    with np.load(saved, allow_pickle=True) as z:
        c = (Path(args.result_dir) / "candidates" / args.split / args.task_id /
             f"{args.method}_seed{args.seed}.npz")
        with np.load(c, allow_pickle=True) as a:
            if not np.allclose(z["final_se2"], a["final_se2"], atol=1e-9, rtol=0):
                raise RuntimeError("Saved motion does not match this candidate trajectory")
    frames = data["seqs"][args.seq]["frames"]
    drag = [frame[1] for frame in frames if frame[0] == "drag"]
    if len(drag) != len(data["posf"]):
        raise RuntimeError("Saved drag frame count differs from the final trajectory")
    positions = np.stack([sample["pos"] for sample in drag])
    rotations = np.stack([sample["rot"] for sample in drag])
    if not np.allclose(positions, data["posf"], atol=1e-7, rtol=0):
        raise RuntimeError("Saved object positions differ from the final trajectory")
    if not np.allclose(rotations, data["rotf"], atol=1e-7, rtol=0):
        raise RuntimeError("Saved object orientations differ from the final trajectory")
    joint_path = np.stack([
        frame[1]["jv"] if frame[0] == "drag" else frame[1] for frame in frames
    ])
    if not np.isfinite(joint_path).all():
        raise RuntimeError("Saved motion contains nonfinite joint angles")
    for endpoint in (joint_path[0], joint_path[-1]):
        if not np.allclose(endpoint, data["robot"].home_conf, atol=1e-6, rtol=0):
            raise RuntimeError("Saved motion does not start and end at home")
    return dict(
        saved_motion=str(saved), saved_motion_sha256=sha(saved),
        saved_sequence_index=args.seq, saved_sequence_text=data["seqs"][args.seq]["text"],
        motion_frames=len(frames), drag_frames=len(drag),
        joint_path_sha256=hashlib.sha256(joint_path.tobytes()).hexdigest(),
        matches_candidate_geometry=True, home_round_trip=True,
    )


def record(args):
    import refinement_repair_traj_anim as anim
    from direct.gui.OnscreenText import OnscreenText
    from panda3d.core import TextNode
    from PIL import Image

    aa = SimpleNamespace(
        preset=args.preset, object=None, kind=None, n=None, task_id=None,
        seed=None, method="cma_j_esdp", split=None, result_dir=None,
        grasp_subset="G20", seq=args.seq, snap=anim.GHOST_STRIDE, list=False,
    )
    anim._apply_preset(aa)
    data = anim.load_all(aa)
    if args.sequence_count < 1 or aa.seq + args.sequence_count > len(data["seqs"]):
        raise ValueError("Requested saved sequence range is unavailable")
    sequence_checks = []
    for sequence_index in range(args.seq, args.seq + args.sequence_count):
        aa.seq = sequence_index
        sequence_checks.append(validate_motion(anim, aa, data))
    aa.seq = args.seq
    if len({row['joint_path_sha256'] for row in sequence_checks}) != args.sequence_count:
        raise RuntimeError("Requested saved sequences contain duplicate joint paths")
    motion_checks = sequence_checks[0]
    base = make_world(args.width, args.height)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + ".partial.mp4")
    if output.exists() or partial.exists():
        raise FileExistsError(f"Refusing to overwrite {output} or its partial recording")
    anim.mgm.gen_frame().attach_to(base)
    gray = np.asarray(anim.bconst.hug_gray, dtype=np.float64).ravel()
    table = data["robot"].body.gen_meshmodel(
        rgb=tuple(float(x) for x in gray[:3]), alpha=1., name="table",
        toggle_root_frame=False, toggle_flange_frame=False,
    )
    table.attach_to(base)
    player = anim.Player(base, data, TextSink())
    names = dict(bottle="Bottle", long_bench="Long bench", pitcher="Pitcher",
                 big_box="Big box", big_screwer="Pentagon", mug="Mug", bunny="Bunny")
    left = -args.width / args.height + .09
    title = OnscreenText(
        text=f"{names[aa.object]} | {'Repair' if aa.kind == 'repair' else 'Refinement'}",
        pos=(left, .90), scale=.052, fg=(.1, .1, .1, 1), align=TextNode.ALeft,
    )
    label = OnscreenText(
        text="", pos=(left, .82), scale=.039, fg=(.2, .2, .2, 1),
        align=TextNode.ALeft, mayChange=True,
    )
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-n",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
        f"{args.width}x{args.height}", "-framerate", str(args.fps),
        "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
        "-crf", "18", "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(partial),
    ]
    if args.width % 2 or args.height % 2:
        raise ValueError("Video width and height must be even for yuv420p")
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    count = 0
    chapters = []

    def screenshot():
        # Two passes settle the original multipass outline filter.
        base.graphicsEngine.renderFrame()
        base.graphicsEngine.renderFrame()
        texture = base.win.getScreenshot()
        if texture is None:
            raise RuntimeError("Panda3D screenshot failed")
        image = np.frombuffer(texture.getRamImageAs("RGB"), dtype=np.uint8)
        image = image.reshape(args.height, args.width, 3)[::-1].copy()
        return image

    def write(image, repeats=1):
        nonlocal count
        blob = image.tobytes()
        for _ in range(repeats):
            process.stdin.write(blob)
        count += repeats

    def begin(name, **details):
        chapters.append(dict(name=name, start_frame=count, start_s=count / args.fps, **details))
        print(f"[record] {name} at {count / args.fps:.2f}s", flush=True)

    try:
        begin("Start and goal")
        player.set_stage(0)
        label.setText("Start and goal")
        image = screenshot()
        write(image, round(2 * args.fps))

        begin("Initial trajectory")
        player.set_stage(1)
        label.setText("Initial trajectory")
        image = screenshot()
        Image.fromarray(image).save(output.with_suffix(".initial.jpg"), quality=93)
        write(image, round(3 * args.fps))

        begin("Trajectory optimization")
        player.set_stage(2)  # Player shows the first iteration immediately.
        n = len(data["gens"])
        for i in range(n):
            if i:
                player.step()
            label.setText(f"Trajectory optimization | {i + 1}/{n}")
            image = screenshot()
            start = round(i * anim.DELAY[2] * args.fps)
            end = round((i + 1) * anim.DELAY[2] * args.fps)
            write(image, end - start)
        write(image, round(args.fps))

        for offset in range(args.sequence_count):
            ordinal = offset + 1
            player.seq_i = args.seq + offset
            begin(f"Optimized motion {ordinal}/{args.sequence_count}", sequence_index=player.seq_i)
            player.set_stage(3)
            label.setText(f"Optimized motion | sequence {ordinal}/{args.sequence_count} | home - drag - home")
            sequence = player._cur()["frames"]
            frame_delay = anim.DELAY[3]
            previous = None
            for i in range(math.ceil(len(sequence) * frame_delay * args.fps)):
                index = min(len(sequence) - 1, int(i / args.fps / frame_delay + 1e-9))
                if index != previous:
                    player._clear(player.dyn)
                    player._play_frame(sequence[index])
                    image = screenshot()
                    previous = index
                    if index == len(sequence) // 2:
                        suffix = ".motion.jpg" if offset == 0 else f".motion_seq{ordinal}.jpg"
                        Image.fromarray(image).save(output.with_suffix(suffix), quality=93)
                write(image)
            write(image, round(2 * args.fps))
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        partial.rename(output)
        candidate = (Path(aa.result_dir) / "candidates" / aa.split / aa.task_id /
                     f"{aa.method}_seed{aa.seed}")
        sources = [
            Path(anim.__file__), Path(__file__),
            anim.DRAG / "ral_v2" / aa.object / "paired_straight_bank_v1" / f"{aa.task_id}.npz",
            candidate.with_suffix(".json"), candidate.with_suffix(".npz"),
        ]
        metadata = dict(
            preset=args.preset, object=aa.object, kind=aa.kind,
            task_id=aa.task_id, seed=aa.seed, method=aa.method,
            input_policy="exact_existing_animation_preset_and_saved_motion",
            width=args.width, height=args.height, fps=args.fps,
            frames=count, duration_s=count / args.fps, chapters=chapters,
            camera=dict(position=[-3.1831, .5455, 2.3071], lookat=[-.2128, .3585, .2182], fov=40),
            motion_checks=motion_checks,
            sequence_count=args.sequence_count, sequence_checks=sequence_checks,
            sources={str(p): sha(p) for p in sources},
            video=str(output), video_sha256=sha(output),
        )
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"[complete] {output} {count} frames {count / args.fps:.2f}s", flush=True)
    finally:
        if process.poll() is None:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            process.terminate()
            process.wait()
        base.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seq", type=int, default=0)
    parser.add_argument("--sequence-count", type=int, default=1,
                        help="record this many consecutive saved sequences, starting at --seq")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    record(args)


if __name__ == "__main__":
    main()
