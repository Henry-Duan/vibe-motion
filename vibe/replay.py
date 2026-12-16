"""Read native NPZ and draw every frame with MuJoCo. No policy or integration."""

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")
nvidia = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
if nvidia.exists() and Path("/dev/nvidia0").exists():
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(nvidia))

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .rig import BASE, FPS, JOINT, scene_kind
from .scene import Camera, footprint, pose, scene

CLIPS = ("sidestep", "basketball", "box_lift")
STYLES = {"supermimic": (960, 540), "lab": (1920, 2160)}
FFMPEG = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]


def caption(image, name, k):
    # Match the original single-trajectory renderer's label size and padding.
    img = Image.fromarray(image)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    top = f"T800 Pro   {name}   t={k / FPS:05.2f}s"
    bottom = "25 DOF   |   MuJoCo kinematics   |   50 fps"
    for xy, txt in [((16, 12), top), ((16, img.height - 38), bottom)]:
        x, y, x1, y1 = draw.textbbox(xy, txt, font=font)
        draw.rectangle((x - 6, y - 4, x1 + 6, y1 + 4), fill=(255, 255, 255))
        draw.text(xy, txt, fill=(20, 20, 20), font=font)
    return np.asarray(img)


def iter_frames(clip, style, labels=True, indices=None):
    name = clip["motion_key"].item()
    if list(clip["joint_names"]) != JOINT or clip["fps"].item() != FPS:
        raise ValueError("Expected T800 Pro 25-DOF motion at 50 Hz")
    qpos, xyz, quat = map(clip.__getitem__, ["qpos", "object_pos", "object_quat"])
    width, height = STYLES[style]
    kind = scene_kind(clip["object_names"])
    model = scene(kind, clip["object_size"], width, height, style)
    order = [model.body(str(n)).mocapid[0] for n in clip["object_names"]]
    if order != list(range(model.nmocap)):
        raise ValueError("Mocap object order differs from the scene")
    d = mj.MjData(model)
    camera = Camera(qpos, kind, style)
    with mj.Renderer(model, width=width, height=height, max_geom=1500) as renderer:
        if style == "lab":
            held = np.flatnonzero(clip["hand_contact"].any(axis=1))
            last_hold = int(held[-1]) if len(held) else len(qpos)
            camera.fit(model, d, renderer.scene, qpos, xyz, quat, width / height, last_hold)
        for k in range(len(qpos)) if indices is None else indices:
            pose(model, d, qpos[k], xyz[k], quat[k])
            renderer.update_scene(d, camera=camera.at(k))
            if style == "lab":
                footprint(model, d, renderer.scene)
            rgb = renderer.render()
            if style == "supermimic" and labels:
                rgb = caption(rgb, name, k)
            yield np.ascontiguousarray(rgb)


def movie(clip, path, style, labels=True, nvenc=False):
    w, h = STYLES[style]
    command = FFMPEG + [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
    ]
    if style == "lab":
        command += [
            "-filter_threads",
            "6",
            "-vf",
            "scale=iw:ih:out_color_matrix=bt709,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
        ]
    if nvenc and style == "lab":
        command += [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "15",
            "-b:v",
            "0",
            "-maxrate",
            "42M",
            "-bufsize",
            "84M",
            "-profile:v",
            "high",
            "-g",
            "50",
            "-keyint_min",
            "25",
        ]
    else:
        command += [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20" if style == "supermimic" else "17",
            "-threads",
            "6",
        ]
    tmp = path.with_suffix(".tmp.mp4")
    command += ["-movflags", "+faststart", str(tmp)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            try:
                for rgb in iter_frames(clip, style, labels):
                    process.stdin.write(memoryview(rgb))
            finally:
                process.stdin.close()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        tmp.replace(path)
        print("Encoded", path.name, flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def gif(path, style, *, out=None, width=None):
    out = out or path.with_suffix(".gif")
    width = width or (768 if style == "supermimic" else 512)
    filt = f"scale={width}:-2:flags=lanczos"
    cmd = FFMPEG + ["-i", str(path)]
    # Separate passes bound memory for long 50 fps clips.
    with TemporaryDirectory(dir=path.parent) as scratch:
        palette = str(Path(scratch) / "palette.png")
        subprocess.run(
            cmd
            + ["-vf", filt + ",palettegen=stats_mode=full:reserve_transparent=1", "-frames:v", "1", palette],
            check=True,
        )
        tmp = Path(scratch) / "preview.gif"
        subprocess.run(
            cmd
            + [
                "-i",
                palette,
                "-filter_complex",
                f"[0:v]{filt}[im];[im][1:v]paletteuse=dither=none:diff_mode=rectangle",
                "-vsync",
                "0",
                "-loop",
                "0",
                str(tmp),
            ],
            check=True,
        )
        if shutil.which("gifsicle"):
            optimized = Path(scratch) / "optimized.gif"
            subprocess.run(
                ["gifsicle", "-O2", "--lossy=12", "--careful", str(tmp), "-o", str(optimized)], check=True
            )
            tmp = optimized
        tmp.replace(out)
    print("Wrote", out, flush=True)


def render_gif(clip, out, style, labels=True, nvenc=False):
    """Keep the intermediate encoding local to the render."""
    with TemporaryDirectory(dir=out.parent) as scratch:
        tmp = Path(scratch) / out.with_suffix(".mp4").name
        movie(clip, tmp, style, labels, nvenc)
        gif(tmp, style, out=out)


def reel(folder):
    """Build the README GIF from the individual GIFs without retaining a video."""
    with TemporaryDirectory(dir=folder) as scratch:
        tmp = Path(scratch) / "reel.mp4"
        inputs = [arg for key in CLIPS for arg in ("-i", str(folder / (key + ".gif")))]
        streams = "".join(f"[{i}:v]" for i in range(len(CLIPS)))
        subprocess.run(
            FFMPEG
            + inputs
            + [
                "-filter_complex",
                f"{streams}concat=n={len(CLIPS)}:v=1:a=0",
                "-r",
                str(FPS),
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                str(tmp),
            ],
            check=True,
        )
        gif(tmp, "supermimic", out=folder / "vibe_motion.gif", width=480)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="*", metavar="CLIP", help="NPZ stems, default: " + ", ".join(CLIPS))
    parser.add_argument("--style", choices=STYLES, default="supermimic")
    parser.add_argument("--source", type=Path, default=BASE / "motions")
    parser.add_argument("--output", type=Path, help="defaults to previews/ or previews/lab/")
    parser.add_argument(
        "--nvenc", action="store_true", help="Use the lab H.264 hardware encoder for the lab view"
    )
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument(
        "--overview-only",
        action="store_true",
        help="Assemble existing SuperMimic GIFs into the README preview",
    )
    args = parser.parse_args()
    out = args.output or BASE / ("previews" if args.style == "supermimic" else "previews/lab")
    out.mkdir(exist_ok=True, parents=True)
    if args.overview_only:
        if args.style != "supermimic":
            parser.error("The overview uses the single-clip SuperMimic videos.")
        reel(out)
        return
    for key in args.clips or CLIPS:
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", key):
            parser.error(f"Invalid clip name {key}")
        with np.load(args.source / (key + ".npz"), allow_pickle=False) as clip:
            render_gif(clip, out / (key + ".gif"), args.style, not args.no_labels, args.nvenc)


if __name__ == "__main__":
    main()
