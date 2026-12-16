"""Read native NPZ and draw every frame with MuJoCo. No policy or integration."""

import argparse
import os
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

from .rig import BASE, FPS, JOINT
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
    if name not in CLIPS or list(clip["joint_names"]) != JOINT or int(clip["fps"]) != FPS:
        raise ValueError("Expected T800 Pro 25-DOF motion at 50 Hz")
    qpos, xyz, quat = map(clip.__getitem__, ["qpos", "object_pos", "object_quat"])
    width, height = STYLES[style]
    model = scene(name, clip["object_size"], width, height, style)
    order = [model.body(str(n)).mocapid[0] for n in clip["object_names"]]
    if order != list(range(model.nmocap)):
        raise ValueError("Mocap object order differs from the scene")
    d = mj.MjData(model)
    camera = Camera(qpos, name, style)
    with mj.Renderer(model, width=width, height=height, max_geom=1500) as renderer:
        if style == "lab":
            camera.fit(model, d, renderer.scene, qpos, xyz, quat, width / height)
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
        print("Wrote", path, flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def gif(path, style):
    out = path.with_suffix(".gif")
    width = 768 if style == "supermimic" else 512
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


def lineup(folder, source):
    """Front, profile and rear of the robot in the initial standing pose."""
    w, h = 1248, 2048
    model = scene("sidestep", np.empty((0, 3)), w, h, "lab")
    d = mj.MjData(model)
    with np.load(source / "box_lift.npz") as clip:
        q = clip["qpos"][0]
    pose(model, d, q, np.empty((0, 3)), np.empty((0, 4)))
    cam = mj.MjvCamera()
    cam.distance, cam.elevation = 3.32, -5
    cam.lookat[:] = [q[0], q[1], 0.85]
    out = Image.new("RGB", (3 * w, h))
    with mj.Renderer(model, width=w, height=h) as renderer:
        for i, angle in enumerate([180.0, 100.0, 16.0]):
            cam.azimuth = angle
            renderer.update_scene(d, camera=cam)
            footprint(model, d, renderer.scene)
            out.paste(Image.fromarray(renderer.render()), (w * i, 0))
    out.resize((3 * w // 2, h // 2), Image.Resampling.LANCZOS).save(folder / "t800pro.png")


def reel(folder, source):
    """Lossless stream concatenation, without retiming, intro or extra holds."""
    with TemporaryDirectory(dir=folder) as scratch:
        manifest = Path(scratch) / "chapters.txt"
        dest = Path(scratch) / "reel.mp4"
        manifest.write_text("".join(f"file '../{key}.mp4'\n" for key in CLIPS))
        subprocess.run(
            FFMPEG
            + [
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(manifest),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            check=True,
        )
        dest.replace(folder / "vibe_motion.mp4")
    lineup(folder, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="*", metavar="CLIP", help=", ".join(CLIPS))
    parser.add_argument("--style", choices=STYLES, default="supermimic")
    parser.add_argument("--source", type=Path, default=BASE / "motions")
    parser.add_argument("--output", type=Path, help="defaults to previews/ or previews/lab/")
    parser.add_argument(
        "--nvenc", action="store_true", help="Use the lab H.264 hardware encoder for the lab view"
    )
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--gif-only", action="store_true")
    parser.add_argument(
        "--overview-only",
        action="store_true",
        help="Assemble existing SuperMimic clips and a robot contact sheet",
    )
    args = parser.parse_args()
    out = args.output or BASE / ("previews" if args.style == "supermimic" else "previews/lab")
    out.mkdir(exist_ok=True, parents=True)
    if args.overview_only:
        if args.style != "supermimic":
            parser.error("The overview uses the single-clip SuperMimic videos.")
        reel(out, args.source)
        return
    for key in args.clips or CLIPS:
        if key not in CLIPS:
            parser.error(f"Unknown clip {key}")
        mp4 = out / (key + ".mp4")
        if not args.gif_only:
            with np.load(args.source / (key + ".npz"), allow_pickle=False) as clip:
                movie(clip, mp4, args.style, not args.no_labels, args.nvenc)
        if not args.no_gif:
            gif(mp4, args.style)


if __name__ == "__main__":
    main()
