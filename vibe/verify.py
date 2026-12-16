"""Round-trip the archived motion, T800 visual model, contacts and media."""

import argparse
import json
import runpy
import subprocess
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import mujoco as mj
import numpy as np
from PIL import Image, ImageSequence
from scipy.spatial.transform import Rotation

from .check_mesh import Surfaces
from .collision import witnesses
from .generate import SCORES, motion_velocity
from .rig import (
    ASSET,
    BASE,
    BODY,
    DT,
    FEET,
    FPS,
    JOINT,
    LIMIT,
    RADIUS,
    SIDE,
    SOLES,
    SPEC,
    VEL,
    G,
    angular_velocity,
    fk,
    scene_kind,
)
from .scene import pose, scene


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_assets():
    model = ET.parse(ASSET / "serial_t800pro_25.urdf")
    assert [n.get("name") for n in model.findall("link")] == BODY
    joints = {j.get("name"): j.get("type") for j in model.findall("joint")}
    assert [n for n, t in joints.items() if t == "revolute"] == JOINT
    assert len(SPEC["locked_joints_rad"]) == 18
    assert all(joints[j] == "fixed" and q == 0 for j, q in SPEC["locked_joints_rad"].items())
    paths = [m.get("filename") for m in model.findall("link/visual/geometry/mesh")]
    with ZipFile(ASSET / "lab.zip") as z:
        info = json.loads(z.read("visual-provenance.json"))
        assert digest(ASSET / "tracking.xml") == info["tracking_sha256"]
        assert digest(ASSET / "t800pro.urdf") == info["urdf_sha256"]
        assert info["revision"] == SPEC["revision"]
        assert len(paths) == 44 and set(paths) <= info["sources"].keys()
        raw = z.read("t800pro-lab-render.xml")
        assert sha256(raw).hexdigest() == info["xml_sha256"]
        hashes = {Path(k).name: v for k, v in info["sources"].items()}
        hashes.update(info["meshes"])
        files = [Path(m.get("file")).name for m in ET.fromstring(raw).findall("asset/*[@file]")]
        assert len(set(files)) == 100
        for fn in files:
            assert sha256(z.read(fn)).hexdigest() == hashes[fn], fn
    for side in SIDE:
        key = f"sole_{side}_hull.obj"
        assert digest(ASSET / key) == SPEC["files"][key]
    return dict(
        engineai_revision=SPEC["revision"],
        urdf_25_sha256=digest(ASSET / "serial_t800pro_25.urdf"),
        mjcf_sha256=info["tracking_sha256"],
        lab_xml_sha256=info["xml_sha256"],
        registered_25_axis_visual_sources=len(paths),
        active=len(JOINT),
        zero_locked=len(SPEC["locked_joints_rad"]),
        links=len(BODY),
        verified_lab_files=len(set(files)),
        lab_zip_sha256=digest(ASSET / "lab.zip"),
        supermimic_stage_sha256=digest(ASSET / "supermimic.xml"),
    )


def compare_fk(d):
    """Independently evaluate the vendor's 25-DOF URDF at every pose."""
    pos = d["body_pos"]
    rot = Rotation.from_quat(d["body_quat"].reshape(-1, 4)).as_matrix().reshape(*pos.shape, 3)
    ref = {"LINK_BASE": (d["root_pos"], Rotation.from_quat(d["root_quat"]).as_matrix())}
    tree = ET.parse(ASSET / "serial_t800pro_25.urdf")
    for j in tree.findall("joint"):
        parent = j.find("parent").get("link")
        name = j.find("child").get("link")
        origin = j.find("origin")
        p, r = ref[parent]
        offset = np.fromstring(origin.get("xyz"), sep=" ")
        rpy = np.fromstring(origin.get("rpy"), sep=" ")
        child = p + r @ offset
        axes = r @ Rotation.from_euler("xyz", rpy).as_matrix()
        if j.get("type") == "revolute":
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            theta = d["dof_pos"][:, JOINT.index(j.get("name"))]
            axes = axes @ Rotation.from_rotvec(theta[:, None] * axis / np.linalg.norm(axis)).as_matrix()
        ref[name] = child, axes
    p_delta = np.linalg.norm(np.stack([ref[n][0] for n in BODY], 1) - pos, axis=-1).max()
    r_delta = np.abs(np.stack([ref[n][1] for n in BODY], 1) - rot).max()
    assert p_delta < 1.0e-6 and r_delta < 2.0e-6, (p_delta, r_delta)
    # Compile and drive the actual display MJCF as well, including locked fingers.
    visual = scene(scene_kind(d["object_names"]), d["object_size"])
    indices = [visual.body(n).id for n in BODY]
    state = mj.MjData(visual)
    replay_err = 0.0
    for t, qpos in enumerate(d["qpos"]):
        pose(visual, state, qpos, d["object_pos"][t], d["object_quat"][t])
        replay_err = max(
            replay_err,
            abs(state.xpos[indices] - pos[t]).max(),
            abs(state.xmat[indices].reshape(-1, 3, 3) - rot[t]).max(),
        )
        if visual.nmocap:
            assert np.max(abs(state.xpos[visual.body_mocapid >= 0] - d["object_pos"][t])) < 1.0e-9
    assert replay_err < 1.0e-8, replay_err
    return {
        "urdf_max_link_delta_m": float(p_delta),
        "urdf_max_rotation_element_delta": float(r_delta),
        "visual_fk_max_abs_delta": float(replay_err),
    }


def check_feet(d):
    worst = 0.0
    floor = 1.0
    for i, name in enumerate(FEET):
        j = BODY.index(name)
        p = d["body_pos"][:, j]
        r = Rotation.from_quat(d["body_quat"][:, j]).as_matrix()
        h = p[:, 2] + (r[:, 2] @ SOLES[i].T).min(1)
        floor = min(floor, h.min())
        mask = d["foot_contact"][:, i]
        assert np.abs(h[mask]).max() < 1.0e-5
        for a, b in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
            # A rigid sole can slip by rotation even if its ankle is stationary.
            dp = np.linalg.norm(p[a:b] - p[a], axis=1)
            dr = np.linalg.norm(r[a:b] - r[a], ord=2, axis=(1, 2))
            worst = max(worst, (dp + np.linalg.norm(SOLES[i], axis=1).max() * dr).max())
    assert worst < 0.0001 and floor > -0.00001
    return {"stance_drift_bound_mm": float(worst * 1000), "min_sole_height_mm": float(floor * 1000)}


def check_score(score):
    """Reject ambiguous phase labels and unsupported contacts before fitting."""
    assert score.n >= 4
    frames = list(score.phases)
    assert frames and frames[0] == 0 and frames == sorted(frames) and frames[-1] < score.n
    assert all(isinstance(f, (int, np.integer)) for f in frames)
    assert all(isinstance(label, str) and label.strip() for label in score.phases.values())
    assert score.sizes.shape == (len(score.object_names), 3) and np.all(score.sizes > 0)
    if score.kind == "solo":
        assert not (score.hand.any() or score.prop_floor.any() or score.prop_table.any())
    elif score.kind == "basketball":
        assert score.hand.any() and not score.prop_table.any()
        np.testing.assert_allclose(score.sizes, 2 * RADIUS, atol=1e-10)
    elif score.kind == "box_lift":
        # The grip and mesh checks assume parallel sides and a fixed, upright table.
        assert score.hand.any() and not score.prop_floor.any()
        np.testing.assert_array_equal(score.hand[:, 0], score.hand[:, 1])
        np.testing.assert_allclose(score.quats[..., :3], 0, atol=1e-10)
        np.testing.assert_allclose(np.ptp(score.objects[:, 1], axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(score.objects[0, 1, 2] + score.sizes[1, 2] / 2, 0.78)


def check_clip(path, *, score=None):
    """Use the supplied choreography for new clips, or look up a delivered clip."""
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    name = d["motion_key"].item()
    if score is None:
        score = SCORES[name]()
    check_score(score)
    assert name == score.name and d["loop"].item() == score.loop
    np.testing.assert_array_equal(d["phase_frame"], list(score.phases))
    np.testing.assert_array_equal(d["phase_name"], list(score.phases.values()))
    n = len(d["qpos"])
    assert n == score.n and d["fps"].item() == FPS and int(d["phase_frame"][-1]) < n
    assert tuple(d["joint_names"]) == tuple(JOINT) and list(d["body_names"]) == BODY
    assert list(d["locked_joint_names"]) == list(SPEC["locked_joints_rad"])
    assert np.all(d["locked_joint_pos"] == 0) and tuple(d["side_names"]) == SIDE
    assert d["qpos"].shape == (n, 32) and d["qvel"].shape == (n, 31)
    assert d["dof_pos"].shape == (n, 25) and d["object_pos"].shape == (n, len(score.object_names), 3)
    assert d["object_names"].tolist() == score.object_names
    assert d["body_pos"].shape == (n, len(BODY), 3)
    for key, a in d.items():
        if a.dtype.kind in "fiu":
            assert np.isfinite(a).all(), key
        if key.endswith("_quat") and a.size:
            np.testing.assert_allclose(np.linalg.norm(a, axis=-1), 1, atol=1.0e-8)
            assert ((a[1:] * a[:-1]).sum(-1) > 0).all(), key
    check = np.testing.assert_allclose
    check(d["timestamps_s"], np.arange(n) / FPS, atol=1.0e-12)
    check(d["qpos"], np.c_[d["root_pos"], d["root_quat"][:, [3, 0, 1, 2]], d["dof_pos"]], atol=1.0e-10)
    check(d["qvel"], motion_velocity(d["qpos"]), atol=1.0e-8)
    for key in ["root", "body", "object"]:
        if d[key + "_pos"].size:
            check(d[key + "_lin_vel"], np.gradient(d[key + "_pos"], DT, axis=0), atol=1.0e-8)
            check(d[key + "_ang_vel"], angular_velocity(d[key + "_quat"]), atol=1.0e-8)
    check(d["dof_vel"], np.gradient(d["dof_pos"], DT, axis=0), atol=1.0e-8)
    for a, b in zip(fk(d["qpos"]), [d["body_pos"], d["body_quat"], d["com_pos"]]):
        check(a, b, atol=1.0e-9)
    check(d["hand_contact"], d["contact_valid"].any(-1))
    check(d["hand_contact"], score.hand)
    check(d["foot_contact"], score.planted)
    check(d["object_pos"], score.objects)
    check(d["object_quat"], score.quats)
    check(d["object_size"], score.sizes)
    check(d["object_floor_contact"], score.prop_floor)
    check(d["box_table_contact"], score.prop_table)
    if score.kind == "basketball":
        assert not d["contact_valid"][:, :, 1:].any()
    if score.kind == "box_lift":
        check(d["contact_valid"].all(-1), score.hand)
    margin = np.minimum(d["dof_pos"] - LIMIT[:, 0], LIMIT[:, 1] - d["dof_pos"]).min()
    speed = np.abs(np.diff(d["dof_pos"], axis=0) * FPS / VEL).max()
    assert margin >= 0 and speed < 1, (margin, speed)
    proxy = witnesses(score, SimpleNamespace(qpos=d["qpos"]), clearance=0.0)
    assert not proxy, list(proxy)
    info = dict(
        frames=n,
        fps=FPS,
        duration_s=n / FPS,
        sha256=digest(path),
        min_joint_margin_rad=float(margin),
        peak_speed_fraction=float(speed),
        hand_contact_frames=d["hand_contact"].sum(0).tolist(),
        tracking_penetrations=0,
    )
    info.update(compare_fk(d))
    info.update(check_feet(d))
    info.update(Surfaces(d).run())
    if score.kind == "basketball":
        ball = d["object_pos"][:, 0]
        ground = d["object_floor_contact"]
        held = d["hand_contact"].any(1)
        assert np.all((abs(ball[:, 2] - RADIUS) < 1.0e-9) == ground)
        assert ball[:, 2].min() >= RADIUS - 1.0e-10 and not (ground & held).any()
        free = ~(ground | held)[1:-1]
        acc = np.diff(ball, axis=0, n=2) * FPS**2
        g_error = np.linalg.norm(acc[free] + np.array([0, 0, G]), axis=1).max(initial=0.0)
        assert g_error < 1.0e-7
        last_hold = int(np.flatnonzero(held)[-1])
        releases = np.flatnonzero(held[:-1] & ~held[1:])
        impacts = np.flatnonzero(ground[:last_hold])
        if name == "basketball":
            assert len(impacts) == 11
            assert (acc[61:359, 2][held[62:360]] < -G + 1.0e-6).all()
        info.update(
            dribble_impact_frames=impacts.tolist(),
            release_frame=int(releases[-1]) if releases.size else None,
            ballistic_max_accel_error_m_s2=float(g_error),
        )
    if score.loop:
        check(d["qpos"][0], d["qpos"][-1], atol=1.0e-7)
        check(d["object_pos"][0], d["object_pos"][-1], atol=1.0e-7)
        check(abs((d["object_quat"][0] * d["object_quat"][-1]).sum(-1)), 1, atol=1.0e-7)
    if name == "sidestep":
        assert not d["hand_contact"].any()
        info["pelvis_lateral_span_m"] = float(np.ptp(d["root_pos"][:, 1]))
    return info


def check_media(path, n):
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate,nb_read_frames,width,height,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    stream = json.loads(result)["streams"][0]
    assert int(stream["nb_read_frames"]) == n and stream["r_frame_rate"] == f"{FPS}/1", stream
    assert abs(float(stream["duration"]) - n / FPS) < 1.0e-4
    if path.suffix == ".gif":
        with Image.open(path) as im:
            assert im.info.get("loop") == 0
            delays = [frame.info["duration"] for frame in ImageSequence.Iterator(im)]
            assert delays == [1000 // FPS] * n
    return dict(frames=n, fps=FPS, size_px=[stream["width"], stream["height"]], sha256=digest(path))


def local_sources():
    """Additional checks on the development machine, unnecessary for replay."""
    upstream = Path("/storage/bfm0_t800pro_25dof/cache/t800pro/engineai_visual_upstream")
    native = Path("/storage/engineai-humanoid-toolkit/vendor/partymimic/src/partymimic/supersonic_motion.py")
    bank = Path(
        "/storage/supersonic_t800pro_25dof/training_port/data/motionbricks_ft_20261203/bank/train/joint_names.json"
    )
    from .import_assets import LAB, SUPER, stage_snapshot

    assert stage_snapshot() == (ASSET / "supermimic.xml").read_bytes()
    with ZipFile(ASSET / "lab.zip") as z:
        assert z.read("t800pro-lab-render.xml") == (LAB / "t800pro-lab-render.xml").read_bytes()
    loader = runpy.run_path(str(native))["load_native_motion"]
    joints = tuple(json.loads(bank.read_text()))
    assert list(joints) == JOINT
    for clip in SCORES:
        path = BASE / "motions" / f"{clip}.npz"
        r, w, q, rate = loader(str(path), joints)
        with np.load(path) as z:
            np.testing.assert_allclose(np.c_[r, w, q], z["qpos"], atol=5.0e-7)
        assert rate == FPS

    def blob(key):
        return subprocess.check_output(
            ["git", "-C", str(upstream), "show", SPEC["revision"] + ":t800pro/t800pro_25dof/" + key]
        )

    with ZipFile(ASSET / "lab.zip") as z:
        vendor = json.loads(z.read("visual-provenance.json"))
        assert blob("urdf/serial_t800pro.urdf") == (ASSET / "serial_t800pro_25.urdf").read_bytes()
        count = 0
        for key, expected in vendor["sources"].items():
            if key.lower().endswith((".dae", ".png")):
                assert sha256(blob(key)).hexdigest() == expected, key
                count += 1
    assert count == 46
    return dict(
        passed_native_loader=list(SCORES),
        native_loader_sha256=digest(native),
        bank_joints_sha256=digest(bank),
        official_mesh_and_texture_matches=count,
        supermimic_render_py_sha256=digest(SUPER),
        supermimic_stage_matches=True,
        t800pro_lab_xml_matches=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="compare to original development repositories")
    parser.add_argument("--media", action="store_true", help="decode and count all GIF frames")
    parser.add_argument("--report", type=Path, help="optional JSON destination")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without Python optimization flags to retain checks")
    results = {"assets": check_assets(), "motion": {}}
    for name in SCORES:
        info = check_clip(BASE / "motions" / f"{name}.npz")
        results["motion"][name] = info
        print(f"PASS  {name:<12}  {info['frames']:>4} frames   {info['duration_s']:.2f} s", flush=True)
    if args.local:
        results["upstream"] = local_sources()
        print("PASS  original 25-axis CAD, motion bank and native loader", flush=True)
    if args.media:
        results["previews"] = {}
        for folder in ("previews", "previews/lab"):
            for name in SCORES:
                file = f"{folder}/{name}.gif"
                results["previews"][file] = check_media(BASE / file, results["motion"][name]["frames"])
                print("PASS ", file, flush=True)
        reel = "previews/vibe_motion.gif"
        length = sum(r["frames"] for r in results["motion"].values())
        results["previews"][reel] = check_media(BASE / reel, length)
        print("PASS ", reel, flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
