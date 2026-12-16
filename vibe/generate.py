"""Solve the three T800 Pro clips and export named, pickle-free 50 Hz NPZ."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .actions import box_lift, sidestep
from .basketball import basketball
from .rig import (
    BASE,
    BODY,
    DT,
    FPS,
    JOINT,
    SIDE,
    SIGN,
    SPEC,
    WRISTS,
    M,
    angular_velocity,
    continuous_quat,
    fk,
    pose_to_mj,
)

SCORES = {fn.__name__: fn for fn in (sidestep, basketball, box_lift)}


def motion_velocity(qpos):
    """Free root angular velocity in the local frame, as required by mjData."""
    step = np.empty((len(qpos) - 1, M.nv))
    for v, q0, q1 in zip(step, qpos[:-1], qpos[1:]):
        mj.mj_differentiatePos(M, v, DT, q0, q1)
    return np.concatenate((step[:1], (step[:-1] + step[1:]) * 0.5, step[-1:]))


def contacts(s, p, r):
    """Mask unused slots rather than storing NaN sentinels or false contacts."""
    pts = np.zeros((s.n, 2, 3, 3))
    active = np.zeros((s.n, 2, 3), bool)
    for i, side in enumerate(SIDE):
        use = s.hand[:, i]
        if not use.any():
            continue
        from .surface import hand_mesh, meshes, nearest

        if s.kind == "basketball":
            j = BODY.index(WRISTS[i])
            rot = Rotation.from_quat(r[use, j])
            local = rot.inv().apply(s.objects[use, 0] - p[use, j])
            contact = nearest(hand_mesh(i), local)
            pts[use, i, 0] = p[use, j] + rot.apply(contact)
            active[use, i, 0] = True
        else:
            # Follow the same three support vertices from grip to finish.
            for idx, link in enumerate(("LINK_WRIST_ROLL", "LINK_INDEX_TIP", "LINK_MIDDLE_TIP")):
                name = f"{link}_{side}"
                j = BODY.index(name)
                rot = Rotation.from_quat(r[use, j]).as_matrix()
                v = np.concatenate([v for v, _ in meshes()[name]])
                point = v[(SIGN[i] * v @ rot[0, 1]).argmin()]
                pts[use, i, idx] = p[use, j] + rot @ point
                active[use, i, idx] = True
    return pts, active


def package(s, x):
    qpos = pose_to_mj(x)
    qpos[:, 3:7] = continuous_quat(qpos[:, 3:7])
    p, r, com = fk(qpos)
    qvel = motion_velocity(qpos)
    pts, active = contacts(s, p, r)
    vel = np.gradient(p, DT, axis=0)
    ang = angular_velocity(r)
    prop_ang = angular_velocity(s.quats) if s.object_names else np.empty_like(s.objects)
    shapes = dict(basketball="sphere", carton="box", table="tabletop")
    return dict(
        motion_key=s.name,
        robot="T800Pro_25dof",
        fps=FPS,
        timestamps_s=s.t * DT,
        loop=s.loop,
        phase_frame=np.array(list(s.phases)),
        phase_name=np.array(list(s.phases.values())),
        joint_names=JOINT,
        root_pos=p[:, 0],
        root_quat=r[:, 0],
        dof_pos=qpos[:, 7:],
        root_lin_vel=vel[:, 0],
        root_ang_vel=ang[:, 0],
        dof_vel=qvel[:, 6:],
        locked_joint_names=list(SPEC["locked_joints_rad"]),
        locked_joint_pos=list(SPEC["locked_joints_rad"].values()),
        qpos=qpos,
        qvel=qvel,
        body_names=BODY,
        body_pos=p,
        body_quat=r,
        body_lin_vel=vel,
        body_ang_vel=ang,
        com_pos=com,
        side_names=SIDE,
        foot_contact=s.planted,
        hand_contact=s.hand,
        contact_points=pts,
        contact_valid=active,
        object_floor_contact=s.prop_floor,
        box_table_contact=s.prop_table,
        object_names=np.array(s.object_names, dtype="U32"),
        object_shape=np.array([shapes[n] for n in s.object_names], dtype="U16"),
        object_size=s.sizes,
        object_pos=s.objects,
        object_quat=s.quats,
        object_lin_vel=np.gradient(s.objects, DT, axis=0),
        object_ang_vel=prop_ang,
    )


def export(path, s, x):
    arrays = package(s, x)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    print(f"{path}   {s.n} frames   {s.n / FPS:.2f} s   {FPS} Hz", flush=True)


def main():
    from .collision import gaps
    from .solve import solve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="*", metavar="CLIP", help=", ".join(SCORES))
    parser.add_argument("--output", type=Path, default=BASE / "motions")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    clips = args.clips or list(SCORES)
    if not set(clips) <= SCORES.keys():
        parser.error("Expected clip names: " + ", ".join(SCORES))
    for clip in clips:
        score = SCORES[clip]()
        print("Fitting", clip, flush=True)
        x = solve(score, extra=gaps, verbose=args.verbose)
        export(args.output / f"{clip}.npz", score, x)


if __name__ == "__main__":
    main()
