"""Single source of truth for axis order, frames, units and contact geometry."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

BASE = Path(__file__).resolve().parents[1]
ASSET = BASE / "assets/t800pro"
SPEC = json.loads((ASSET / "source.json").read_text())
FPS = 50
DT = 1 / FPS
G = 9.81
SIDE = ("L", "R")
SIGN = np.array([1.0, -1.0])
RADIUS = 0.120
SOLE_Z = 0.066526
M = mj.MjModel.from_xml_path(str(ASSET / "tracking.xml"))
BODY = [M.body(i).name for i in range(1, M.nbody)]
JOINT = [M.joint(i).name for i in range(1, M.njnt)]
assert JOINT == SPEC["joint_order"] and M.nq == 32
LIMIT = M.jnt_range[1:].copy()
URDF = ET.parse(ASSET / "t800pro.urdf")
VEL, EFFORT = np.array(
    [[float(URDF.find(f"joint[@name='{n}']/limit").get(k)) for k in ("velocity", "effort")] for n in JOINT]
).T
MASS = M.body_mass.sum()
SOLES = [
    np.array([row.split()[1:] for row in open(ASSET / f"sole_{s}_hull.obj") if row.startswith("v ")], float)
    for s in SIDE
]
ARMS = [slice(19, 24), slice(24, 29)]
WRISTS = [f"LINK_WRIST_ROLL_{s}" for s in SIDE]
FEET = [f"LINK_FOOT_{s}" for s in SIDE]


def scene_kind(object_names):
    """Select contact geometry by ordered props, independently of the clip ID."""
    kinds = {(): "solo", ("basketball",): "basketball", ("carton", "table"): "box_lift"}
    names = tuple(object_names)
    if names not in kinds:
        raise ValueError(f"Unsupported props or prop order: {names}")
    return kinds[names]


def rotation(euler):
    return Rotation.from_euler("xyz", euler).as_matrix()


def continuous_quat(quat):
    """Keep signs continuous along time, including through full turns."""
    q = quat.copy()
    neg = (q[1:] * q[:-1]).sum(-1, keepdims=True) < 0
    q[1:] *= np.cumprod(np.where(neg, -1, 1), axis=0)
    return q


def pose_to_mj(q):
    return np.c_[q[:, :3], Rotation.from_euler("xyz", q[:, 3:6]).as_quat(scalar_first=True), q[:, 6:31]]


def fk(qpos):
    d = mj.MjData(M)
    n = len(qpos)
    p, r = np.empty((n, M.nbody - 1, 3)), np.empty((n, M.nbody - 1, 4))
    com = np.empty((n, 3))
    for t in range(n):
        d.qpos[:] = qpos[t]
        mj.mj_kinematics(M, d)
        mj.mj_comPos(M, d)
        p[t], r[t], com[t] = d.xpos[1:], d.xquat[1:, [1, 2, 3, 0]], d.subtree_com[1]
    return p, continuous_quat(r), com


def angular_velocity(quat):
    q = quat.reshape(len(quat), -1, 4)
    r0 = Rotation.from_quat(q[:-1].reshape(-1, 4))
    r1 = Rotation.from_quat(q[1:].reshape(-1, 4))
    w = (r1 * r0.inv()).as_rotvec().reshape(q.shape[0] - 1, -1, 3) * FPS
    return np.concatenate((w[:1], 0.5 * (w[1:] + w[:-1]), w[-1:])).reshape(quat.shape[:-1] + (3,))
