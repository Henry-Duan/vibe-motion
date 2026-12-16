"""Vectorized world-frame point and rotation Jacobians on the actual MJCF."""

import numpy as np
from scipy.spatial.transform import Rotation

from .rig import BODY, M, mj, pose_to_mj, rotation


def skew(v):
    x, y, z = v.T
    o = np.zeros_like(x)
    return np.stack([o, -z, y, z, o, -x, -y, x, o], axis=1).reshape(-1, 3, 3)


def mv(a, b):
    return (a @ b[:, :, None])[:, :, 0]


def row_dot(v, J):
    return (v[:, None, :] @ J)[:, 0]


def norm(v):
    return np.linalg.norm(v, axis=-1)


def rot_error(R, target):
    return Rotation.from_matrix(R @ target.swapaxes(1, 2)).as_rotvec()


def ancestry():
    chains = {}
    for n in BODY:
        j = M.body(n).id
        ancestors = []
        while j > 1:
            idx = M.body_jntadr[j]
            if idx > 0:
                ancestors.append(idx + 2)
            j = M.body_parentid[j]
        chains[n] = [0, 1, 2, *reversed(ancestors)]
    return chains


CHAIN = ancestry()


class Kinematics:
    def __init__(self, x):
        self.n = len(x)
        self.qpos = pose_to_mj(x[:, :31])
        self.p = np.empty((self.n, M.nbody, 3))
        self.r = np.empty((self.n, M.nbody, 3, 3))
        self.axis = np.empty((self.n, 28, 3))
        self.anchor = np.empty((self.n, 28, 3))
        self.axis[:, :3] = 0
        self.axis[:, 2, 2] = 1
        self.axis[:, 1, :2] = np.stack([-np.sin(x[:, 5]), np.cos(x[:, 5])], axis=1)
        self.axis[:, 0] = rotation(x[:, 3:6])[:, :, 0]
        self.anchor[:, :3] = x[:, None, :3]
        d = mj.MjData(M)
        for t, q in enumerate(self.qpos):
            d.qpos[:] = q
            mj.mj_kinematics(M, d)
            self.p[t] = d.xpos
            self.r[t] = d.xmat.reshape(-1, 3, 3)
            self.axis[t, 3:] = d.xaxis[1:]
            self.anchor[t, 3:] = d.xanchor[1:]
        self.angular = {}

    def frame(self, name):
        i = M.body(name).id
        return self.p[:, i], self.r[:, i]

    def jw(self, name):
        if name not in self.angular:
            j = np.zeros((self.n, 3, 31))
            c = np.array(CHAIN[name])
            j[:, :, c + 3] = self.axis[:, c].swapaxes(1, 2)
            self.angular[name] = j
        return self.angular[name]

    def jac(self, name, world):
        c = np.array(CHAIN[name])
        J = np.zeros((self.n, 3, 31))
        J[:, :, :3] = np.eye(3)
        J[:, :, c + 3] = np.cross(self.axis[:, c], world[:, None] - self.anchor[:, c]).swapaxes(1, 2)
        return J

    def point(self, name, local):
        p, R = self.frame(name)
        w = p + (R @ local if np.ndim(local) == 1 else mv(R, local))
        return w, self.jac(name, w)
