"""World-space recursive Newton–Euler inverse dynamics, differentiated by CasADi.

The optimizer uses normalized foot wrenches, about the ground point vertically
below each ankle. External loads are the force the hands must exert on the prop.
"""

from functools import lru_cache

import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation

from .rig import FEET, FPS, MASS, WRISTS, G, M

Q = 31
D = Q + 12
WEIGHT = MASS * G


def axis_rotation(axis, angle):
    k = ca.skew(axis)
    return ca.SX.eye(3) + ca.sin(angle) * k + (1 - ca.cos(angle)) * ca.mtimes(k, k)


@lru_cache(maxsize=2)
def rnea(torques=False):
    q, v, a = (ca.SX.sym(c, Q) for c in "qva")
    u = ca.SX.sym("wrench", 12)
    load = ca.SX.sym("load", 9)  # world position, left and right contributions
    p, R, omega, alpha, acc, F, T, axes = ({} for _ in range(8))
    feet = [M.body(name).id for name in FEET]
    hands = [M.body(name).id for name in WRISTS]
    for i in range(1, M.nbody):
        j = M.body_parentid[i]
        k = M.body_jntadr[i]
        if i == 1:
            p[i] = q[:3]
            R[i] = ca.SX.eye(3)
            omega[i] = ca.SX.zeros(3)
            alpha[i] = ca.SX.zeros(3)
            acc[i] = a[:3] + ca.DM([0, 0, G])
            for idx in (5, 4, 3):
                axis = ca.DM.eye(3)[:, idx - 3]
                n = R[i] @ axis
                alpha[i] += a[idx] * n + v[idx] * ca.cross(omega[i], n)
                omega[i] += v[idx] * n
                R[i] = R[i] @ axis_rotation(axis, q[idx])
        else:
            delta = R[j] @ ca.DM(M.body_pos[i])
            p[i] = p[j] + delta
            acc[i] = acc[j] + ca.cross(alpha[j], delta) + ca.cross(omega[j], ca.cross(omega[j], delta))
            assert np.allclose(M.body_quat[i], [1, 0, 0, 0])
            if k >= 1:
                h = 5 + k
                axis = ca.DM(M.jnt_axis[k])
                axes[i] = R[j] @ axis
                R[i] = R[j] @ axis_rotation(axis, q[h])
                omega[i] = omega[j] + v[h] * axes[i]
                alpha[i] = alpha[j] + a[h] * axes[i] + v[h] * ca.cross(omega[j], axes[i])
            else:
                R[i], omega[i], alpha[i] = R[j], omega[j], alpha[j]
        r = R[i] @ ca.DM(M.body_ipos[i])
        f = M.body_mass[i] * (acc[i] + ca.cross(alpha[i], r) + ca.cross(omega[i], ca.cross(omega[i], r)))
        A = Rotation.from_quat(M.body_iquat[i], scalar_first=True).as_matrix()
        inertia = R[i] @ ca.DM(A @ np.diag(M.body_inertia[i]) @ A.T) @ R[i].T
        t = inertia @ alpha[i] + ca.cross(omega[i], inertia @ omega[i]) + ca.cross(r, f)
        if i in feet:
            start = 6 * feet.index(i)
            reaction = WEIGHT * u[start : start + 3]
            f -= reaction
            t -= WEIGHT * u[start + 3 : start + 6] + ca.cross(ca.vertcat(0, 0, -p[i][2]), reaction)
        if i in hands:
            start = 3 * (1 + hands.index(i))
            hand_force = load[start : start + 3]
            f += hand_force
            t += ca.cross(load[:3] - p[i], hand_force)
        F[i], T[i] = f, t
    torque = [None] * 25
    for i in reversed(range(2, M.nbody)):
        if i in axes:
            torque[M.body_jntadr[i] - 1] = ca.dot(T[i], axes[i])
        j = M.body_parentid[i]
        F[j] += F[i]
        T[j] += T[i] + ca.cross(p[i] - p[j], F[i])
    y = ca.vertcat(F[1] / WEIGHT, T[1] / WEIGHT, *([t / WEIGHT for t in torque] if torques else []))
    x = ca.vertcat(q, v, a, u)
    return ca.Function(
        "rnea", [ca.vertcat(x, load)], [ca.vertcat(y, ca.vec(ca.densify(ca.jacobian(y, x))))], {"cse": True}
    )


def derivative(q):
    ext = np.pad(q, ((1, 1), (0, 0)), mode="edge")
    return (ext[2:] - ext[:-2]) * (FPS / 2), np.diff(ext, n=2, axis=0) * FPS**2


def inverse(x, loads, torques=False):
    f = rnea(torques)
    q = x[:, :Q]
    v, a = derivative(q)
    z = np.asarray(f(np.c_[q, v, a, x[:, Q:], loads].T)).T
    rows = 31 if torques else 6
    return z[:, :rows], z[:, rows:].reshape(len(x), -1, rows).swapaxes(1, 2)
