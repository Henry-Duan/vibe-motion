"""Numerical checks independent of the clip validation and rendering path."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from vibe.banded import Normal
from vibe.dynamics import WEIGHT, D, Q, rnea
from vibe.kinematics import Kinematics
from vibe.rig import LIMIT, WRISTS, M, pose_to_mj


def test_temporal_solver_against_dense_normal_system():
    n = 8
    rand = np.random.default_rng(1)
    system = Normal(n)
    rows = 13
    left, center, right = rand.normal(size=(3, n, rows, D))
    residual = rand.normal(size=(n, rows))
    jac = np.zeros((n, rows, n, D))
    for i in range(n):
        jac[i, :, max(i - 1, 0)] += left[i]
        jac[i, :, i] += center[i]
        jac[i, :, min(i + 1, n - 1)] += right[i]
    jac = jac.reshape(-1, n * D)
    hessian = jac.T @ jac
    gradient = jac.T @ residual.ravel()
    system.local("dyn", residual, [left, center, right])
    residual = rand.normal(size=(n - 3, D))
    jac = np.kron(np.diff(np.eye(n), n=3, axis=0), np.eye(D))
    hessian += jac.T @ jac
    gradient += jac.T @ residual.ravel()
    system.diag("jerk", residual, 1.0, coeffs=(-1, 3, -3, 1))
    dense = np.linalg.solve(hessian + np.eye(len(gradient)) * (1 + 1.0e-7), -gradient)
    np.testing.assert_allclose(gradient, system.g.ravel(), atol=1.0e-10)
    np.testing.assert_allclose(dense, system.solve(1).ravel(), atol=1.0e-10)


def test_arm_point_jacobian():
    rng = np.random.default_rng(12)
    poses = rng.normal(0, 0.5, (18, D))
    poses[:, 5] += np.linspace(-6.28, 0, len(poses))
    delta = rng.normal(size=poses.shape)
    eps = 1.0e-6
    k = Kinematics(poses)
    for name in WRISTS:
        pt = np.array([0.012, 0.004, -0.14])
        _, J = k.point(name, pt)
        pa = Kinematics(poses - eps * delta).point(name, pt)[0]
        pb = Kinematics(poses + eps * delta).point(name, pt)[0]
        np.testing.assert_allclose(
            (pb - pa) / (2 * eps), np.einsum("nij,nj->ni", J, delta[:, :Q]), atol=2.0e-8
        )


def test_inverse_dynamics_against_mujoco():
    rng = np.random.default_rng(42)
    n = 21
    q = rng.uniform(-0.4, 0.4, (n, Q))
    q[:, 2] += 1.0
    q[:, 6:] = rng.uniform(*LIMIT.T, size=(n, 25))
    v = rng.normal(size=(n, Q)) * 2
    a = rng.normal(size=(n, Q)) * 6
    inputs = np.c_[q, v, a, np.zeros((n, 21))]
    actual = np.array(rnea(True)(inputs.T)).T[:, :31] * WEIGHT
    state = mj.MjData(M)
    for i in range(n):
        state.qpos[:] = pose_to_mj(q[i : i + 1])[0]
        state.qvel[:] = v[i]
        state.qacc[:] = a[i]
        # Convert our world Euler derivatives to local free-joint angular rates.
        dt = 2.0e-5
        r = Rotation.from_euler(
            "xyz", [q[i, 3:6] + v[i, 3:6] * t + 0.5 * a[i, 3:6] * t * t for t in [-dt, 0, dt]]
        )
        w = (r[1].inv() * r[[0, 2]]).as_rotvec()
        state.qvel[3:6] = (w[1] - w[0]) / (2 * dt)
        state.qacc[3:6] = (w[1] + w[0]) / dt**2
        mj.mj_kinematics(M, state)
        mj.mj_comPos(M, state)
        mj.mj_comVel(M, state)
        expected = np.zeros(31)
        mj.mj_rne(M, state, 1, expected)
        expected[3:6] = r[1].apply(expected[3:6])
        np.testing.assert_allclose(actual[i], expected, atol=1.0e-4)
