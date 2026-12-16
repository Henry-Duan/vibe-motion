"""Contact-aware whole-trajectory fit with a block-banded Gauss–Newton system."""

import time

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from .banded import Normal
from .dynamics import WEIGHT, D, Q, inverse
from .kinematics import Kinematics, mv, norm, rot_error, row_dot, skew
from .rig import (
    ARMS,
    ASSET,
    EFFORT,
    FEET,
    FPS,
    LIMIT,
    RADIUS,
    SIDE,
    SIGN,
    SOLE_Z,
    SOLES,
    VEL,
    WRISTS,
    M,
    rotation,
)

data = np.load(ASSET / "contact.npz")
PALMS = [np.asarray(data["hand_" + s], float) for s in SIDE]
TREE = [cKDTree(p) for p in PALMS]
HULL = []
for palm in PALMS:
    from scipy.spatial import ConvexHull

    HULL.append(palm[ConvexHull(palm).vertices])


def neutral(s):
    """Close a cyclic step at a single stance that satisfies both sole targets."""
    import mujoco as mj
    from scipy.optimize import least_squares

    from .rig import pose_to_mj

    state = mj.MjData(M)
    q = s.ref[0].copy()
    feet = s.feet[0]

    def error(legs):
        q[6:18] = legs
        state.qpos[:] = pose_to_mj(q[None])[0]
        mj.mj_kinematics(M, state)
        rows = []
        for name, target in zip(FEET, feet):
            body = state.body(name)
            rows.extend(body.xpos - target[:3])
            rows.extend(rot_error(body.xmat.reshape(1, 3, 3), rotation(target[None, 3:]))[0])
        return np.asarray(rows)

    fit = least_squares(error, q[6:18].copy(), bounds=tuple(LIMIT[:12].T))
    assert np.max(np.abs(error(fit.x))) < 1.0e-7
    return q


def prior(s, x, sys, level):
    q = x[:, :Q]
    sys.diag("pose", q - s.ref, s.weights)
    if s.loop:
        edge = np.minimum(s.t, s.n - 1 - s.t)
        w = np.where(edge == 0, 90 + level * 60000, 60 * np.maximum(0, 1 - edge / 7) ** 2)
        sys.diag("loop", q - s.neutral, w[:, None])
    # Temporal regularity without postfiltering planted feet or hand contacts.
    for order, coeffs, scales in [
        (1, (-1, 1), [2, 2, 1.2, 5, 5, 6] + 12 * [8] + [7] + 10 * [10] + [7, 7]),
        (2, (1, -2, 1), [9, 9, 7, 39, 40, 51] + 12 * [75] + [67] + 10 * [95] + [63, 64]),
        (
            3,
            (-1, 3, -3, 1),
            [130, 130, 115, 580, 580, 720] + 12 * [1300] + [1100] + 10 * [1900] + [970, 1020],
        ),
    ]:
        w = FPS**order / np.array(scales, float)
        delta = np.diff(q, n=order, axis=0)
        sys.diag("smooth", delta, w, coeffs=coeffs)
    dv = np.diff(q, axis=0)
    # Nearly stationary first and last frames.
    end = np.zeros((s.n - 1, 1))
    end[[0, -1]] = FPS * 10
    end[[1, -2]] = FPS * 1.5
    sys.diag("rest", dv, end, coeffs=(-1, 1))
    hi = np.minimum(0.04, (LIMIT[:, 1] - LIMIT[:, 0]) * 0.019)
    low = LIMIT[:, 0] + hi
    high = LIMIT[:, 1] - hi
    err = q[:, 6:] - np.clip(q[:, 6:], low, high)
    sys.diag("limits", err, (np.abs(err) > 0) * (70 + level * 7000), 6)
    vmax = VEL * 0.86 / FPS
    over = dv[:, 6:] - np.clip(dv[:, 6:], -vmax, vmax)
    sys.diag("speed", over, (np.abs(over) > 0) * (50 + level * 1600), 6, (-1, 1))


def legs(s, k, sys, level):
    for i, name in enumerate(FEET):
        p, R = k.frame(name)
        J = k.jac(name, p)
        jw = k.jw(name)
        t = s.feet[:, i]
        a = s.planted[:, i]
        sys.add("plant", p - t[:, :3], J, np.where(a, 650 + level * 150000, 0.0)[:, None])
        sys.add("swing", p - t[:, :3], J, np.where(a, 0.0, 100.0)[:, None])
        err = rot_error(R, rotation(t[:, 3:6]))
        sys.add("sole_R", err, jw, np.where(a, 190 + level * 40000, 34.0)[:, None])
        # Prevent the toe or heel grazing the floor even when the sole is tilted.
        vals = R[:, 2] @ SOLES[i].T
        local = SOLES[i][vals.argmin(1)]
        foot, jac = k.point(name, local)
        zmin = np.minimum(0.008, np.maximum(0, t[:, 2] - SOLE_Z) * 0.20)
        sep = foot[:, 2] - zmin
        sys.add("floor", np.minimum(sep, 0), jac[:, 2], ((~a) & (sep < 0))[:, None] * (300 + level * 25000))


def flowing_arm(k, sys, name):
    """Keep the free hand from flicking between nearby dribble targets."""
    p, j = k.point(name, np.array([0.028, 0.0, -0.146]))
    v = np.zeros_like(p)
    v[:-1] = (p[1:] - p[:-1]) * FPS
    speed = norm(v)
    axis = v / np.maximum(speed[:, None], 1.0e-6)
    active = speed > 4.05
    a = np.zeros_like(p)
    a[1:-1] = np.diff(p, n=2, axis=0) * FPS**2
    # Three blocks couple each palm to its positions one sample either way.
    left = np.zeros((k.n, 4, D))
    center = left.copy()
    right = left.copy()
    w = FPS**2 / 47.0
    left[1:-1, :3, :Q] = j[:-2] * w
    right[1:-1, :3, :Q] = j[2:] * w
    center[1:-1, :3, :Q] = -2 * j[1:-1] * w
    u = axis * active[:, None] * FPS * 1.6
    center[:, 3, :Q] = -row_dot(u, j)
    right[:-1, 3, :Q] = row_dot(u[:-1], j[1:])
    residual = np.c_[a / 47.0, np.maximum(0, speed - 4.05) * 1.6]
    sys.local("arm_smooth", residual, (left, center, right))


def hands(s, k, sys, level):
    if not s.object_names:
        return
    ball = s.kind == "basketball"
    obj = s.objects[:, 0, :]
    for i, name in enumerate(WRISTS):
        sign = SIGN[i]
        p, R = k.frame(name)
        jw = k.jw(name)
        j = k.jac(name, p)
        mask = s.hand[:, i]
        pt, J = k.point(name, s.local[:, i])
        sys.add("reach", pt - s.goals[:, i], J, s.goal_weight[:, i, None])
        outside = sign * R[:, :, 1]
        if not ball:
            # A common supporting plane of the locked palm, index and middle
            # fingertips. This produces a three-point grip on each flat side.
            grip = R @ np.array([-0.013319, sign * 0.991256, 0.131278])
            outside = grip
        sys.add(
            "palm",
            outside - s.normals[:, i],
            -skew(outside) @ jw,
            s.normal_weight[:, i, None] + (0 if ball else level * 2300 * mask[:, None]),
        )
        # Actual mesh witness in the locked hand frame. The nearest vertex is
        # refreshed at each iteration, including during release and approach.
        if ball:
            flowing_arm(k, sys, name)
            # The post-throw shoulder groove keeps the fingers by the belt.
            tip, j_tip = k.point("LINK_MIDDLE_TIP_" + SIDE[i], np.zeros(3))
            rest, j_rest = k.point("LINK_WAIST_YAW", np.array([0.211, sign * 0.132, -0.122]))
            sys.add("tuck", tip - rest, j_tip - j_rest, s.tuck[:, None])
            c = mv(R.transpose(0, 2, 1), obj - p)
            dist, ids = TREE[i].query(c)
            local = PALMS[i][ids].copy()
            if level >= 0.12:
                # Resolve the final submillimetre gap against the whole mesh.
                from .surface import hand_mesh, nearest

                near = (dist < RADIUS + 0.018) | mask
                local[near] = nearest(hand_mesh(i), c[near])
                dist[near] = norm(local[near] - c[near])
            w, jac = k.point(name, local)
            normal = (w - obj) / np.maximum(dist[:, None], 1e-7)
            gap = dist - RADIUS
            derivative = row_dot(normal, jac)
            # Encourage a contact on the inner face of the palm.
            jrel = R.transpose(0, 2, 1) @ (skew(obj - p) @ jw - j)
            target = s.local[:, i].copy()
            target[:, 1] = -sign * (RADIUS + 0.020)
            sys.add(
                "pad",
                c - target,
                jrel,
                mask[:, None] * (np.array([47.0, 80.0, 34.0]) if level else np.array([60.0, 138.0, 56.0])),
            )
            free_margin = np.minimum(0.012, 0.0015 * distance_transform_edt(~mask) ** 2)
        else:
            corners = HULL[i]
            w0 = sign * R[:, 1] @ corners.T
            ids = w0.argmin(1)
            w, jac = k.point(name, corners[ids])
            gap = sign * (w[:, 1] - obj[:, 1]) - s.sizes[0, 1] / 2
            derivative = sign * jac[:, 1]
            free_margin = np.minimum(0.015, 0.00012 * distance_transform_edt(~mask) ** 2)
            # Prevent palm rotation and tangential slip after clamping.
            # A locked 5-axis arm needs the trunk to participate in this hold.
            hold = level * 42000 * mask[:, None]
            sys.add("grip_xz", (pt - s.goals[:, i])[:, ::2], J[:, ::2], hold)
            long_axis = R[:, :, 2]
            sys.add("grip_angle", long_axis[:, 2] - s.hand_pitch, -(skew(long_axis) @ jw)[:, 2], 0.19 * hold)
            # Hands should be level and approach the exposed sides of the carton.
            reach = s.goal_weight[:, i] > 20
            min_z = s.objects[:, 1, 2] + s.sizes[1, 2] / 2 + 0.008
            low, lj = k.point(name, corners[(R[:, 2] @ corners.T).argmin(1)])
            z = low[:, 2] - min_z
            active = (low[:, 0] > s.objects[:, 1, 0] - s.sizes[1, 0] / 2 - 0.04) & (z < 0)
            sys.add("table", np.minimum(z, 0), lj[:, 2], active[:, None] * (500 + level * 20000))
            free_margin = np.where(reach, free_margin, -1)
        sys.add("touch", gap, derivative, mask[:, None] * ((60 if ball else 310) + level * 62000))
        close = (gap < free_margin) & (~mask)
        sys.add(
            "release", np.minimum(gap - free_margin, 0), derivative, close[:, None] * (185 + level * 10000)
        )


def equilibrium(s, x, sys, level, torques):
    val, jac = inverse(x, s.loads, torques)
    residual = val[:, :6]
    w = 38 + 15000 * level
    sys.record("balance", residual, w)
    if torques:
        max_torque = 0.88 * EFFORT / WEIGHT
        v = val[:, 6:]
        err = v - np.clip(v, -max_torque, max_torque)
        sys.record("effort", err, 400)
        act = err != 0
        # Only assemble active effort constraints for each frame.
        count = int(act.sum(1).max())
        if count:
            i, h = np.nonzero(act)
            a = act.cumsum(1)[i, h] - 1
            extra = np.zeros((s.n, count))
            d = np.zeros((s.n, count, jac.shape[-1]))
            extra[i, a] = err[i, h]
            d[i, a] = jac[i, 6 + h]
            residual = np.concatenate([residual, extra], axis=1)
            jac = np.concatenate([jac[:, :6], d], axis=1)
        else:
            jac = jac[:, :6]
    weights = np.full((1, residual.shape[1]), w)
    weights[:, 6:] = 100 + level * 18000
    jac *= weights[:, :, None]
    left = np.zeros((s.n, residual.shape[1], D))
    r = left.copy()
    c = left.copy()
    v = jac[:, :, Q : 2 * Q] * (FPS / 2)
    a = jac[:, :, 2 * Q : 3 * Q] * FPS**2
    left[:, :, :Q] = a - v
    r[:, :, :Q] = a + v
    c[:, :, :Q] = jac[:, :, :Q] - 2 * a
    c[:, :, Q:] = jac[:, :, 3 * Q :]
    sys.local("rne", residual * weights, [left, c, r])


def support(s, x, sys, level):
    # Octagonal friction cone and a CoP rectangle inside each actual sole.
    cone = np.arange(8) * np.pi / 4
    A = np.array(
        [[np.cos(u), np.sin(u), -s.ground_mu * 0.92, 0, 0, 0] for u in cone]
        + [
            [0, 0, -1, 0, 0, 0],
            [0, 0, -0.039, 1, 0, 0],
            [0, 0, -0.039, -1, 0, 0],
            [0, 0, -0.069, 0, 1, 0],
            [0, 0, -0.101, 0, -1, 0],
            [0, 0, -0.038, 0, 0, 1],
            [0, 0, -0.038, 0, 0, -1],
        ]
    )
    for i in range(2):
        b = Q + 6 * i
        u = x[:, b : b + 6]
        foot = s.feet[:, i]
        active = s.planted[:, i]
        to_local = np.zeros((s.n, 6, 6))
        to_local[:, :3, :3] = to_local[:, 3:, 3:] = rotation(foot[:, 3:]).transpose(0, 2, 1)
        local = mv(to_local, u)
        # Prefer smoothly distributed forces with a centered pressure point.
        err = local.copy()
        err[:, 4] += 0.016 * err[:, 2]
        J = to_local.copy()
        J[:, 4] += 0.016 * J[:, 2]
        sys.add("ground", err, J, np.array([2, 2, 0.58, 16, 9, 19]), b)
        sys.diag("air", u, (~active)[:, None] * (600 + level * 300000), b)
        cone_error = local @ A.T
        sys.add(
            "cone",
            np.maximum(0, cone_error),
            A @ to_local,
            (cone_error > 0) * active[:, None] * (85 + level * 17000),
            b,
        )
        for order, coef, weight in [
            (1, (-1, 1), [6, 6, 5, 20, 20, 25]),
            (2, (1, -2, 1), [7, 7, 7, 35, 35, 42]),
        ]:
            sys.diag("pressure", np.diff(u, n=order, axis=0), np.asarray(weight), b, coef)


def seat_ball(s, x):
    """Close any last submillimetre mesh residual with arm-only Jacobians.

    A nearest-triangle switch near a fingertip can leave a small residual
    after the last coupled solve. Do not move the ball, feet or floating base.
    """
    from .surface import hand_mesh, nearest

    before = x[:, 19:29].copy()
    for _ in range(4):
        k = Kinematics(x)
        largest = 0.0
        for i, name in enumerate(WRISTS):
            use = s.hand[:, i]
            if not use.any():
                continue
            p, r = k.frame(name)
            obj = s.objects[:, 0]
            c = mv(r[use].transpose(0, 2, 1), obj[use] - p[use])
            local = nearest(hand_mesh(i), c)
            gap = norm(local - c) - RADIUS
            largest = max(largest, abs(gap).max())
            normal = mv(r[use], local - c) / (gap + RADIUS)[:, None]
            world = p.copy()
            world[use] += mv(r[use], local)
            jac = k.jac(name, world)[use, :, ARMS[i]]
            j = row_dot(normal, jac)
            x[use, ARMS[i]] -= gap[:, None] * j / (np.sum(j * j, axis=1, keepdims=True) + 1.0e-10)
        if largest < 1.0e-8:
            break
    assert np.max(abs(before - x[:, 19:29])) < 0.001


def solve(s, *, initial=None, schedule=None, verbose=True, extra=None):
    if schedule is None:
        schedule = [0.0] * 9 + [0.003] * 8 + [0.02] * 8 + [0.12] * 18 + [1.0] * 28 + [3.0] * 12
    x = s.initial() if initial is None else initial.copy()
    if s.loop:
        s.neutral = neutral(s)
    with threadpool_limits(limits=1):
        for it, level in enumerate(schedule):
            ts = time.monotonic()
            k = Kinematics(x)
            sys = Normal(s.n)
            prior(s, x, sys, level)
            legs(s, k, sys, level)
            hands(s, k, sys, level)
            if extra is not None:
                extra(s, k, sys, level)
            support(s, x, sys, level)
            if it >= 2 or initial is not None:
                equilibrium(s, x, sys, level, torques=(level >= 0.003))
            damp = ([10.0, 5.0, 2.5, 2.0][min(it, 3)] if initial is None else 2.0) + 300 * level**0.66
            dx = sys.solve(np.array([8.0, 8.0, 8.0] + 28 * [1.0] + 12 * [0.5]) * damp)
            # Use a common step within each pose for the first few large rotations.
            scale = np.maximum(1, np.max(np.abs(dx[:, :Q]) / np.array([0.14] * 3 + [0.50] * 28), axis=1))
            x += dx / scale[:, None]
            if verbose:
                ci = " ".join(
                    f"{key}={v:.2g}"
                    for key, v in sys.maxima.items()
                    if key
                    in (
                        "limits",
                        "plant",
                        "sole_R",
                        "touch",
                        "balance",
                        "cone",
                        "effort",
                        "collision",
                        "ballgap",
                        "speed",
                    )
                )
                print(
                    f"{it:2} {level:.3f} dt={time.monotonic() - ts:.2f} cost={sum(sys.costs.values()):.1f} "
                    f"dx={np.max(abs(dx[:, :Q])):.3g} " + ci,
                    flush=True,
                )
        if s.kind == "basketball":
            seat_ball(s, x)
    return x
