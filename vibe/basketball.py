"""Basketball sequence retimed from a video reference for the T800 Pro.

All paths are authored in metres in T800 Pro's world, facing +X. The six
crossovers alternate a low split step with a higher receiving accent. Each
impact has its own pre-impact velocity and an actual ballistic flight.
"""

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from .rig import ARMS, FPS, RADIUS, SIGN, G, continuous_quat
from .score import Score, step, unit

# Frame, impact XY, horizontal velocity, incoming vertical speed, frames
# before/after impact in free flight, outgoing vertical speed. +Y is left.
BOUNCES = [
    (48, 0.285, -0.472, 0.04, -0.16, 5.3906, 9, 13, 4.6644),
    (91, 0.186, 0.002, -0.37, 1.91, 5.1247, 9, 12, 4.4351),
    (130, 0.186, -0.002, -0.37, -1.96, 5.1400, 9, 12, 4.4618),
    (173, 0.186, 0.002, -0.36, 2.08, 4.6802, 9, 10, 4.0428),
    (207, 0.405, 0.002, -0.05, -2.10, 4.8211, 8, 10, 4.1893),
    (241, 0.286, -0.493, 0.01, -0.08, 5.3390, 8, 12, 4.6756),
    (286, 0.186, 0.002, -0.38, 1.93, 5.0935, 9, 12, 4.4169),
    (325, 0.186, -0.002, -0.38, -1.95, 5.2505, 9, 13, 4.5674),
    (370, 0.385, -0.303, 0.16, 0.78, 4.6616, 11, 15, 3.985),
]


def parabola(s, f, px, py, vx, vy, vz, pre, post, up=None):
    """Continuous free flight with only the vertical velocity jumping at the floor."""
    if up is None:
        up = 0.835 * vz
    t = np.arange(-pre, post + 1) / FPS
    s.objects[f - pre : f + post + 1, 0] = np.c_[
        px + t * vx, py + t * vy, RADIUS + np.where(t < 0, -vz, up) * t - 0.5 * G * t * t
    ]
    s.prop_floor[f] = True
    return (f - pre, np.array([vx, vy, -vz + G * pre / FPS])), (
        f + post,
        np.array([vx, vy, up - G * post / FPS]),
    )


def bridge(s, left, right, mid=()):
    """Join flights inside a contact window. Knots contain frame, XYZ and velocity."""
    a, va = left
    b, vb = right
    rows = np.array([[a, *s.objects[a, 0], *va], *mid, [b, *s.objects[b, 0], *vb]])
    curve = CubicHermiteSpline(rows[:, 0], rows[:, 1:4], rows[:, 4:] / FPS)
    s.objects[a : b + 1, 0] = curve(np.arange(a, b + 1))


def press(s, left, right):
    """Impulse of a downward hand press with a soft catch and a late release.

    The two velocity boundary conditions determine the impulse and its first
    moment. A nonnegative beta density supplies this pressure between knots.
    """
    from scipy.special import betainc

    (a, va), (b, vb) = left, right
    bridge(s, left, right)
    u = np.linspace(0, 1, b - a + 1)
    h = (b - a) / FPS
    z = s.objects[a : b + 1, 0, 2]
    free = z[0] + va[2] * u * h - 0.5 * G * (u * h) ** 2
    impulse = va[2] - vb[2] - G * h
    center = 1 - (free[-1] - z[-1]) / (impulse * h)
    assert impulse > 0 and 0.5 < center < 0.9
    beta = 1.5
    alpha = beta * center / (1 - center)
    drop = h * impulse * (u * betainc(alpha, beta, u) - center * betainc(alpha + 1, beta, u))
    z[:] = free - drop


def touch(s, i, a, b, normal, strength=31.0, orient=5.0):
    t = np.arange(a, b + 1)
    n = np.broadcast_to(normal, (len(t), 3))
    s.hand[t, i] = True
    s.normals[t, i] = unit(n)
    s.goal_weight[t, i] = strength
    s.normal_weight[t, i] = orient
    s.weights[a : b + 1, ARMS[i]] *= 0.38


def bilateral(s, a, b, heading=0, strength=36.0):
    h = np.broadcast_to(np.asarray(heading), (b + 1 - a,))
    for i, sign in enumerate(SIGN):
        touch(s, i, a, b, np.c_[-sign * np.sin(h), sign * np.cos(h), np.zeros_like(h) - 0.14], strength, 6.0)


def dribble(s):
    ball = s.objects[:, 0]
    flights = [parabola(s, *hit) for hit in BOUNCES]
    ball[0] = [0.347, -0.09, 1.021]
    bridge(
        s,
        (0, np.zeros(3)),
        flights[0][0],
        [
            [9, 0.347, -0.091, 1.022, 0, -0.02, 0.02],
            [19, 0.327, -0.207, 1.091, -0.11, -0.78, 0.33],
            [29, 0.285, -0.400, 1.137, -0.10, -0.65, -0.27],
        ],
    )
    bilateral(s, 0, 18, -0.18)
    k = np.arange(19, 40)
    m = step(k, 18, 33)
    touch(s, 1, 19, 39, np.c_[m * -0.035 - 0.18, -1 + 0.84 * m, -0.14 + 1.12 * m], 30.0)
    # Receive on the outside edge of a pronated hand, press down, release.
    for j, i in enumerate([1, 0, 1, 0, 1, 1, 0, 1]):
        a = flights[j][1]
        b = flights[j + 1][0]
        press(s, a, b)
        u = np.linspace(0, 1, b[0] - a[0] + 1)
        tilt = 0.93 if j in [1, 2, 3, 6] else 0.68
        touch(
            s,
            i,
            a[0],
            b[0],
            np.c_[-0.06 - 0.21 * u, SIGN[i] * (tilt - 0.36 * u + 0.12 * np.sin(np.pi * u)), 0.52 + 0.41 * u],
            36.0,
            6.0,
        )
    ball[406] = [0.36, -0.032, 1.05]
    bridge(s, flights[-1][1], (406, [0.0, -0.28, 0.6]), [[393, 0.421, -0.074, 1.036, -0.185, 0.56, -0.2]])
    touch(s, 1, 385, 391, [-0.10, -0.93, 0.32])
    bilateral(s, 392, 406)
    return flights


def footwork(s, turn_l=(), turn_r=()):
    # Split steps leave an open diagonal channel beside the forward shin.
    left_steps = [
        (70, 88, 0.34, 0.185, 8, 0.077, 18),
        (100, 119, -0.205, 0.215, 14, 0.095, 20),
        (149, 169, 0.34, 0.185, 10, 0.093, 16),
        (182, 199, 0.008, 0.216, 13, 0.077, 16),
        (228, 244, 0.072, 0.167, 7, 0.048, 12),
        (261, 282, 0.34, 0.185, 8, 0.105, 18),
        (295, 314, -0.205, 0.215, 14, 0.084, 19),
        (346, 367, 0.105, 0.208, 11, 0.088, 16),
        (386, 404, 0.02, 0.232, 14, 0.05, 13),
    ]
    right_steps = [
        (50, 68, -0.205, -0.215, -15, 0.073, 14),
        (110, 128, 0.34, -0.185, -9, 0.101, 18),
        (139, 158, -0.205, -0.215, -14, 0.093, 18),
        (193, 208, 0.095, -0.187, -7, 0.064, 14),
        (249, 268, -0.205, -0.215, -14, 0.073, 15),
        (304, 323, 0.34, -0.185, -10, 0.105, 20),
        (335, 356, -0.132, -0.17, -19, 0.066, 14),
        (373, 391, -0.061, -0.237, -14, 0.064, 12),
    ]
    s.steps(0, (0.016, 0.155, 9), left_steps + list(turn_l))
    s.steps(1, (-0.052, -0.163, -13), right_steps + list(turn_r))


def opening(s, body_end=(), left_end=(), right_end=()):
    s.body(
        [
            [0, 0, 0, 0.988, 1, 5, -8, -6, 2, 12],
            [9, 0, 0, 0.988, 1, 5, -8, -6, 2, 12],
            [23, -0.02, -0.03, 0.95, 6, 9, -12, -12, -4, 21],
            [34, -0.05, -0.053, 0.968, 7, 4, -6, -7, -4, 7],
            [48, -0.06, -0.04, 0.922, 11, 17, -2, 6, 11, -9],
            [62, -0.07, -0.026, 0.981, 2, 2, 1, 3, -2, -5],
            [73, -0.04, -0.075, 0.957, -4, -3, 5, 4, -7, -8],
            [80, 0.012, -0.04, 0.920, 4, 9, 3, 7, -4, -13],
            [92, 0.064, 0.01, 0.85, 3, 29, -12, 4, -15, 14],
            [105, 0.05, 0.045, 0.91, -10, 20, -8, -4, -11, 16],
            [114, 0.042, 0.054, 0.932, -14, 11, -6, -3, -7, 9],
            [130, 0.064, -0.01, 0.843, -3, 30, 12, -5, -14, -11],
            [144, 0.042, -0.047, 0.917, 8, 21, 9, 3, -10, -11],
            [155, 0.038, -0.065, 0.95, 13, 8, 6, 6, -12, -11],
            [162, 0.031, -0.024, 0.93, 4, 11, -4, 7, -10, -6],
            [173, 0.064, 0.016, 0.839, 3, 30, -12, 4, -15, 13],
            [188, 0.055, 0.055, 0.903, -11, 22, -4, -2, -14, 10],
            [197, 0.008, 0.026, 0.916, -8, 19, 2, -10, -14, 8],
            [207, 0.026, -0.009, 0.897, 2, 23, 9, -10, -10, 8],
            [224, 0.025, -0.07, 0.927, 12, 12, 8, 6, -11, -16],
            [241, -0.02, -0.085, 0.901, 16, 17, -7, 13, -14, -9],
            [254, -0.032, -0.044, 0.949, 7, 7, -5, 7, -8, 1],
            [267, -0.056, -0.066, 0.974, -5, -3, 7, 3, -8, -13],
            [278, 0.027, -0.029, 0.911, 8, 13, 2, 8, -9, -11],
            [286, 0.06, 0.018, 0.846, 4, 29, -14, 3, -18, 14],
            [301, 0.055, 0.052, 0.916, -12, 17, -9, -3, -11, 13],
            [309, 0.05, 0.057, 0.939, -10, 8, -4, -6, -6, 10],
            [325, 0.068, -0.009, 0.841, -3, 29, 12, -4, -18, -12],
            [341, 0.05, -0.054, 0.94, 9, 15, 8, 2, -5, -12],
            [351, -0.028, -0.06, 0.981, 4, 1, 4, 5, -4, -7],
            [370, 0.01, -0.026, 0.914, 8, 14, -13, -5, 13, 9],
            [385, 0.03, 0.012, 0.946, 3, 9, -10, -4, 10, 10],
            [395, 0.014, 0, 0.978, 0, 4, -4, -2, 4, 4],
            [406, -0.01, 0.0, 0.955, 0, 7, 0, 1, 5, 0],
            *body_end,
        ],
        blur=1.9,
    )
    # Mirrored shoulder rolls, inward shoulder yaws, flexion and pronation.
    s.arm(
        0,
        [
            [0, 6, 14, -34, -78, -9],
            [18, -3, 23, -40, -72, -13],
            [36, -9, 21, -44, -91, -22],
            [51, -6, 22, -41, -101, -19],
            [68, -12, 52, -33, -103, -34],
            [76, 22, 55, -4, -67, -40],
            [89, 17, 27, 6, -28, -59],
            [105, 11, 36, -2, -46, -80],
            [116, 10, 42, -7, -49, -83],
            [130, -3, 16, -17, -29, -57],
            [146, 13, 19, -35, -67, -27],
            [157, 23, 58, 3, -48, -36],
            [175, 12, 22, -3, -32, -53],
            [189, 9, 33, -12, -45, -78],
            [206, -4, 13, -24, -36, -59],
            [222, 16, 12, -15, -37, -28],
            [242, 21, 52, -11, -44, -16],
            [266, -7, 62, -21, -104, -35],
            [284, 16, 19, 7, -30, -58],
            [305, 10, 41, -6, -46, -85],
            [325, -8, 17, -19, -27, -61],
            [339, 12, 25, -25, -45, -41],
            [352, -14, 25, -27, -94, -15],
            [367, 29, 42, -3, -30, -6],
            [380, 11, 17, -12, -37, -6],
            [395, 4, 16, -30, -66, -12],
            [406, 8, 13, -26, -83, -10],
            *left_end,
        ],
    )
    s.arm(
        1,
        [
            [0, 9, 12, -15, -87, -5],
            [17, 2, 19, -12, -81, -20],
            [34, 8, 25, -18, -60, -79],
            [48, -3, 23, 4, -32, -64],
            [65, 4, 33, -5, -79, -83],
            [77, 6, 51, -7, -59, -91],
            [91, -8, 14, -21, -31, -66],
            [107, 23, 48, 4, -26, -37],
            [118, 26, 52, 4, -32, -36],
            [130, 14, 21, 2, -32, -61],
            [146, 10, 40, -5, -43, -80],
            [157, 6, 49, -5, -58, -85],
            [173, -9, 13, -14, -32, -59],
            [187, 13, 17, -9, -30, -29],
            [205, -6, 18, -11, -38, -64],
            [222, 7, 30, -2, -62, -81],
            [241, -11, 20, 6, -29, -63],
            [256, 16, 32, -4, -64, -75],
            [268, 0, 51, -4, -71, -90],
            [286, -9, 14, -16, -32, -70],
            [306, 16, 46, -6, -37, -37],
            [325, 19, 19, 7, -27, -65],
            [341, 12, 39, -6, -71, -79],
            [352, 6, 40, -26, -95, -89],
            [370, -9, 19, -14, -42, -59],
            [386, 3, 21, -12, -55, -9],
            [395, 4, 16, -16, -66, -7],
            [406, 8, 13, -22, -83, -10],
            *right_end,
        ],
    )


def finish_ball(s):
    for i in range(2):
        m = s.hand[:, i]
        s.goals[m, i] = s.objects[m, 0] + s.normals[m, i] * (RADIUS + 0.021)
    s.load(0.625)
    # Integrate spin as world rotations. Changes in spin are confined to
    # contacts. A small backspin remains visible even on straight bounces.
    omega = np.zeros(3)
    q = Rotation.from_euler("xyz", [0.31, 0.07, 0.12])
    for f in range(s.n):
        if s.hand[f].any():
            if s.hand[f].all():
                target = np.array([0.42, 0.5, 0.37])
            else:
                sign = 1 if s.hand[f, 0] else -1
                target = np.array([-4.9 * sign, 1.5, -1.3 * sign])
            if f < 12:
                target = np.zeros(3)
            if 507 <= f <= 561:
                az = s.ref[:, 5] + s.ref[:, 18]
                target = np.array([0.0, 0.0, (az[f] - az[f - 1]) * FPS])
            if 609 <= f <= 615:
                target = np.array([0.15, -0.38, 21.0])
            if 639 <= f <= 663:
                target = np.array([0.0, 0.0, 14.6]) if f <= 656 else np.array([6.3, 1.2, 11.0])
            omega += (0.33 if 507 <= f <= 615 else 0.17) * (target - omega)
        if s.prop_floor[f]:
            omega *= 0.82
            if f > 663:
                vx, vy = (s.objects[min(f + 1, s.n - 1), 0, :2] - s.objects[f - 1, 0, :2]) * FPS / 2
                roll = np.array([-vy, vx]) / RADIUS
                omega[:2] += (1.0 if s.prop_floor[f - 1] else 0.37) * (roll - omega[:2])
        if f > 0:
            q = Rotation.from_rotvec(omega / FPS) * q
        s.quats[f, 0] = q.as_quat()
    s.quats = continuous_quat(s.quats)


def airborne(s, start, stop, orig, dest):
    h = (stop - start) / FPS
    t = np.arange(stop - start + 1)[:, None] / FPS
    g = np.array([0.0, 0.0, -G])
    v = (np.asarray(dest) - orig - 0.5 * g * h * h) / h
    s.objects[start : stop + 1, 0] = np.asarray(orig) + v * t + 0.5 * g * t * t
    return (start, v), (stop, v + g * h)


def tricks(s):
    p = s.objects[:, 0]
    # Shoulder height lob into the opposite hand.
    launch, catch = airborne(s, 415, 445, [0.365, -0.13, 1.32], [0.384, 0.213, 1.238])
    bridge(s, (406, [0.0, -0.28, 0.6]), launch)
    bilateral(s, 407, 415, np.linspace(-0.08, -0.26, 9))
    drop, receive = parabola(s, 486, 0.207, -0.559, -0.62, 0.04, 4.82, 11, 14)
    bridge(
        s,
        catch,
        drop,
        [
            [452, 0.363, 0.144, 1.011, -0.21, -1.1, -0.24],
            [463, 0.35, -0.196, 1.117, 0.06, -1.34, 0.44],
            [470, 0.305, -0.397, 1.125, -0.17, -1.31, -0.96],
        ],
    )
    touch(s, 0, 445, 448, [-0.09, 0.757, -0.653])
    bilateral(s, 449, 466, np.linspace(0.25, -0.55, 18))
    touch(s, 1, 467, 475, [-0.27, -0.56, 0.86])
    # Circular carry through a full stepping turn. The two hands share
    # the load through the turn because both wrist joints are locked.
    final_drop, final_receive = parabola(s, 582, 0.304, -0.486, 0.12, 0.74, 4.85, 11, 14)
    f = np.arange(509, 560)
    h = s.ref[:, 5] + s.ref[:, 18]
    a = h[f]
    side = -0.068 - 0.118 * (np.abs(f - 534) / 25) ** 2
    p[f, 0] = s.ref[f, 0] + 0.372 * np.cos(a) - side * np.sin(a)
    p[f, 1] = s.ref[f, 1] + 0.372 * np.sin(a) + side * np.cos(a)
    p[f, 2] = 1.164 + 0.082 * np.cos((f - 534) * np.pi / 33)
    bridge(s, receive, (509, (p[510] - p[509]) * FPS))
    bridge(s, (559, (p[559] - p[558]) * FPS), final_drop)
    bilateral(s, 507, 561, h[507:562] - 0.12)
    for begin, end, tilt in [(500, 506, 0.12), (562, 571, 0.66)]:
        heading = h[begin : end + 1]
        touch(s, 1, begin, end, np.c_[np.sin(heading), -np.cos(heading), tilt + heading * 0])
    # A controlled, palm-supported spin replaces isolated finger balancing.
    launch, catch = airborne(s, 615, 639, [0.353, -0.114, 1.285], [0.279, -0.462, 1.44])
    bridge(
        s,
        final_receive,
        launch,
        [[604, 0.363, -0.163, 1.040, 0.08, 1.0, -0.17], [609, 0.355, -0.08, 1.073, -0.01, 0.15, 1.24]],
    )
    touch(s, 1, 596, 600, [-0.14, -0.93, 0.12])
    bilateral(s, 601, 615, -0.27)
    p[663] = [0.241, -0.618, 1.50]
    velocity = np.array([0.24, -2.53, 1.87])
    bridge(
        s,
        catch,
        (663, velocity),
        [[648, 0.253, -0.454, 1.368, -0.07, 0.06, 0.28], [656, 0.224, -0.473, 1.388, 0.04, -0.17, 0.09]],
    )
    k = np.linspace(0, 1, 25)
    touch(s, 1, 639, 663, np.c_[k * 0.06 - 0.08, 0.18 + 0.48 * k**4, -1 + 0.32 * k**4], 56.0, 10.0)
    # Keep the released ball in world space for the rest of the clip,
    # including the out-of-frame bounces and rolling tail.
    first = 663
    # Snap impact times to samples by solving for the initial vertical speed.
    while first < s.n - 1:
        z = p[first, 2] - RADIUS
        flight = (velocity[2] + np.sqrt(velocity[2] ** 2 + 2 * G * z)) / G
        n = int(round(flight * FPS))
        if n < 3:
            t = np.arange(s.n - first) / FPS
            p[first:] = p[first] + (1 - np.exp(-0.90 * t[:, None])) / 0.9 * np.r_[velocity[:2], 0]
            s.prop_floor[first:] = True
            break
        span = n / FPS
        velocity[2] = G * span * 0.5 - z / span
        end = min(s.n - 1, first + n)
        t = np.arange(end - first + 1)[:, None] / FPS
        p[first : end + 1] = p[first] + velocity * t - np.array([0, 0, G / 2]) * t * t
        if end == first + n:
            p[end, 2] = RADIUS
            s.prop_floor[end] = True
        velocity[:2] *= 0.92
        velocity[2] = (span * G - velocity[2]) * 0.76
        first = end


def ending(s):
    body = [
        [415, -0.02, -0.01, 0.991, -2, -2, -5, 0, -14, -12],
        [428, -0.02, 0.017, 1.001, -6, -7, -2, -2, -24, 3],
        [442, 0.002, 0.042, 0.975, -7, 0, 5, 12, 5, 10],
        [452, -0.02, 0.035, 0.925, -4, 14, 8, 8, 13, -5],
        [467, -0.03, -0.037, 0.951, 7, 10, -16, -13, 8, 4],
        [481, -0.058, -0.067, 0.882, 9, 21, -42, -15, 6, 18],
        [497, -0.031, -0.042, 0.905, 3, 20, -98, -11, 4, -8],
        [512, 0.0, -0.006, 0.973, 7, 5, -145, -12, -5, -21],
        [530, 0.002, 0.001, 0.963, -6, -6, -199, -23, -3, -21],
        [546, 0.0, 0.005, 0.964, 2, -5, -256, -17, 4, -25],
        [559, 0.006, 0.008, 0.954, 9, 6, -304, -12, 7, -17],
        [570, -0.011, 0.016, 0.921, 11, 11, -339, -3, 8, -10],
        [582, -0.024, -0.019, 0.904, 15, 19, -354, 2, 6, -15],
        [598, 0.0, -0.023, 0.944, 6, 12, -368, -6, 9, -7],
        [607, -0.012, -0.024, 0.939, 5, 9, -367, -8, 5, -7],
        [617, -0.018, 0, 0.99, 0, 2, -359, 0, -4, -18],
        [629, -0.018, -0.01, 0.999, -3, -3, -362, -5, -9, -29],
        [644, -0.021, -0.021, 0.981, 0, -2, -364, -9, 3, -31],
        [655, -0.02, -0.028, 0.981, 4, 3, -369, -6, 3, -30],
        [668, -0.02, -0.061, 0.982, 2, -3, -346, 14, -8, -21],
        [681, -0.033, -0.047, 0.939, 8, 9, -311, 17, 15, 19],
        [699, 0.004, 0.001, 0.970, -4, 5, -265, 17, 5, 31],
        [719, 0.0, 0, 0.928, -5, 11, -208, 11, 6, 1],
        [734, -0.008, 0.012, 0.934, -1, 8, -183, -8, 0, -16],
        [746, 0.025, 0.049, 0.898, 16, 17, -174, -17, -3, -13],
        [756, 0.042, 0.041, 0.837, 20, 21, -187, -11, 8, -4],
        [766, 0.018, 0.016, 0.933, 9, 4, -173, -23, -5, -18],
        [776, 0.032, 0.04, 0.864, 20, 15, -185, -9, 10, -3],
        [786, 0.014, 0.012, 0.947, 8, 2, -170, -24, -6, -13],
        [796, 0.032, 0.044, 0.859, 19, 15, -184, -11, 10, -3],
        [806, 0.012, 0.006, 0.937, 8, 5, -176, -22, -7, -18],
        [818, 0.03, 0.033, 0.845, 19, 16, -186, -10, 7, -3],
        [830, 0.007, 0.005, 0.927, 11, 9, -214, -17, 3, -21],
        [849, -0.006, 0.006, 0.975, -4, 3, -273, -15, 7, -31],
        [866, -0.006, 0.003, 0.958, 5, 7, -326, -18, 3, -14],
        [882, 0.012, -0.019, 0.995, 0, -4, -353, -11, -6, 2],
        [896, 0.003, -0.02, 0.975, -9, 6, -363, -6, 1, 8],
        [913, -0.003, 0.003, 0.989, -3, 2, -366, 4, -3, 15],
        [929, -0.003, 0.003, 0.989, -3, 2, -366, 4, -3, 15],
    ]
    left = [
        [415, -13, 21, -31, -86, 6],
        [427, 6, 24, -8, -42, 3],
        [440, 13, 31, -12, -78, 28],
        [451, 4, 13, -27, -79, 0],
        [465, 1, 29, -39, -78, -19],
        [478, 6, 19, -38, -94, -18],
        [493, 17, 31, -22, -77, -10],
        [507, 8, 14, -32, -83, -10],
        [527, -6, 22, -24, -81, -18],
        [546, -3, 24, -37, -74, -16],
        [563, 15, 42, -16, -68, -4],
        [578, 16, 53, -6, -52, -15],
        [594, 16, 20, -21, -58, -16],
        [606, 3, 18, -27, -77, -9],
        [616, -11, 24, -35, -90, 7],
        [632, 6, 15, -22, -44, -16],
        [652, 4, 19, -20, -34, -12],
        [667, -5, 56, 4, -24, -11],
        [678, -63, 72, -10, -67, -32],
        [689, -120, 50, -14, -84, -25],
        [695, -110, 46, -25, -101, -19],
        [706, -32, 38, -44, -110, -19],
        [718, 7, 24, -32, -87, -13],
        [738, 23, 22, -43, -76, -7],
        [754, 26, 20, -45, -80, -5],
        [766, 30, 35, -49, -85, -6],
        [776, 23, 19, -36, -73, -11],
        [786, 32, 35, -52, -85, -4],
        [796, 21, 19, -33, -75, -9],
        [806, 34, 35, -50, -78, -6],
        [818, 27, 21, -38, -79, -9],
        [833, 41, 50, -21, -73, -14],
        [853, 11, 37, -3, -30, -2],
        [868, -23, 57, -4, -24, -13],
        [879, -16, 74, -7, -12, -18],
        [893, -12, 21, -29, -41, -14],
        [913, 6, 11, -13, -20, -3],
        [929, 6, 11, -13, -20, -3],
    ]
    right = [
        [415, -23, 33, -16, -86, 8],
        [427, -56, 76, -5, -39, -40],
        [439, 3, 71, -14, -26, -47],
        [450, 7, 24, -27, -56, -8],
        [466, 7, 21, -15, -74, -19],
        [486, -12, 31, -2, -34, -74],
        [499, -1, 36, -14, -57, -47],
        [510, 4, 27, -23, -89, -10],
        [529, -6, 29, -19, -88, -13],
        [547, -3, 28, -19, -89, -18],
        [561, 5, 38, -18, -84, -40],
        [577, -7, 19, -8, -38, -72],
        [593, 4, 23, -8, -55, -28],
        [605, 8, 19, -17, -72, 1],
        [615, -11, 19, -14, -91, 11],
        [633, -6, 27, -6, -89, 63],
        [648, 7, 21, 1, -85, 76],
        [663, -9, 63, 1, -57, 58],
        [674, -58, 102, -5, -30, 12],
        [686, -103, 58, -12, -81, -8],
        [694, -116, 45, -24, -84, -19],
        [707, -34, 35, -45, -98, -28],
        [720, 6, 18, -49, -79, -23],
        [738, 12, 28, -29, -69, -14],
        [756, 7, 19, -43, -78, -4],
        [766, 19, 49, -28, -75, -9],
        [776, 4, 20, -44, -87, -11],
        [786, 18, 49, -28, -77, -9],
        [796, 2, 19, -41, -90, -13],
        [806, 19, 48, -32, -79, -6],
        [818, 7, 21, -43, -78, -6],
        [833, 28, 51, -8, -61, -14],
        [850, 16, 31, -5, -41, -24],
        [866, 3, 78, -29, -48, -38],
        [880, -12, 89, -5, -17, -38],
        [897, 9, 21, -28, -32, -14],
        [913, 6, 17, -18, -23, -7],
        [929, 6, 17, -18, -23, -7],
    ]
    opening(s, body, left, right)
    footwork(
        s,
        [
            (479, 498, 0.176, 0.018, -79, 0.078, 15),
            (515, 532, -0.086, -0.184, -205, 0.092, 18),
            (549, 566, -0.105, 0.162, -306, 0.092, 18),
            (584, 601, 0.044, 0.162, -349, 0.054, 13),
            (666, 683, -0.168, 0.109, -283, 0.095, 19),
            (696, 721, -0.101, -0.198, -204, 0.214, 47, 0.17, -0.046),
            (733, 749, -0.02, -0.324, -160, 0.064, 14),
            (822, 843, -0.168, -0.053, -258, 0.189, 31, -0.084, -0.04),
            (857, 876, -0.034, 0.17, -343, 0.083, 16),
        ],
        [
            (461, 478, -0.191, -0.128, -69, 0.061, 14),
            (498, 515, -0.072, 0.178, -162, 0.087, 18),
            (532, 549, 0.171, 0.049, -270, 0.093, 18),
            (566, 583, 0.01, -0.193, -369, 0.085, 15),
            (683, 700, 0.148, -0.059, -267, 0.081, 17),
            (719, 736, -0.013, 0.321, -200, 0.123, 21),
            (835, 856, 0.144, -0.077, -296, 0.111, 16),
            (876, 891, 0.052, -0.13, -369, 0.047, 8),
        ],
    )


def basketball():
    s = Score("basketball", 930)
    s.props(["basketball"], [[2 * RADIUS] * 3])
    s.phases = {
        0: "ready",
        19: "right_hand",
        48: "bounce",
        74: "split_step",
        91: "through_left",
        130: "through_right",
        173: "through_left",
        207: "front_cross",
        241: "right_pound",
        286: "through_left",
        325: "through_right",
        370: "last_dribble",
        392: "gather",
        415: "lob",
        445: "catch",
        466: "spin_entry",
        486: "bounce_turn",
        507: "spin_carry",
        562: "release",
        582: "bounce",
        601: "gather",
        615: "toss",
        639: "palm_spin",
        663: "send_off",
        670: "turn_away",
        740: "shoulder_accents",
        822: "unwind",
        879: "open",
        907: "finish",
    }
    ending(s)
    s.weights[:, 19:29] *= 1 + (step(s.t, 667, 685) * (1 - step(s.t, 695, 709)))[:, None] * 1.3
    # Hold the four shoulder hits through the temporal smoothing stage.
    beat = step(s.t, 725, 748) * (1 - step(s.t, 815, 836))
    s.tuck = beat * 39.0
    s.weights[:, 2:6] *= 1 + beat[:, None] * np.array([2.0, 3.0, 1.7, 0.4])
    s.weights[:, 18] *= 1 + beat * 1.1
    s.weights[:, 19:29] *= 1 + beat[:, None] * 0.55
    s.ref[:, 18] += beat * np.radians(-4 + 11 * np.cos((s.t - 756) * np.pi / 10))
    s.ref[:, 3] += beat * np.radians(-3 + 5 * np.cos((s.t - 756) * np.pi / 10))
    s.ref[:, 30] += beat * np.radians(10 * np.cos((s.t - 756) * np.pi / 10))
    dribble(s)
    tricks(s)
    finish_ball(s)
    return s
