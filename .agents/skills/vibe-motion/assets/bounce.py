"""One right-hand bounce with a two-hand gather, adapted from the opening."""

import numpy as np

from vibe.basketball import bilateral, bridge, finish_ball, parabola, touch
from vibe.rig import RADIUS
from vibe.score import Score, step


def make_score():
    s = Score("bounce", 115)
    s.props(["basketball"], [[2 * RADIUS] * 3])
    # Pin the floor event first. Derive the two hand/flight boundaries from it.
    hit = 48
    release, catch = parabola(s, hit, 0.285, -0.472, 0.04, -0.16, 5.3906, 9, 13, 4.6644)
    a, b = release[0], catch[0]
    s.phases = {0: "hold", 19: "press", a: "release", hit: "bounce", b: "catch", 88: "gather"}
    ball = s.objects[:, 0]
    ball[0] = [0.347, -0.09, 1.021]
    ball[100:] = [0.36, -0.032, 1.05]
    bridge(
        s,
        (0, np.zeros(3)),
        release,
        [
            [9, 0.347, -0.091, 1.022, 0, -0.02, 0.02],
            [19, 0.327, -0.207, 1.091, -0.11, -0.78, 0.33],
            [29, 0.285, -0.400, 1.137, -0.10, -0.65, -0.27],
        ],
    )
    bridge(
        s,
        catch,
        (100, np.zeros(3)),
        [
            [74, 0.322, -0.395, 1.108, 0.18, 0.97, -0.06],
            [88, 0.366, -0.081, 1.035, 0.0, 0.62, 0.08],
        ],
    )
    bilateral(s, 0, 18, -0.18)
    m = step(np.arange(19, a + 1), 18, 33)
    touch(s, 1, 19, a, np.c_[-0.18 - 0.035 * m, -1 + 0.84 * m, -0.14 + 1.12 * m])
    u = step(np.arange(b, 88), b, 84)
    touch(s, 1, b, 87, np.c_[-0.10 * (1 - u), -0.60 - 0.40 * u, 0.80 - 0.94 * u])
    bilateral(s, 88, s.n - 1)

    rest = [0, 0, 0.988, 1, 5, -8, -6, 2, 12]
    s.body(
        [
            [0, *rest],
            [9, *rest],
            [23, -0.02, -0.03, 0.95, 6, 9, -12, -12, -4, 21],
            [34, -0.05, -0.053, 0.968, 7, 4, -6, -7, -4, 7],
            [hit, -0.06, -0.04, 0.922, 11, 17, -2, 6, 11, -9],
            [b, -0.07, -0.026, 0.975, 2, 4, -4, -5, 0, -8],
            [76, -0.04, -0.045, 0.955, 4, 7, -9, -10, 4, -7],
            [98, -0.01, 0, 0.977, 0, 5, -3, 1, 4, 2],
            [114, -0.01, 0, 0.977, 0, 5, -3, 1, 2, 2],
        ]
    )
    s.steps(0, (0.016, 0.155, 9), [])
    s.steps(1, (-0.052, -0.163, -13), [])
    s.arm(
        0,
        [
            [0, 6, 14, -34, -78, -9],
            [18, -3, 23, -40, -72, -13],
            [hit, -6, 22, -41, -101, -19],
            [72, -9, 25, -37, -81, -20],
            [92, 6, 14, -27, -83, -10],
            [114, 8, 13, -26, -83, -10],
        ],
    )
    s.arm(
        1,
        [
            [0, 9, 12, -15, -87, -5],
            [17, 2, 19, -12, -81, -20],
            [34, 8, 25, -18, -60, -79],
            [hit, -3, 23, 4, -32, -64],
            [b, 4, 33, -5, -79, -83],
            [77, 3, 25, -17, -74, -27],
            [95, 10, 13, -22, -85, -8],
            [114, 10, 13, -22, -85, -8],
        ],
    )
    finish_ball(s)
    return s
