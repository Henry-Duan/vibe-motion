"""Three seconds, two right-hand waves. No captured poses or props."""

from vibe.score import Score


def make_score():
    s = Score("wave", 150)
    s.loop = True
    s.phases = {0: "ready", 10: "look", 17: "raise", 46: "wave", 108: "lower", 139: "rest"}
    # Frame, pelvis xyz (m), roll/pitch/yaw, torso yaw, head pitch/yaw (degrees).
    rest = [0, 0, 0.986, 0, 3, -3, 3, 2, 0]
    s.body(
        [
            [0, *rest],
            [9, *rest],
            [23, 0.009, 0.010, 0.967, 1, 7, -3, -4, 5, -16],
            [47, -0.015, 0.025, 0.992, -2, 3, -4, -1, -4, -12],
            [69, -0.011, 0.036, 0.981, -3, 5, -3, -2, 2, -14],
            [96, -0.013, 0.020, 0.990, -1, 2, -4, -1, -3, -13],
            [124, 0.006, 0.009, 0.968, 1, 6, -2, 1, 3, -5],
            [139, *rest],
            [149, *rest],
        ]
    )
    # Left and right ankle targets (x, y, heading). No swing intervals.
    s.steps(0, (0.044, 0.162, 10), [])
    s.steps(1, (-0.084, -0.161, -12), [])
    # Frame, shoulder pitch/roll/yaw, elbow pitch/yaw. The right side is mirrored by Score.
    down = [6, 10, -13, -21, -8]
    s.arm(
        0,
        [
            [0, *down],
            [15, *down],
            [49, 13, 13, -17, -36, -12],
            [97, 10, 12, -15, -31, -11],
            [139, *down],
            [149, *down],
        ],
    )
    s.arm(
        1,
        [
            [0, *down],
            [16, *down],
            [29, -34, 38, -8, -69, -35],
            [46, -112, 50, 4, -36, -65],
            [61, -105, 49, -28, -87, -60],
            [76, -113, 50, 5, -32, -65],
            [91, -105, 49, -26, -83, -60],
            [106, -110, 49, 1, -39, -64],
            [124, -31, 33, -9, -63, -32],
            [139, *down],
            [149, *down],
        ],
    )
    return s
