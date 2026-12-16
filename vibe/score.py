"""Choreography channels on the final 50 Hz clock. All keyed angles are in degrees."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from .rig import ARMS, FPS, SIGN, SOLE_Z, G, scene_kind


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (10 + x * (-15 + 6 * x))


def sample(t, keys, *, cubic=False, blur=1.5):
    k = np.asarray(keys, float)
    x = k[:, 0]
    t = np.clip(t, x[0], x[-1])
    if cubic:
        vals = CubicSpline(x, k[:, 1:], bc_type="clamped")(t)
    else:
        vals = PchipInterpolator(x, k[:, 1:])(t)
    return gaussian_filter1d(vals, blur, axis=0, mode="nearest") if blur else vals


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def step(t, a, b):
    return smooth((t - a) / (b - a))


class Score:
    def __init__(self, name, n):
        self.name = name
        self.loop = False
        self.n = n
        self.t = np.arange(n)
        self.ref = np.zeros((n, 31))
        self.weights = np.tile(
            [10, 10, 38, 11, 12, 10]
            + 2 * [1.4, 2.0, 1.9, 1.1, 1.1, 1.6]
            + [9.0]
            + 2 * [5, 6, 4.4, 5, 3]
            + [9, 8.0],
            (n, 1),
        )
        self.feet = np.zeros((n, 2, 6))
        self.planted = np.ones((n, 2), bool)
        self.hand = np.zeros((n, 2), bool)
        self.tuck = np.zeros(n)
        self.loads = np.zeros((n, 9))
        self.object_names = []
        self.objects = np.empty((n, 0, 3))
        self.quats = np.empty((n, 0, 4))
        self.sizes = np.empty((0, 3))
        self.phases = {}
        self.prop_floor = np.zeros(n, bool)
        self.prop_table = np.zeros(n, bool)
        self.goals = np.zeros((n, 2, 3))
        self.normals = np.zeros_like(self.goals)
        self.normal_weight = np.zeros((n, 2))
        self.goal_weight = np.zeros((n, 2))
        self.local = np.zeros((n, 2, 3))
        self.local[:] = [0.019, 0, -0.084]
        self.ground_mu = 0.82

    @property
    def kind(self):
        return scene_kind(self.object_names)

    def body(self, keys, **opts):
        # frame, x y z, roll pitch yaw, spine yaw, head pitch yaw
        a = sample(self.t, keys, **opts)
        self.ref[:, :3] = a[:, :3]
        self.ref[:, 3:6] = np.radians(a[:, 3:6])
        self.ref[:, [18, 29, 30]] = np.radians(a[:, 6:])
        # Bent-knee branch seed. The slanted hip pitch axes affect hip yaw.
        for i, s in enumerate(SIGN):
            b = 6 + i * 6
            k = np.sqrt(np.maximum(0.06, 8.6 * (1.025 - a[:, 2])))
            self.ref[:, b : b + 6] = np.c_[
                -k * 0.45 - self.ref[:, 4], s * 0.08 + 0 * k, -s * 0.16 * k, k, -k * 0.47, -s * 0.08 + 0 * k
            ]

    def arm(self, i, keys, **opts):
        # mirrored convention: positive roll opens, negative shoulder yaw draws in
        self.ref[:, ARMS[i]] = np.radians(sample(self.t, keys, **opts)) * [1, SIGN[i], SIGN[i], 1, SIGN[i]]

    def steps(self, i, start, steps):
        # Ankle xy, heading, swing height. Foot contact is the entire sole.
        foot = self.feet[:, i]
        foot[:, 2] = SOLE_Z
        foot[:, [0, 1, 5]] = start
        last = 0
        for item in steps:
            a, b, x, y, yaw, h, *rest = item
            assert a >= last and a < b < self.n and h > 0
            last = b
            f = np.clip((self.t - a) / (b - a), 0, 1)
            w = smooth(f)
            bump = 64 * (f * (1 - f)) ** 3
            foot[:, [0, 1, 5]] += w[:, None] * (np.asarray([x, y, yaw]) - foot[-1, [0, 1, 5]])
            foot[:, 2] += h * bump
            pitch = rest[0] if rest else min(14, 90 * h)
            foot[:, 4] += bump * (pitch * (1.15 - 1.7 * f))
            if len(rest) > 1:
                foot[:, :2] += bump[:, None] * np.array(rest[1:3])
            self.planted[a + 1 : b, i] = False
        foot[:, 3:] = np.radians(foot[:, 3:])
        # Face the feet along their respective step paths.
        heading = foot[:, 5] - self.ref[:, 5]
        self.ref[:, 8 + i * 6] += np.arctan2(np.sin(heading), np.cos(heading))

    def props(self, names, sizes):
        self.object_names = names
        self.sizes = np.array(sizes)
        self.objects = np.zeros((self.n, len(names), 3))
        self.quats = np.zeros((self.n, len(names), 4))
        self.quats[:, :, -1] = 1

    def load(self, mass, share=None):
        p = self.objects[:, 0]
        a = np.gradient(np.gradient(p, axis=0), axis=0) * FPS**2
        a[:, 2] += G
        if share is None:
            share = self.hand / np.maximum(1, self.hand.sum(1, keepdims=True))
        self.loads[:, :3] = p
        self.loads[:, 3:] = (a[:, None, :] * mass * share[:, :, None]).reshape(-1, 6)

    def initial(self):
        x = np.zeros((self.n, 43))
        x[:, :31] = self.ref
        weights = self.planted / np.maximum(1, self.planted.sum(axis=1, keepdims=True))
        x[:, [33, 39]] = weights
        return x
