"""Reuse the bilateral grip and change only the lift height, in metres."""

import numpy as np

from vibe.actions import box_lift
from vibe.score import step


def make_score():
    s = box_lift()
    s.name = "box_low"
    # Lower the peak from 29 to 20 cm. Move both hand targets with the box.
    peak_m = 0.20
    delta_z = (peak_m - 0.29) * step(s.t, 92, 159)
    s.objects[:, 0, 2] += delta_z
    s.goals[:, :, 2] += delta_z[:, None]
    # Recompute the two hands' load shares from the edited path.
    s.load(0.95, np.tile((step(s.t, 83, 92) / 2)[:, None], (1, 2)))
    return s
