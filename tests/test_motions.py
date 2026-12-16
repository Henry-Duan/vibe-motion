"""Interface, model equivalence, contact and geometry regression tests."""

import numpy as np
import pytest

from vibe.rig import BASE
from vibe.verify import check_assets, check_clip


def test_assets():
    info = check_assets()
    assert info["active"] == 25 and info["zero_locked"] == 18 and info["verified_lab_files"] == 100


@pytest.mark.parametrize(("clip", "frames"), [("sidestep", 166), ("basketball", 930), ("box_lift", 215)])
def test_delivered_motion(clip, frames):
    info = check_clip(BASE / "motions" / f"{clip}.npz")
    assert info["frames"] == frames and info["fps"] == 50
    if clip == "basketball":
        assert info["ball_to_nonhand_min_mm"] > 5.0
    if clip == "box_lift":
        assert info["max_grip_slip_mm"] < 0.01
    if clip == "sidestep":
        assert info["pelvis_lateral_span_m"] > 0.6


def test_objects_stay_on_their_own_timeline():
    with np.load(BASE / "motions/basketball.npz") as m:
        tip = m["object_pos"][:, 0]
        hits = np.flatnonzero(m["object_floor_contact"])
        assert list(hits[:11]) == [48, 91, 130, 173, 207, 241, 286, 325, 370, 486, 582]
        assert not m["hand_contact"][664:].any()
        assert np.linalg.norm(tip[-1, :2] - tip[663, :2]) > 4
    with np.load(BASE / "motions/box_lift.npz") as m:
        assert np.all(m["hand_contact"][76:])
        assert not m["hand_contact"][:76].any()
        np.testing.assert_allclose(m["object_pos"][:, 1, 2] + m["object_size"][1, 2] / 2, 0.78)
        assert np.ptp(m["object_pos"][:, 1], axis=0).max() == 0
