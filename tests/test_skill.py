"""Exercise the same recipe entry point an agent runs in a fresh checkout."""

import json
import subprocess
import sys

import numpy as np
import pytest

from vibe.rig import BASE, scene_kind
from vibe.verify import digest

SKILL = BASE / ".agents/skills/vibe-motion"
BAKE = SKILL / "scripts/bake.py"


@pytest.mark.parametrize(("name", "frames"), [("wave", 150), ("bounce", 115), ("box_low", 215)])
def test_bake_recipe(tmp_path, name, frames):
    out = tmp_path / name
    recipe = SKILL / "assets" / (name + ".py")
    subprocess.run([sys.executable, BAKE, recipe, "--out", out, "--data-only"], cwd=tmp_path, check=True)
    report = json.loads((out / "validation.json").read_text())
    assert report["recipe_sha256"] == digest(recipe) == digest(out / "recipe.py")
    info = report["motion"][name]
    path = out / (name + ".npz")
    assert info["sha256"] == digest(path)
    assert info["frames"] == frames and info["fps"] == 50
    assert info["mesh_intersections"] == 0
    assert "previews" not in report and not list(out.glob("*.mp4"))
    with np.load(path, allow_pickle=False) as data:
        assert data["motion_key"].item() == name
        if name == "wave":
            assert data["loop"].item() and data["foot_contact"].all()
            tip = data["body_pos"][:, data["body_names"].tolist().index("LINK_MIDDLE_TIP_R")]
            peaks = tip[[46, 61, 76, 91, 106]]
            assert peaks[:, 2].min() > 1.70
            assert np.all(np.diff(peaks[:, 1]) * [1, -1, 1, -1] > 0.25)
        elif name == "bounce":
            assert info["dribble_impact_frames"] == [48]
            assert info["release_frame"] == 39 and data["hand_contact"][-1].all()
            assert info["ball_to_nonhand_min_mm"] > 0
        else:
            assert info["peak_lift_m"] == pytest.approx(0.20)
            assert info["max_grip_slip_mm"] < 0.01
            assert data["contact_valid"][76:].all()


def test_existing_output_is_never_replaced(tmp_path):
    path = tmp_path / "validation.json"
    path.write_text("keep")
    result = subprocess.run(
        [sys.executable, BAKE, "sidestep", "--out", tmp_path], capture_output=True, text=True
    )
    assert result.returncode and "Already exists" in result.stderr and path.read_text() == "keep"


def test_unknown_props_do_not_fall_back_to_a_solo_clip():
    with pytest.raises(ValueError, match="Unsupported props"):
        scene_kind(["table", "carton"])
