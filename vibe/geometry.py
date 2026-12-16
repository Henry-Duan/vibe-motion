"""Extract the zero-lock hand geometry from the official T800 Pro CAD files."""

import os
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .rig import ASSET, BASE, SIDE, URDF, WRISTS, M, mj


def visual_dir():
    return Path(os.environ.get("T800PRO_VISUAL", BASE / "build/visual"))


def mesh_parts():
    import collada

    for link in URDF.findall("link"):
        mesh = link.find("visual/geometry/mesh")
        if mesh is None or not mesh.get("filename").endswith(".dae"):
            continue
        doc = collada.Collada(str(visual_dir() / mesh.get("filename")))
        assert doc.assetInfo.unitmeter == 1.0 and doc.assetInfo.upaxis == "Z_UP"
        yield link.get("name"), [p for g in doc.scene.objects("geometry") for p in g.primitives()]


def extract():
    state = mj.MjData(M)
    mj.mj_kinematics(M, state)
    hands = [[], []]
    hulls = {}
    for name, prims in mesh_parts():
        v = np.concatenate([p.vertex[np.unique(p.vertex_index)] for p in prims]).astype(float)
        v = np.unique(v.round(7), axis=0)
        hulls[name] = v[ConvexHull(v).vertices].astype("f")
        if any(x in name for x in ("WRIST_ROLL", "THUMB", "INDEX", "MIDDLE")):
            i = SIDE.index(name[-1])
            rel = state.body(name).xpos - state.body(WRISTS[i]).xpos
            hands[i].append(v + rel)
    for i, hand in enumerate(hands):
        pts = np.concatenate(hand)
        # The downsampled surface retains the original XYZ of each witness.
        _, idx = np.unique(np.round(pts / 0.002), axis=0, return_index=True)
        points = pts[idx]
        hull = pts[ConvexHull(pts).vertices]
        hulls["hand_" + SIDE[i]] = np.unique(np.vstack((points, hull)).round(7), axis=0).astype("f")
    np.savez_compressed(ASSET / "contact.npz", **hulls)
    print("CAD contact arrays", {k: len(v) for k, v in hulls.items()})


if __name__ == "__main__":
    extract()
