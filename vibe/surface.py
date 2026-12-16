"""Distance witnesses on the exact T800 Pro triangles used for playback."""

from functools import lru_cache

import fcl
import mujoco as mj
import numpy as np

from .rig import WRISTS


@lru_cache(maxsize=1)
def meshes():
    """Return neutral visual meshes in the corresponding link coordinates."""
    from .scene import scene

    m = scene("sidestep", [])
    d = mj.MjData(m)
    mj.mj_kinematics(m, d)
    pieces = {}
    for i, b in enumerate(m.geom_bodyid):
        if m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
            continue
        j = m.geom_dataid[i]
        start = m.mesh_vertadr[j]
        pts = m.mesh_vert[start : start + m.mesh_vertnum[j]]
        faces = m.mesh_faceadr[j]
        idx = m.mesh_face[faces : faces + m.mesh_facenum[j]]
        v = pts @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
        v = (v - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
        pieces.setdefault(m.body(b).name, []).append((v, idx.copy()))
    return pieces


def mesh_object(parts):
    verts = []
    faces = []
    n = 0
    for v, f in parts:
        verts.append(v)
        faces.append(f + n)
        n += len(v)
    v, f = np.concatenate(verts), np.concatenate(faces)
    accel = fcl.BVHModel()
    accel.beginModel(len(f), len(v))
    accel.addSubModel(v, f)
    accel.endModel()
    return fcl.CollisionObject(accel)


def is_hand(name, side):
    return name.endswith("_" + side) and name.startswith(
        ("LINK_WRIST_ROLL", "LINK_INDEX", "LINK_MIDDLE", "LINK_THUMB")
    )


@lru_cache(maxsize=2)
def hand_mesh(i):
    from .rig import SIDE, M

    d = mj.MjData(M)
    mj.mj_kinematics(M, d)
    root = d.body(WRISTS[i])
    parts = []
    for link, parts_in_link in meshes().items():
        if is_hand(link, SIDE[i]):
            child = d.body(link)
            for v, f in parts_in_link:
                pts = v @ child.xmat.reshape(3, 3).T + child.xpos
                parts.append(((pts - root.xpos) @ root.xmat.reshape(3, 3), f))
    return mesh_object(parts)


def nearest(mesh, xyz):
    """Query nearest triangles for points in the same frame as the mesh."""
    point = fcl.CollisionObject(fcl.Sphere(1.0e-7))
    request = fcl.DistanceRequest(enable_nearest_points=True)
    out = np.empty_like(xyz, dtype=np.float64)
    for k, c in enumerate(xyz):
        point.setTranslation(np.ascontiguousarray(c, dtype=np.float64))
        result = fcl.DistanceResult()
        fcl.distance(mesh, point, request, result)
        out[k] = result.nearest_points[0]
    return out
