"""Time-local nonpenetration constraints. Use official proxies plus locked fingers."""

from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .kinematics import CHAIN
from .rig import ASSET, RADIUS, SIDE, WRISTS


@lru_cache(maxsize=4)
def model(kind, radius=RADIUS):
    doc = ET.parse(ASSET / "tracking.xml")
    for mesh in doc.findall("asset/mesh"):
        mesh.set("file", str(ASSET / mesh.get("file")))
    world = doc.find("worldbody")
    for i, s in enumerate(SIDE):
        link = world.find(f".//body[@name='{WRISTS[i]}']")
        for a, b, r in [
            ([0.032, 0, -0.041], [0.125, 0, -0.025], 0.016),
            ([0.037, 0, -0.086], [0.05, 0, -0.167], 0.015),
            ([0.004, 0, -0.092], [0.021, 0, -0.173], 0.015),
        ]:
            ET.SubElement(link, "geom", type="capsule", size=str(r), fromto=" ".join(map(str, a + b)))
    if kind == "basketball":
        prop = ET.SubElement(world, "body", name="prop", mocap="true")
        ET.SubElement(prop, "geom", type="sphere", size=str(radius))
    m = mj.MjModel.from_xml_string(ET.tostring(doc.getroot(), encoding="unicode"))
    m.geom_margin[:] = 0.012
    return m


def witnesses(s, k, clearance=0.009):
    ball = s.kind == "basketball"
    m = model(s.kind)
    state = mj.MjData(m)
    names = [m.body(j).name for j in m.geom_bodyid]
    contacts = {}
    for t, pose in enumerate(k.qpos):
        state.qpos[:] = pose
        if ball:
            state.mocap_pos[0] = s.objects[t, 0]
        mj.mj_kinematics(m, state)
        mj.mj_camlight(m, state)
        mj.mj_comPos(m, state)
        mj.mj_collision(m, state)
        for c in state.contact:
            if c.dist >= clearance:
                continue
            a, b = names[c.geom1], names[c.geom2]
            if "prop" in (a, b) and (a in WRISTS or b in WRISTS):
                continue
            pair = (a, b)
            # A cylinder pair may give several witnesses. The deepest one per
            # link pair is enough for the next linearization.
            per = contacts.setdefault(pair, {})
            if t not in per or c.dist < per[t][0]:
                per[t] = (c.dist, c.pos.copy(), c.frame[:3].copy())
    return contacts


def gaps(s, k, sys, level):
    clearance = 0.012
    pairs = witnesses(s, k, clearance)
    for (a, b), obs in pairs.items():
        idx = np.array(list(obs))
        dist, p, n = map(np.asarray, zip(*obs.values()))
        d = dist - clearance
        J = np.zeros((len(idx), 31))
        for name, sign in ((a, -1), (b, 1)):
            if name == "prop":
                continue
            c = np.asarray(CHAIN[name])
            v = n * sign
            J[:, :3] += v
            J[:, c + 3] += np.sum(
                np.cross(p[:, None, :] - k.anchor[idx][:, c], v[:, None, :]) * k.axis[idx][:, c], axis=2
            )
        weight = 245 + level * 3000
        sys.record("collision", d, weight)
        sys.g[idx, :31] += J * (weight**2 * d[:, None])
        sys.blocks[0][idx, :31, :31] += weight**2 * J[:, :, None] * J[:, None, :]
