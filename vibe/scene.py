"""MuJoCo-only playback scene. Mocap bodies carry the keyed object transforms."""

import io
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .rig import ASSET, JOINT, RADIUS, M


def vec(v):
    return " ".join(f"{t:.9g}" for t in v)


def mat(asset, name, rgb, specular=0.1, shininess=0.25, emission=0.0, **other):
    ET.SubElement(
        asset,
        "material",
        name=name,
        rgba=vec([*rgb, 1]),
        specular=str(specular),
        shininess=str(shininess),
        emission=str(emission),
        **other,
    )


def fixed(parent, kind, material, **attributes):
    return ET.SubElement(
        parent,
        "geom",
        type=kind,
        material=material,
        group="2",
        contype="0",
        conaffinity="0",
        **{k: v if isinstance(v, str) else vec(v) for k, v in attributes.items()},
    )


def block(parent, material, xyz, dimensions, **params):
    return fixed(parent, "box", material, pos=xyz, size=np.asarray(dimensions) / 2, **params)


def png(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def msh(verts, normals, faces, uv=None):
    textures = [] if uv is None else uv
    return b"".join(
        [
            np.array([len(verts), len(normals), len(textures), len(faces)], "<i4").tobytes(),
            np.asarray(verts, "<f4").tobytes(),
            np.asarray(normals, "<f4").tobytes(),
            np.asarray(textures, "<f4").tobytes(),
            np.asarray(faces, "<i4").tobytes(),
        ]
    )


def sphere_mesh():
    # Explicit latitude/longitude coordinates give the seams a fixed spin frame.
    u, v = np.meshgrid(np.linspace(0, 1, 193), np.linspace(0, 1, 121))
    x, y = np.pi * (u * 2 - 1), np.pi * (v - 0.5)
    n = np.stack([np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)], axis=-1).reshape(-1, 3)
    a = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()
    w = u.shape[1]
    faces = np.vstack([np.c_[a, a + 1, a + w], np.c_[a + 1, a + w + 1, a + w]])
    faces = faces[np.linalg.norm(np.cross(*np.diff(n[faces], axis=1).transpose(1, 0, 2)), axis=1) > 1e-9]
    return msh(n * RADIUS, n, faces, np.c_[u.ravel(), v.ravel()])


def basketball_texture():
    # Eight leather panels. The pair of curved channels is symmetric at the poles.
    u, v = np.meshgrid(np.linspace(-np.pi, np.pi, 1536), np.linspace(-np.pi / 2, np.pi / 2, 768))
    x, y, z = np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)
    d = np.minimum(np.minimum(np.abs(y), np.abs(z)), np.abs(np.abs(y) - 0.67 * (1 - 0.78 * x * x)) * 0.84)
    a = np.clip((d - 0.024) * 280, 0, 1)
    pebbles = (
        1 + 0.035 * np.sin(343 * u) * np.sin(308 * v) + np.random.default_rng(823).normal(0, 0.026, d.shape)
    )
    rgb = (a * pebbles)[:, :, None] * [247, 97, 26] + (1 - a)[:, :, None] * [33, 24, 22]
    return png(Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")))


def add_ball(asset, world, files):
    files["basketball.png"] = basketball_texture()
    files["basketball.msh"] = sphere_mesh()
    ET.SubElement(asset, "texture", name="leather", type="2d", file="basketball.png")
    ET.SubElement(asset, "mesh", name="ball", file="basketball.msh")
    mat(asset, "ball", [1, 1, 1], 0.095, 0.18, texture="leather")
    ball = ET.SubElement(world, "body", name="basketball", mocap="true")
    fixed(ball, "mesh", "ball", mesh="ball")


def add_box(asset, world, sz):
    mat(asset, "kraft", [0.793, 0.542, 0.31], 0.045, 0.23)
    mat(asset, "tape", [0.696, 0.408, 0.205], 0.2, 0.31)
    mat(asset, "edge", [0.423, 0.242, 0.114], 0.02, 0.2)
    mat(asset, "ink", [0.15, 0.093, 0.051], 0.02, 0.2)
    mat(asset, "label", [0.98, 0.95, 0.868], 0.09, 0.26)
    mat(asset, "oak", [0.824, 0.664, 0.47], 0.12, 0.19)
    mat(asset, "oak_edge", [0.646, 0.47, 0.307], 0.1, 0.17)
    mat(asset, "frame", [0.157, 0.176, 0.193], 0.21, 0.24)
    mat(asset, "pad", [0.055, 0.064, 0.072], 0.08, 0.2)
    obj = ET.SubElement(world, "body", name="carton", mocap="true")
    a, b, c = sz[0] / 2
    block(obj, "kraft", [0, 0, 0], sz[0])
    # Brown tape bridges the flap seam, continuing over both end panels.
    block(obj, "tape", [0, 0, c + 0.00028], [2 * a + 0.0008, 0.055, 0.00056])
    block(obj, "edge", [0, 0, c + 0.00065], [2 * a, 0.002, 0.00025])
    for sign in [-1, 1]:
        block(obj, "tape", [sign * (a + 0.0003), 0, c - 0.037], [0.0006, 0.055, 0.074])
        block(obj, "edge", [sign * (a + 0.00043), 0, c - 0.0012], [0.0009, 2 * b, 0.0024])
        block(obj, "edge", [sign * (a + 0.0004), 0, -c + 0.003], [0.0009, 2 * b - 0.003, 0.0025])
        block(obj, "edge", [0, sign * b, c - 0.0017], [2 * a, 0.0004, 0.0024])
    # Shipping label with original barcode and two upright handling marks.
    block(obj, "label", [a + 0.00065, -0.102, 0.013], [0.0005, 0.127, 0.083])
    rng = np.random.default_rng(114)
    y = -0.154
    while y < -0.057:
        w = rng.choice([0.0013, 0.0025, 0.004])
        block(obj, "ink", [a + 0.0012, y, 0.0], [0.0004, w, 0.031])
        y += w + rng.uniform(0.0013, 0.0038)
    for z, w in [(0.04, 0.052), (0.032, 0.087), (0.025, 0.068)]:
        block(obj, "ink", [a + 0.0012, -0.154 + w / 2, z], [0.0004, w, 0.0033])
    for cy in [0.099, 0.143]:
        block(obj, "ink", [a + 0.00085, cy, -0.043], [0.0005, 0.007, 0.052])
        for sign in [-1, 1]:
            block(
                obj,
                "ink",
                [a + 0.0009, cy + sign * 0.006, -0.025],
                [0.0005, 0.006, 0.022],
                euler=[sign * 0.70, 0, 0],
            )
    block(obj, "ink", [a + 0.00085, 0.121, -0.077], [0.0005, 0.09, 0.005])
    table = ET.SubElement(world, "body", name="table", mocap="true")
    sx, sy, thick = sz[1]
    block(table, "oak", [0, 0, 0.003], [sx, sy, thick - 0.006])
    block(table, "oak_edge", [0, 0, -thick / 2 + 0.003], [sx - 0.004, sy - 0.004, 0.006])
    height = 0.78 - thick
    for sx0 in (-1, 1):
        for sy0 in (-1, 1):
            x, y = sx0 * (sx / 2 - 0.049), sy0 * (sy / 2 - 0.05)
            block(table, "frame", [x, y, -thick / 2 - height * 0.49], [0.04, 0.04, height * 0.98])
            block(table, "pad", [x, y, -thick / 2 - height * 0.99], [0.041, 0.041, height * 0.02])
        block(table, "frame", [x, 0, -thick / 2 - 0.027], [0.038, sy - 0.106, 0.054])
        block(table, "frame", [0, sx0 * (sy / 2 - 0.05), -thick / 2 - 0.027], [sx - 0.105, 0.038, 0.054])


def load_lab():
    with ZipFile(ASSET / "lab.zip") as z:
        root = ET.fromstring(z.read("t800pro-lab-render.xml"))
        files = {}
        for node in root.findall("asset/*[@file]"):
            key = Path(node.get("file")).name
            node.set("file", key)
            files[key] = z.read(key)
    return root, files


def apply_stage(root, style):
    """Use the recorded SuperMimic stage, or the toolkit's T800 evaluation view."""
    world = root.find("worldbody")
    asset = root.find("asset")
    for key in ("geom", "light"):
        for elem in world.findall(key):
            world.remove(elem)
    for key in ("texture", "material"):
        for elem in asset.findall(key):
            if elem.get("name").startswith("stage_"):
                asset.remove(elem)
    root.remove(root.find("visual"))
    if style == "supermimic":
        bg = ET.parse(ASSET / "supermimic.xml")
        root.append(bg.find("visual"))
        world.extend(bg.find("worldbody"))
        asset.extend(bg.find("asset"))
    elif style == "lab":
        v = ET.SubElement(root, "visual")
        ET.SubElement(v, "global", fovy="34")
        ET.SubElement(v, "quality", offsamples="0", shadowsize="2048")
        ET.SubElement(v, "map", haze=".35", fogstart="2.2", fogend="12")
        ET.SubElement(v, "rgba", haze=".26 .32 .37 0", fog=".28 .32 .36 1")
        ET.SubElement(
            asset,
            "texture",
            name="film_sky",
            type="skybox",
            builtin="gradient",
            rgb1=".16 .23 .30",
            rgb2=".36 .42 .46",
            width="128",
            height="768",
        )
        ET.SubElement(
            asset,
            "texture",
            name="film_tile",
            type="2d",
            builtin="checker",
            width="1024",
            height="1024",
            rgb1=".32 .36 .385",
            rgb2=".295 .337 .358",
        )
        ET.SubElement(
            asset,
            "material",
            name="film_floor",
            texture="film_tile",
            texuniform="true",
            texrepeat="1 1",
            reflectance="0",
            specular=".04",
        )
        ET.SubElement(
            world,
            "geom",
            name="stage_floor",
            type="plane",
            size="0 0 .1",
            material="film_floor",
            contype="0",
            conaffinity="0",
        )
        ET.SubElement(
            world,
            "light",
            name="softbox",
            pos="2 -3 5",
            dir="-.26 .33 -1",
            type="directional",
            castshadow="false",
            diffuse=".65 .64 .61",
            specular=".12 .12 .12",
        )
        ET.SubElement(
            world,
            "light",
            name="fill",
            pos="-2 2 4",
            dir=".32 -.4 -.8",
            type="directional",
            castshadow="false",
            diffuse=".24 .28 .33",
            specular=".04 .04 .04",
        )
    else:
        raise ValueError(style)


def scene(name, sizes, width=960, height=540, style="supermimic"):
    root, files = load_lab()
    apply_stage(root, style)
    area = root.find("visual/global")
    area.set("offwidth", str(max(1280, width)))
    area.set("offheight", str(max(720, height)))
    asset = root.find("asset")
    world = root.find("worldbody")
    if name == "basketball":
        add_ball(asset, world, files)
    elif name == "box_lift":
        add_box(asset, world, sizes)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)
    if style == "supermimic":
        model.vis.headlight.ambient[:] = 0.45
        model.vis.headlight.diffuse[:] = 0.55
    else:
        model.vis.headlight.ambient[:] = 0.45
        model.vis.headlight.diffuse[:] = (0.45, 0.46, 0.47)
        model.vis.headlight.specular[:] = 0.04
    assert model.nq == 32 and [model.joint(i).name for i in range(1, model.njnt)] == JOINT
    for j in range(1, M.nbody):
        for key in ("pos", "quat"):
            np.testing.assert_allclose(
                getattr(model.body(M.body(j).name), key), getattr(M.body(j), key), atol=1e-10
            )
    return model


class Camera:
    def __init__(self, qpos, name, style):
        from scipy.ndimage import gaussian_filter1d

        self.dist = None
        self.cam = mj.MjvCamera()
        self.cam.type = mj.mjtCamera.mjCAMERA_FREE
        if style == "supermimic":
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.6, 135.0, -12.0
            self.center = np.c_[qpos[:, :2], np.full(len(qpos), 0.75)]
        else:
            azi = Rotation.from_quat(qpos[0, 3:7], scalar_first=True).as_euler("ZYX", degrees=True)[0]
            self.cam.azimuth = azi + (161 if name == "basketball" else 144)
            self.cam.elevation = -10
            self.cam.distance = 3.54
            xy = gaussian_filter1d(qpos[:, :2], 6, axis=0, mode="nearest")
            z = 0.86 + 0.30 * (gaussian_filter1d(qpos[:, 2], 8, mode="nearest") - 1.015)
            self.center = np.c_[xy, z]
            if name == "basketball":
                self.center[:, 2] += 0.09
            if name == "box_lift":
                self.center[:, 0] += 0.23

    def fit(self, model, d, sc, qpos, xyz, quat, aspect, last_hold):
        """Lab view, using the projected extent of all moving visual parts."""
        from itertools import product

        from scipy.ndimage import gaussian_filter1d, maximum_filter1d

        signs = np.array(list(product([-1, 1], repeat=3)))
        gids = np.flatnonzero(np.isin(model.geom_type, [mj.mjtGeom.mjGEOM_MESH, mj.mjtGeom.mjGEOM_BOX]))
        bounds = []
        for g in gids:
            if model.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
                bounds.append(model.geom_size[g] * signs)
            else:
                mesh = model.geom_dataid[g]
                start = model.mesh_vertadr[mesh]
                v = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
                bounds.append((v.min(0) + v.max(0) + signs * np.ptp(v, axis=0)) * 0.5)
        bounds = np.array(bounds)
        ball = np.array([model.body(model.geom_bodyid[g]).name == "basketball" for g in gids])
        dist = []
        for k in range(len(qpos)):
            pose(model, d, qpos[k], xyz[k], quat[k])
            mj.mjv_updateCamera(model, d, self.at(k), sc)
            left, right = sc.camera
            origin = (left.pos + right.pos) * 0.5
            f = left.forward / np.linalg.norm(left.forward)
            side = np.cross(f, left.up)
            side /= np.linalg.norm(side)
            up = np.cross(side, f)
            slope = (left.frustum_top - left.frustum_bottom) / (2 * left.frustum_near)
            pts = bounds @ d.geom_xmat[gids].reshape(-1, 3, 3).transpose(0, 2, 1) + d.geom_xpos[gids, None]
            # After the final throw the camera stays on the dancer.
            if k > last_hold:
                pts = pts[~ball]
            pts = pts.reshape(-1, 3) - origin
            depth = pts @ f
            extra = max(
                0.0,
                (np.abs(pts @ side) / (slope * aspect * 0.90) - depth).max(),
                (np.abs(pts @ up) / (slope * 0.74) - depth).max(),
            )
            dist.append(self.cam.distance + extra)
        smoothed = gaussian_filter1d(maximum_filter1d(dist, 21, mode="nearest"), 4, mode="nearest")
        self.dist = np.maximum(dist, smoothed) + 0.025

    def at(self, i):
        if self.dist is not None:
            self.cam.distance = float(self.dist[i])
        self.cam.lookat[:] = self.center[i]
        return self.cam


def footprint(model, d, sc):
    sc.flags[mj.mjtRndFlag.mjRND_FOG] = True
    sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    for name in ("LINK_BASE", "LINK_FOOT_L", "LINK_FOOT_R"):
        body = d.body(name)
        is_foot = name != "LINK_BASE"
        weight = np.clip(1 - (body.xpos[2] - 0.05) / 0.36, 0.12, 1) if is_foot else 0.72
        rad = (0.16, 0.082) if is_foot else (0.41, 0.23)
        co, si = body.xmat[0], body.xmat[3]
        co, si = np.array([co, si]) / np.hypot(co, si)
        basis = np.array([co, -si, 0, si, co, 0, 0, 0, 1.0])
        for j in range(8):
            scale = 1.24 * (1.0 - j * 0.095)
            geom = sc.geoms[sc.ngeom]
            mj.mjv_initGeom(
                geom,
                mj.mjtGeom.mjGEOM_ELLIPSOID,
                np.array([rad[0] * scale, rad[1] * scale, 0.00012]),
                np.array([*body.xpos[:2], 0.001 + j * 0.00031 + (0.003 if is_foot else 0)]),
                basis,
                np.array([0.075, 0.093, 0.105, 0.045 * weight], np.float32),
            )
            geom.category = mj.mjtCatBit.mjCAT_DECOR
            sc.ngeom += 1


def pose(model, d, qpos, xyz, quat):
    d.qpos[:] = qpos
    d.mocap_pos[:] = xyz
    d.mocap_quat[:] = quat[:, [3, 0, 1, 2]]
    # The single-clip SuperMimic renderer calls mj_kinematics only.
    # Updating the directional light here would overexpose its checkerboard.
    mj.mj_kinematics(model, d)
    if model.nlight == 2:
        mj.mj_comPos(model, d)
        mj.mj_camlight(model, d)
