"""Independent triangle tests on the cached laboratory visual geometry."""

from functools import lru_cache
from itertools import combinations
from xml.etree import ElementTree as ET

import fcl
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .rig import ASSET, BODY, RADIUS, SIDE, SIGN, WRISTS, M, scene_kind
from .surface import hand_mesh, is_hand, mesh_object, meshes, nearest


@lru_cache(maxsize=1)
def bodies():
    return {n: mesh_object(parts) for n, parts in meshes().items() if n in BODY}


def allowed_pairs():
    # Apply the tracking model's exclusions to entire welded assemblies,
    # e.g. the foot is rigidly attached to the ankle roll housing.
    def weld(name):
        return int(M.body_weldid[M.body(name).id])

    skip = {
        frozenset(weld(e.get(b)) for b in ("body1", "body2"))
        for e in ET.parse(ASSET / "tracking.xml").findall("contact/exclude")
    }
    for a, b in combinations(bodies(), 2):
        i, j = weld(a), weld(b)
        if i == j or i == M.body_weldid[M.body_parentid[j]] or j == M.body_weldid[M.body_parentid[i]]:
            continue
        if frozenset((i, j)) not in skip:
            yield a, b


class Surfaces:
    def __init__(self, data):
        self.clip = data
        self.p = data["body_pos"]
        self.r = Rotation.from_quat(data["body_quat"].reshape(-1, 4)).as_matrix().reshape(*self.p.shape, 3)
        self.bounds = {}
        for name in bodies():
            points = np.concatenate([v for v, f in meshes()[name]])
            center = (points.min(0) + points.max(0)) / 2
            extent = np.ptp(points, axis=0) / 2
            j = BODY.index(name)
            self.bounds[name] = (self.r[:, j] @ center + self.p[:, j], abs(self.r[:, j]) @ extent)

    def at(self, name, k):
        j = BODY.index(name)
        obj = bodies()[name]
        obj.setTransform(fcl.Transform(self.r[k, j], self.p[k, j]))
        return obj

    def self_test(self):
        req = fcl.CollisionRequest()
        count = 0
        for a, b in allowed_pairs():
            p, u = self.bounds[a]
            q, v = self.bounds[b]
            for k in np.flatnonzero((abs(p - q) < u + v).all(1)):
                count += 1
                if fcl.collide(self.at(a, k), self.at(b, k), req, fcl.CollisionResult()):
                    raise ValueError(f"Visual mesh intersection at frame {k} between {a} and {b}")
        return count

    def in_link(self, name, points):
        j = BODY.index(name)
        return np.einsum("nji,nj->ni", self.r[:, j], points - self.p[:, j])

    def basketball(self):
        ball = self.clip["object_pos"][:, 0]
        held = self.clip["hand_contact"]
        errors = []
        gap = 1.0
        for i, name in enumerate(WRISTS):
            c = self.in_link(name, ball)
            h = nearest(hand_mesh(i), c)
            d = np.linalg.norm(h - c, axis=-1) - RADIUS
            if not held[:, i].all():
                gap = min(gap, d[~held[:, i]].min())
            if held[:, i].any():
                errors.append(abs(d[held[:, i]]).max())
            j = BODY.index(name)
            pts = self.p[:, j] + np.einsum("nij,nj->ni", self.r[:, j], h)
            np.testing.assert_allclose(
                pts[held[:, i]], self.clip["contact_points"][held[:, i], i, 0], atol=1.0e-6
            )
        clearance = 0.10
        for name, obj in bodies().items():
            if any(is_hand(name, side) for side in SIDE):
                continue
            p, u = self.bounds[name]
            take = np.linalg.norm(np.maximum(0, abs(ball - p) - u), axis=-1) < RADIUS + clearance
            if take.any():
                obj.setTransform(fcl.Transform())
                c = self.in_link(name, ball)[take]
                d = np.linalg.norm(nearest(obj, c) - c, axis=1) - RADIUS
                clearance = min(clearance, d.min())
        assert max(errors) < 0.00005 and gap > 0.00025 and clearance > 0, (errors, gap, clearance)
        return {
            "max_hand_gap_mm": float(max(errors) * 1.0e3),
            "free_hand_min_gap_mm": float(gap * 1.0e3),
            "ball_to_nonhand_min_mm": float(clearance * 1.0e3),
        }

    def carton(self):
        from .scene import pose, scene

        clip = self.clip
        xyz = clip["object_pos"]
        size = clip["object_size"]
        contact = clip["hand_contact"].all(1)
        rel = clip["contact_points"][contact] - xyz[contact, 0, None, None]
        error = np.abs(rel[:, :, :, 1] * SIGN[None, :, None] - size[0, 1] / 2)
        slip = np.linalg.norm(rel - rel[0], axis=-1).max()
        assert error.max() < 0.00005 and slip < 0.0001
        assert np.all(abs(rel[:, :, :, ::2]) < size[0, ::2] / 2)
        model = scene("box_lift", size)
        d = mj.MjData(model)
        pose(model, d, clip["qpos"][0], xyz[0], clip["object_quat"][0])
        table = model.body("table").id
        boxes = [("carton", size[0], xyz[:, 0])]
        for g in np.flatnonzero(model.geom_bodyid == table):
            assert model.geom_type[g] == mj.mjtGeom.mjGEOM_BOX
            np.testing.assert_allclose(d.geom_xmat[g].reshape(3, 3), np.eye(3))
            boxes.append(("table", 2 * model.geom_size[g], np.tile(d.geom_xpos[g], (len(xyz), 1))))
        req = fcl.CollisionRequest()
        # Test the full table including all legs and rails. The allowed 0.05 mm
        # numerical tolerance applies only on the box side planes.
        for key, dim, center in boxes:
            sh = dim - np.array([0, 0.0001, 0]) if key == "carton" else dim
            obstacle = fcl.CollisionObject(fcl.Box(*sh))
            for name, (p, u) in self.bounds.items():
                for k in np.flatnonzero((abs(p - center) < u + dim / 2).all(1)):
                    obstacle.setTranslation(center[k].copy())
                    if fcl.collide(self.at(name, k), obstacle, req, fcl.CollisionResult()):
                        raise ValueError(f"Intersection with {key} at frame {k} on {name}")
        z = xyz[:, 0, 2] - size[0, 2] / 2 - xyz[:, 1, 2] - size[1, 2] / 2
        assert z.min() > -1.0e-8 and np.all((z > 1.0e-10) == ~clip["box_table_contact"])
        assert np.all(contact[z > 0.00001])
        return {
            "max_hand_gap_mm": float(error.max() * 1.0e3),
            "max_grip_slip_mm": float(slip * 1.0e3),
            "peak_lift_m": float(z.max()),
            "final_lift_m": float(z[-1]),
        }

    def run(self):
        result = {"mesh_pairs_tested_after_culling": self.self_test(), "mesh_intersections": 0}
        kind = scene_kind(self.clip["object_names"])
        if kind == "basketball":
            result.update(self.basketball())
        elif kind == "box_lift":
            result.update(self.carton())
        return result
