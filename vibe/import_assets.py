"""Freeze the T800 Pro evaluation meshes and SuperMimic's MuJoCo stage."""

import argparse
import json
import runpy
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .rig import ASSET

LAB = Path("/storage/engineai-humanoid-toolkit/outputs/mimic_planner_20261215/v2/visual")
SUPER = Path("/storage/supermimic/tools/render.py")


def collect(lab=LAB, render=SUPER):
    m = json.loads((lab / "visual-provenance.json").read_bytes())

    def check(file, h):
        data = file.read_bytes()
        if sha256(data).hexdigest() != h:
            raise ValueError(f"Asset hash mismatch for {file.name}")
        return data

    check(ASSET / "tracking.xml", m["tracking_sha256"])
    check(ASSET / "t800pro.urdf", m["urdf_sha256"])
    xml = check(lab / "t800pro-lab-render.xml", m["xml_sha256"])
    files = {}
    for elem in ET.fromstring(xml).findall("asset/*[@file]"):
        path = lab / elem.get("file")
        digest = m["meshes"].get(path.name) or m["sources"][path.parent.name + "/" + path.name]
        files[path.name] = check(path, digest)
    assert len(files) == 100
    # Keep the lab XML byte-identical, resolving old absolute paths in memory.
    files["t800pro-lab-render.xml"] = xml
    files["visual-provenance.json"] = (lab / "visual-provenance.json").read_bytes()
    with ZipFile(ASSET / "lab.zip", "w") as z:
        for key, value in sorted(files.items()):
            meta = ZipInfo(key)
            meta.compress_type = ZIP_DEFLATED
            z.writestr(meta, value)
    (ASSET / "supermimic.xml").write_bytes(stage_snapshot(render))
    print(f"Validated {len(m['meshes'])} OBJ, 5 STL, 2 PNG. Sourced from {render}.")


def stage_snapshot(render=SUPER):
    # Import only the surroundings. The source's G1 and its policy ghost
    # don't represent either a T800 or a second trajectory here.
    visual = ET.fromstring(runpy.run_path(str(render))["two_robot_xml"]())
    scene = ET.Element("mujoco")
    scene.append(visual.find("visual"))
    for group, tags in [("asset", ["texture", "material"]), ("worldbody", ["light", "geom"])]:
        node = ET.SubElement(scene, group)
        for tag in tags:
            for elem in visual.findall(group + "/" + tag):
                node.append(elem)
    ET.indent(scene, space="  ")
    return ET.tostring(scene, encoding="utf-8")


def unpack(folder):
    """Materialize the archived lab model for a standalone MuJoCo viewer."""
    import mujoco as mj

    from .scene import load_lab

    root, files = load_lab()
    folder.mkdir(exist_ok=True, parents=True)
    for key, value in files.items():
        (folder / key).write_bytes(value)
    asset = folder / "t800pro-lab-render.xml"
    ET.ElementTree(root).write(asset, encoding="utf-8")
    model = mj.MjModel.from_xml_path(str(asset))
    assert model.nq == 32
    print(asset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--unpack", type=Path, help="write a standalone T800 Pro XML and relative mesh files")
    mode.add_argument(
        "--refresh", action="store_true", help="refresh the snapshot from the development machine"
    )
    args = parser.parse_args()
    if args.refresh:
        collect()
    else:
        unpack(args.unpack)
