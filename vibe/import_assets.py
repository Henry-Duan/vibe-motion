"""Pack or extract the self-contained T800 Pro visual model."""

import argparse
import json
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .rig import ASSET, SPEC


def collect(lab):
    """Verify a flat asset directory and keep only portable paths in the model."""
    m = json.loads((lab / "visual-provenance.json").read_bytes())
    if m["revision"] != SPEC["revision"]:
        raise ValueError("Unexpected T800 Pro asset revision")

    def check(file, h):
        data = file.read_bytes()
        if sha256(data).hexdigest() != h:
            raise ValueError(f"Asset hash mismatch for {file.name}")
        return data

    check(ASSET / "tracking.xml", m["tracking_sha256"])
    check(ASSET / "t800pro.urdf", m["urdf_sha256"])
    xml = check(lab / "t800pro-lab-render.xml", m["xml_sha256"])
    root = ET.fromstring(xml)
    hashes = {Path(k).name: v for k, v in m["sources"].items()}
    hashes.update(m["meshes"])
    files = {}
    for elem in root.findall("asset/*[@file]"):
        key = Path(elem.get("file").replace("\\", "/")).name
        files[key] = check(lab / key, hashes[key])
        elem.set("file", key)
    if len(files) != 100:
        raise ValueError("Incomplete T800 Pro visual model")
    xml = ET.tostring(root, encoding="utf-8")
    m["xml_sha256"] = sha256(xml).hexdigest()
    files["t800pro-lab-render.xml"] = xml
    files["visual-provenance.json"] = (json.dumps(m, indent=2) + "\n").encode()
    # Replay and validation can read the current archive throughout the refresh.
    with TemporaryDirectory(dir=ASSET) as tmp:
        archive = Path(tmp) / "lab.zip"
        with ZipFile(archive, "w") as z:
            for key, value in sorted(files.items()):
                meta = ZipInfo(key)
                meta.compress_type = ZIP_DEFLATED
                z.writestr(meta, value)
        archive.replace(ASSET / "lab.zip")
    print(f"Validated {len(m['meshes'])} OBJ, 5 STL, 2 PNG.")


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
    with ZipFile(ASSET / "lab.zip") as z:
        (folder / "visual-provenance.json").write_bytes(z.read("visual-provenance.json"))
    model = mj.MjModel.from_xml_path(str(asset))
    assert model.nq == 32
    print(asset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--unpack", type=Path, help="write a standalone T800 Pro XML and relative mesh files")
    mode.add_argument("--refresh", type=Path, metavar="DIR", help="repack a verified visual asset directory")
    args = parser.parse_args()
    if args.refresh:
        collect(args.refresh)
    else:
        unpack(args.unpack)
