from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def make_isaac_urdf(urdf_path: Path) -> Path:
    """Create an Isaac-friendly URDF with repo-relative meshes and no mimic tags."""

    urdf_path = urdf_path.expanduser().resolve()
    package_dir = urdf_path.parents[1]
    out_dir = REPO_ROOT / "generated" / "isaaclab"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{urdf_path.stem}_isaac_nomimic.urdf"

    tree = ET.parse(urdf_path)
    root = tree.getroot()
    package_name = package_dir.name
    package_prefix = f"package://{package_name}/"

    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib.get("filename")
        if filename and filename.startswith(package_prefix):
            rel_path = filename[len(package_prefix) :]
            mesh_path = (package_dir / rel_path).resolve()
            mesh.set("filename", os.path.relpath(mesh_path, out_dir).replace(os.sep, "/"))

    for joint in root.findall(".//joint"):
        for mimic in list(joint.findall("mimic")):
            joint.remove(mimic)

    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="unicode", xml_declaration=True)
    return out_path
