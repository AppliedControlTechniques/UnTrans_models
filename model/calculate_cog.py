import xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path


def parse_vec(text, default):
    if text is None:
        return np.array(default, dtype=float)
    return np.array([float(x) for x in text.split()], dtype=float)


def quat_to_rot(q):
    # MuJoCo quat = [w, x, y, z]
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w,     2*x*z + 2*y*w],
        [2*x*y + 2*z*w,     1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w,     2*y*z + 2*x*w,     1 - 2*x*x - 2*y*y]
    ])


def get_local_transform(elem):
    pos = parse_vec(elem.get("pos"), [0, 0, 0])

    if elem.get("quat") is not None:
        quat = parse_vec(elem.get("quat"), [1, 0, 0, 0])
        rot = quat_to_rot(quat / np.linalg.norm(quat))
    else:
        rot = np.eye(3)

    return pos, rot


def collect_masses(body, parent_pos, parent_rot, items):
    body_pos, body_rot = get_local_transform(body)

    world_pos = parent_pos + parent_rot @ body_pos
    world_rot = parent_rot @ body_rot

    # Obsługa <inertial mass="..." pos="..."/>
    inertial = body.find("inertial")
    if inertial is not None and inertial.get("mass") is not None:
        mass = float(inertial.get("mass"))
        local_com = parse_vec(inertial.get("pos"), [0, 0, 0])
        global_com = world_pos + world_rot @ local_com
        items.append((mass, global_com, f"body:{body.get('name', 'unnamed')}"))

    # Obsługa <geom mass="..." pos="..."/>
    for geom in body.findall("geom"):
        if geom.get("mass") is None:
            continue

        mass = float(geom.get("mass"))
        geom_pos, geom_rot = get_local_transform(geom)

        global_com = world_pos + world_rot @ geom_pos
        items.append((mass, global_com, f"geom:{geom.get('name', 'unnamed')}"))

    # Rekurencyjnie dzieci <body>
    for child in body.findall("body"):
        collect_masses(child, world_pos, world_rot, items)


def compute_com(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("No <worldbody> in the XML file.")

    items = []

    for body in worldbody.findall("body"):
        collect_masses(
            body=body,
            parent_pos=np.zeros(3),
            parent_rot=np.eye(3),
            items=items
        )

    if not items:
        raise ValueError("No components with an assigned mass found.")

    total_mass = sum(m for m, _, _ in items)
    com = sum(m * pos for m, pos, _ in items) / total_mass

    return total_mass, com, items


if __name__ == "__main__":
    xml_file = "pro_model.xml"
    xml_file = Path("X:/PUT_YOUR_FOLDER_HERE/model/pro_model.xml")
    xml_file = "./utils/pro_model_after_verification.xml"
    total_mass, com, items = compute_com(xml_file)

    print("Elements with mass assigned:")
    for mass, pos, name in items:
        print(f"{name:25s} mass={mass:.4f} kg   pos={pos}")

    print()
    print(f"Total mass: {total_mass:.4f} kg")
    print(f"Centre of mass COM: x={com[0]:.5f}, y={com[1]:.5f}, z={com[2]:.5f} m")