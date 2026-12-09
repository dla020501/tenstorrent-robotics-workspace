"""Convert the repository's corrected Go2 + D1 USD asset to MuJoCo.

The generated XML retains source link/joint names, inertias, joint frames,
collision primitives, convex collision meshes and full resolution visuals.
Only asset conversion requires usd-core. ``append_robot`` has no USD dependency.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT / "drail_extensions/drail_extensions/research_bikram/assets/usds/go2/go2_d1_center_contact_pad_flat_corrected.usda"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "assets"
LEG_JOINT_NAMES = [f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")]
ARM_JOINT_NAMES = [f"arm_{i}_joint" for i in range(1, 7)]
ARM_COMMAND_LIMITS = {f'arm_{i}_joint':(-2.35,2.35) if i in (1,4,6) else (-1.57,1.57) for i in range(1,7)}
HOME_JOINT_POSITIONS = {
    **{f"{leg}_hip_joint": (-0.1 if "R" == leg[1] else 0.1) for leg in ("FR", "FL", "RR", "RL")},
    **{f"{leg}_thigh_joint": (0.8 if leg[0] == "F" else 1.0) for leg in ("FR", "FL", "RR", "RL")},
    **{f"{leg}_calf_joint": -1.5 for leg in ("FR", "FL", "RR", "RL")},
    **dict(zip(ARM_JOINT_NAMES, (0.0, math.pi / 6, math.pi / 9, 0.0, -5 * math.pi / 18, 0.0))),
}


def _numbers(value):
    return " ".join(f"{float(x):.12g}" for x in np.asarray(value).ravel())


def _quat_matrix(q):
    q = np.asarray(q, dtype=float)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _matrix_quat(r):
    # Eigenvalue form remains stable for 180 degree link rotations.
    r = np.asarray(r)
    k = np.array([[r[0,0]-r[1,1]-r[2,2], r[1,0]+r[0,1], r[2,0]+r[0,2], r[2,1]-r[1,2]],
                  [r[1,0]+r[0,1], r[1,1]-r[0,0]-r[2,2], r[2,1]+r[1,2], r[0,2]-r[2,0]],
                  [r[2,0]+r[0,2], r[2,1]+r[1,2], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
                  [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], np.trace(r)]]) / 3
    _, v = np.linalg.eigh(k)
    q = v[:, -1][[3, 0, 1, 2]]
    return q if q[0] >= 0 else -q


def _gf_quat(q):
    return np.array([q.GetReal(), *q.GetImaginary()], dtype=float)


def _joint_frame(prim, suffix):
    p = prim.GetAttribute(f"physics:localPos{suffix}").Get()
    q = prim.GetAttribute(f"physics:localRot{suffix}").Get()
    t = np.eye(4)
    t[:3, 3] = tuple(p) if p is not None else (0, 0, 0)
    t[:3, :3] = _quat_matrix(_gf_quat(q)) if q is not None else np.eye(3)
    return t


def _write_xml(root, path):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def append_robot(worldbody, asset, actuator, *, prefix, pos=(0, 0, 0.4),
                 quat=(1, 0, 0, 0), contype=2, conaffinity=5, assets_dir=DEFAULT_OUTPUT):
    """Append the converted robot to a caller's MuJoCo tree.

    Names are prefixed verbatim (e.g. ``robot0/FR_hip_joint``). Set collision
    masks to 2/5 and 4/3 for two robots, and 1/all for floor/payload, to match
    the source's disabled self collisions while retaining robot interaction.
    Mesh filenames are made absolute so scene files can live anywhere.
    Returned joint order is the original 12 leg + 6 arm action order.
    """
    assets_dir = Path(assets_dir)
    src = ET.parse(assets_dir / "robot.xml").getroot()
    body = copy.deepcopy(src.find("worldbody/body"))
    body.set("pos", _numbers(pos))
    body.set("quat", _numbers(quat))
    for node in body.iter():
        if "name" in node.attrib:
            node.set("name", prefix + node.get("name"))
        if node.tag == "geom" and int(node.get("contype", "0")):
            node.set("contype", str(contype))
            node.set("conaffinity", str(conaffinity))
    worldbody.append(body)
    # Identical mesh data are shared by every robot in a scene.
    existing = {node.get("name") for node in asset}
    for mesh in src.findall("asset/mesh"):
        if mesh.get("name") not in existing:
            node = copy.deepcopy(mesh)
            node.set("file", str((assets_dir / node.get("file")).resolve()))
            asset.append(node)
            existing.add(node.get("name"))
    for node in src.findall("actuator/*"):
        node = copy.deepcopy(node)
        # 원본 action의 clip은 물리 joint limit과 별개다. 특히 arm_6은
        # joint 하한 -1.217rad보다 작은 -2.35rad 목표로 한계에서 토크를 낸다.
        if node.get('joint') in ARM_COMMAND_LIMITS:
            node.set('ctrlrange',_numbers(ARM_COMMAND_LIMITS[node.get('joint')]))
        node.set("name", prefix + node.get("name"))
        node.set("joint", prefix + node.get("joint"))
        actuator.append(node)
    return {"base_body": prefix + "base", "contact_pad_body": prefix + "ContactPad",
            "leg_joints": [prefix + x for x in LEG_JOINT_NAMES],
            "arm_joints": [prefix + x for x in ARM_JOINT_NAMES],
            "actuator_modes": {**{prefix + x: "torque" for x in LEG_JOINT_NAMES},
                               **{prefix + x: "position" for x in ARM_JOINT_NAMES}},
            "home": {prefix + k: v for k, v in HOME_JOINT_POSITIONS.items()}}


def convert(source=DEFAULT_SOURCE, output=DEFAULT_OUTPUT):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "meshes").mkdir(exist_ok=True)
    stage = Usd.Stage.Open(str(source))
    robot_prim = stage.GetPrimAtPath("/go2_description")
    prims = list(Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()))
    cache = UsdGeom.XformCache()
    world = {str(p.GetPath()): np.asarray(cache.GetLocalToWorldTransform(p), dtype=float).T for p in prims if p.IsA(UsdGeom.Xformable)}
    bodies = {str(p.GetPath()): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = [p for p in prims if p.GetTypeName() in ("PhysicsRevoluteJoint", "PhysicsFixedJoint")]
    by_child, children = {}, {path: [] for path in bodies}
    for joint in joints:
        parents, childs = joint.GetRelationship("physics:body0").GetTargets(), joint.GetRelationship("physics:body1").GetTargets()
        if len(parents) != 1 or len(childs) != 1:
            raise ValueError(f"Unexpected non-tree joint: {joint.GetPath()}")
        parent, child = str(parents[0]), str(childs[0])
        if child in by_child:
            raise ValueError(f"Multiple parent joints for {child}")
        by_child[child] = (parent, joint)
        children[parent].append(child)
    roots = set(bodies) - set(by_child)
    if roots != {"/go2_description/base"}:
        raise ValueError(f"Unexpected articulation roots: {roots}")
    root = ET.Element("mujoco", model="decPLM_Go2_D1_corrected")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", fusestatic="false", inertiafromgeom="false")
    ET.SubElement(root, "option", timestep="0.005", gravity="0 0 -9.81", integrator="implicitfast")
    asset = ET.SubElement(root, "asset")
    worldbody = ET.SubElement(root, "worldbody")
    actuator = ET.SubElement(root, "actuator")
    mesh_files, geoms, body_audit, warnings = {}, {}, [], []
    warnings.append("PhysX and MuJoCo contact solvers differ; collision mesh convex hulls are rebuilt by MuJoCo. Policy transfer and transport success require evaluation.")

    def color(prim, collision):
        if collision:
            return (0.25, 0.3, 0.35, 1)
        try:
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            shader, _, _ = material.ComputeSurfaceSource()
            val = shader.GetInput("diffuseColor").Get()
            if val is not None:
                return (*val, 1)
        except Exception:
            pass
        return (0.25, 0.3, 0.35, 1)

    def mesh_asset(points, faces):
        points = np.asarray(points, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int32)
        key = hashlib.sha256(points.tobytes() + faces.tobytes()).hexdigest()[:20]
        name = "mesh_" + key
        if name in mesh_files:
            return name
        filename = f"meshes/{name}.obj"
        with (output / filename).open("w") as out:
            out.write("# Derived from the repository's corrected Go2+D1 USD; see ATTRIBUTION.md.\n")
            for point in points:
                out.write("v " + _numbers(point) + "\n")
            for face in faces:
                out.write("f " + " ".join(str(int(i) + 1) for i in face) + "\n")
        ET.SubElement(asset, "mesh", name=name, file=filename)
        mesh_files[name] = {"file": filename, "vertices": len(points), "triangles": len(faces)}
        return name

    def make_geom(body, prim, body_path):
        collision = prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetAttribute("physics:collisionEnabled").Get() is not False
        # Primitives in /visuals are rendered; authored collision geometry is also
        # visible when a source link (ContactPad) has no separate visuals.
        rel = np.linalg.inv(world[body_path]) @ world[str(prim.GetPath())]
        scales = np.linalg.norm(rel[:3, :3], axis=0)
        rot = rel[:3, :3] / scales
        if np.linalg.det(rot) < 0:
            scales[0] *= -1
            rot[:, 0] *= -1
        name = bodies[body_path].GetName() + "__" + str(prim.GetPath()).split(body_path + "/", 1)[1].replace("/", "__")
        attr = {"name": name, "pos": _numbers(rel[:3, 3]), "quat": _numbers(_matrix_quat(rot)),
                "contype": "2" if collision else "0", "conaffinity": "5" if collision else "0",
                "group": "3" if collision and bodies[body_path].GetName() != "ContactPad" else "2", "rgba": _numbers(color(prim, collision)),
                "density": "0"}
        if collision:
            attr.update(friction="1 0.005 0.0001", condim="3", margin="0", solref="0.01 1", solimp="0.9 0.95 0.001")
        typ = prim.GetTypeName()
        if typ == "Cube":
            attr.update(type="box", size=_numbers(abs(scales) * float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2))
        elif typ == "Sphere":
            radii = abs(scales) * float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
            attr.update(type="sphere" if np.ptp(radii) < 1e-8 else "ellipsoid", size=_numbers([radii[0]] if np.ptp(radii) < 1e-8 else radii))
        elif typ == "Cylinder":
            cylinder = UsdGeom.Cylinder(prim)
            axis = str(cylinder.GetAxisAttr().Get())
            axial = {"X": 0, "Y": 1, "Z": 2}[axis]
            radial = [i for i in range(3) if i != axial]
            if abs(abs(scales[radial[0]]) - abs(scales[radial[1]])) > 1e-7:
                raise ValueError(f"Elliptical cylinder requires tessellation: {prim.GetPath()}")
            align = np.eye(3)
            if axis == "X":
                align = _quat_matrix((math.sqrt(0.5), 0, math.sqrt(0.5), 0))
            elif axis == "Y":
                align = _quat_matrix((math.sqrt(0.5), -math.sqrt(0.5), 0, 0))
            attr.update(type="cylinder", quat=_numbers(_matrix_quat(rot @ align)),
                        size=_numbers([float(cylinder.GetRadiusAttr().Get()) * abs(scales[radial[0]]), float(cylinder.GetHeightAttr().Get()) * abs(scales[axial]) / 2]))
        elif typ == "Mesh":
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) * scales
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
            counts = mesh.GetFaceVertexCountsAttr().Get()
            faces, offset = [], 0
            for count in counts:
                for i in range(1, count - 1):
                    faces.append((indices[offset], indices[offset+i], indices[offset+i+1]))
                offset += count
            faces = np.asarray(faces, dtype=int)
            if mesh.GetOrientationAttr().Get() == "leftHanded" or np.prod(scales) < 0:
                faces = faces[:, [0, 2, 1]]
            attr.update(type="mesh", mesh=mesh_asset(points, faces))
        else:
            raise ValueError(f"Unsupported geometry: {typ}")
        ET.SubElement(body, "geom", **attr)
        result = {"usd_path": str(prim.GetPath()), "type": attr["type"], "collision": collision,
                  "position": rel[:3, 3].tolist(), "rotation": rot.tolist(),
                  "size": [float(x) for x in attr.get("size", "").split()],
                  "usd_collision_approximation": prim.GetAttribute("physics:approximation").Get()}
        geoms.setdefault(body_path, []).append(result)

    def contact_pad_inertial(mass, colliders):
        boxes = [g for g in colliders if g["collision"] and g["type"] == "box"]
        if len(boxes) != 2:
            raise ValueError("Expected exactly two source ContactPad boxes")
        volumes = np.array([np.prod(2 * np.array(g["size"])) for g in boxes])
        masses = mass * volumes / sum(volumes)
        centers = np.array([g["position"] for g in boxes])
        com = np.sum(masses[:, None] * centers, axis=0) / mass
        inertia = np.zeros((3, 3))
        for g, m, center in zip(boxes, masses, centers):
            x, y, z = 2 * np.array(g["size"])
            diag = m / 12 * np.array([y*y+z*z, x*x+z*z, x*x+y*y])
            r = np.array(g["rotation"])
            d = center - com
            inertia += r @ np.diag(diag) @ r.T + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        return com, inertia

    reconstructed = {"/go2_description/base": world["/go2_description/base"]}
    def make_body(path, parent_xml):
        prim = bodies[path]
        if path in by_child:
            parent_path, joint = by_child[path]
            rel = _joint_frame(joint, 0) @ np.linalg.inv(_joint_frame(joint, 1))
            reconstructed[path] = reconstructed[parent_path] @ rel
        else:
            rel = np.eye(4)
            rel[:3, 3] = (0, 0, 0.4)
            joint = None
        node = ET.SubElement(parent_xml, "body", name=prim.GetName(), pos=_numbers(rel[:3, 3]), quat=_numbers(_matrix_quat(rel[:3, :3])))
        if joint is None:
            ET.SubElement(node, "freejoint", name="root")
        elif joint.GetTypeName() == "PhysicsRevoluteJoint":
            frame = _joint_frame(joint, 1)
            axis = np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[joint.GetAttribute("physics:axis").Get()]]
            axis = frame[:3, :3] @ axis
            lo = math.radians(joint.GetAttribute("physics:lowerLimit").Get())
            hi = math.radians(joint.GetAttribute("physics:upperLimit").Get())
            ET.SubElement(node, "joint", name=joint.GetName(), type="hinge", pos=_numbers(frame[:3, 3]), axis=_numbers(axis), range=_numbers((lo, hi)), damping="0", armature="0", frictionloss="0")
            if joint.GetName().startswith("arm_"):
                ET.SubElement(actuator, "position", name=joint.GetName() + "_motor", joint=joint.GetName(),
                              kp="200", kv="25", ctrllimited="true", ctrlrange=_numbers(ARM_COMMAND_LIMITS[joint.GetName()]),
                              forcelimited="true", forcerange="-9.8 9.8")
            else:
                ET.SubElement(actuator, "motor", name=joint.GetName() + "_motor", joint=joint.GetName(),
                              gear="1", ctrllimited="true", ctrlrange="-23.5 23.5")
        # Traverse this rigid body's USD subtree, excluding nested rigid bodies.
        def visit(geom_prim):
            if geom_prim != prim and geom_prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return
            if geom_prim.GetTypeName() in ("Mesh", "Cube", "Cylinder", "Sphere"):
                make_geom(node, geom_prim, path)
            for child in geom_prim.GetFilteredChildren(Usd.TraverseInstanceProxies()):
                visit(child)
        visit(prim)
        mass = float(prim.GetAttribute("physics:mass").Get())
        com = np.asarray(prim.GetAttribute("physics:centerOfMass").Get(), dtype=float)
        diagonal = np.asarray(prim.GetAttribute("physics:diagonalInertia").Get(), dtype=float)
        quat = _gf_quat(prim.GetAttribute("physics:principalAxes").Get())
        inertia_origin = "USD PhysicsMassAPI"
        if not np.all(np.isfinite(com)) or np.any(diagonal <= 0) or np.linalg.norm(quat) < 1e-8:
            if prim.GetName() != "ContactPad":
                raise ValueError(f"Invalid source inertia for {path}")
            com, inertia = contact_pad_inertial(mass, geoms[path])
            vals, vecs = np.linalg.eigh(inertia)
            if np.linalg.det(vecs) < 0:
                vecs[:, 0] *= -1
            diagonal, quat = vals, _matrix_quat(vecs)
            inertia_origin = "Uniform density of the two exact source collision boxes; authored USD mass retained"
            warnings.append("ContactPad USD mass is 0.1kg but COM is -inf and inertia/quaternion are zero. MuJoCo inertia and COM are derived from the two source boxes at uniform density; this is an explicit source-data repair.")
        inertial = ET.Element("inertial", mass=_numbers([mass]), pos=_numbers(com), quat=_numbers(quat / np.linalg.norm(quat)), diaginertia=_numbers(diagonal))
        node.insert(0, inertial)
        # A named site gives the pad/body sensor a reproducible local origin.
        if prim.GetName() == "ContactPad":
            ET.SubElement(node, "site", name="contact_pad_site", pos="0 0 0", size="0.004", rgba="1 0.5 0 1")
        body_audit.append({"usd_path": path, "name": prim.GetName(), "mass": mass,
                           "center_of_mass": com.tolist(), "diagonal_inertia": diagonal.tolist(),
                           "inertia_source": inertia_origin,
                           "authored_pose_vs_joint_frame_position_error_m": float(np.linalg.norm(reconstructed[path][:3, 3]-world[path][:3, 3])),
                           "authored_pose_vs_joint_frame_rotation_error": float(np.linalg.norm(reconstructed[path][:3, :3]-world[path][:3, :3]))})
        for child in children[path]:
            make_body(child, node)
    make_body("/go2_description/base", worldbody)
    _write_xml(root, output / "robot.xml")
    audit = {
        "source": str(source.relative_to(REPO_ROOT)) if source.is_relative_to(REPO_ROOT) else str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "rigid_bodies": len(bodies), "revolute_joints": len(LEG_JOINT_NAMES) + len(ARM_JOINT_NAMES),
        "fixed_joints": sum(j.GetTypeName() == "PhysicsFixedJoint" for j in joints),
        "total_mass_kg": sum(b["mass"] for b in body_audit), "body_audit": body_audit,
        "geometry": {bodies[path].GetName(): data for path, data in geoms.items()},
        "collision_geoms": sum(g["collision"] for data in geoms.values() for g in data),
        "visual_geoms": sum(not g["collision"] for data in geoms.values() for g in data),
        "meshes": mesh_files, "leg_joint_order": LEG_JOINT_NAMES, "arm_joint_order": ARM_JOINT_NAMES,
        "home_joint_positions": HOME_JOINT_POSITIONS, "warnings": warnings,
        "actuators": {"legs": {"type": "torque motor", "torque_limit_nm": 23.5, "controller_kp": 25, "controller_kd": 0.5},
                      "arms": {"type": "implicit position servo", "kp": 200, "kv": 25, "force_limit_nm": 9.8,
                               "source_task_override": "Finetuning Scene.__post_init__ doubles asset effort_limit4.9 to9.8Nm and sets velocity_limit150deg/s",
                               "source_velocity_limit_rad_s": math.radians(150),
                               "integrator": "implicitfast", "control_range": "source action clipping; physical joint limits are separate",
                               "source_command_limits_rad":ARM_COMMAND_LIMITS}},
        "limitations": ["Source PhysX solver settings, restitution combination and contact friction laws are not identical to MuJoCo.",
                        "The source D1 PhysX implicit PD actuator is mapped to a MuJoCo position servo using implicitfast; actuator dynamics and force clipping are solver dependent.",
                        "MuJoCo does not enforce the source per-joint maximum velocity of 150deg/s. Command clipping alone does not provide that physical constraint.",
                        "Source leg DCMotor velocity-dependent saturation is implemented by the environment controller, not asset motors.",
                        "Source material textures and per-face material partitions are omitted; geometry and directly bound diffuse colors are retained."]}
    (output / "conversion_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    audit = convert(args.source, args.output)
    print(json.dumps({k: audit[k] for k in ("rigid_bodies", "revolute_joints", "fixed_joints", "collision_geoms", "visual_geoms", "total_mass_kg", "warnings")}, indent=2))


if __name__ == "__main__":
    main()
