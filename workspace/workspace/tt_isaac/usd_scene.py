"""Standard USD Physics input and explicit recorded-state playback output."""
from dataclasses import replace
import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from .physics import initial_spatial_state, lane_spacing, joint_anchors


def author_scene(path, config):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr().Set(abs(config.gravity))
    material = UsdShade.Material.Define(stage, "/World/Material")
    mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateRestitutionAttr().Set(config.restitution)
    effective_friction = config.friction if config.scenario != "drop" else 0.0
    mat.CreateStaticFrictionAttr().Set(effective_friction)
    mat.CreateDynamicFrictionAttr().Set(effective_friction)
    shader = UsdShade.Shader.Define(stage, "/World/Material/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.10, 0.76, 0.65))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    positions, velocities = initial_spatial_state(config)
    positions, velocities = positions.reshape(-1, 3), velocities.reshape(-1, 3)
    columns = math.ceil(math.sqrt(config.environments))
    for index, position in enumerate(positions):
        cube = UsdGeom.Cube.Define(stage, f"/World/Body_{index:05d}")
        cube.CreateSizeAttr().Set(2 * config.half_extent)
        cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
        body = UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        body.CreateVelocityAttr().Set(Gf.Vec3f(*map(float, velocities[index])))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        mass = config.mass_ratio if config.scenario == "collision" and index % 2 else 1.0
        if config.scenario == "prismatic":
            mass = config.joint_mass
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr().Set(mass)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    if config.scenario == "prismatic":
        for index, anchor in enumerate(joint_anchors(config)):
            joint = UsdPhysics.PrismaticJoint.Define(stage, f"/World/Joint_{index:05d}")
            joint.CreateBody1Rel().SetTargets([f"/World/Body_{index:05d}"])
            joint.CreateAxisAttr().Set("X")
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float, anchor)))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
            joint.CreateLowerLimitAttr().Set(-config.joint_limit)
            joint.CreateUpperLimitAttr().Set(config.joint_limit)
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
            drive.CreateStiffnessAttr().Set(config.joint_stiffness)
            drive.CreateDampingAttr().Set(config.joint_damping)
            drive.CreateTargetPositionAttr().Set(0)
            drive.CreateTargetVelocityAttr().Set(0)
            joint.GetPrim().CreateAttribute("tt:externalForce", Sdf.ValueTypeNames.Float).Set(config.joint_force)
    # The plane's top is exactly ground_z; cubes' support height is half_extent.
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.CreateSizeAttr().Set(1.0)
    spacing = lane_spacing(config)
    center = (columns - 1) * spacing / 2
    extent = columns * spacing + 2
    if config.scenario == "collision":
        # A light body struck by an opposing heavy body can leave at nearly
        # three times the incoming speed; keep the finite USD ground underneath.
        margin = 3*config.horizontal_speed*config.steps*config.dt + 2
        extent = (columns-1)*spacing + 2*margin
    ground.AddTranslateOp().Set(Gf.Vec3d(center, center, config.ground_z - 0.1))
    ground.AddScaleOp().Set(Gf.Vec3f(extent, extent, 0.2))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(material)
    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr().Set(600)
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr().Set(1500)
    stage.GetRootLayer().customLayerData = {
        "model": "Independent fixed-orientation cubes; " + config.scenario,
        "source": "Tenstorrent physics prototype / Isaac Sim USD Physics",
    }
    stage.GetRootLayer().Save()
    return stage


def read_initial_state(path, config):
    """Read authored USD positions/velocities instead of bypassing the scene."""
    stage = Usd.Stage.Open(str(path))
    positions, velocities = [], []
    for index in range(config.environments * config.bodies_per_environment):
        prim = stage.GetPrimAtPath(f"/World/Body_{index:05d}")
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Missing rigid body {index}")
        positions.append(tuple(prim.GetAttribute("xformOp:translate").Get()))
        velocities.append(tuple(UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr().Get()))
    p, v = np.array(positions, dtype=np.float32), np.array(velocities, dtype=np.float32)
    if config.scenario == "collision":
        return p.reshape(config.environments, 2, 3), v.reshape(config.environments, 2, 3)
    return (p[:, 2].copy(), v[:, 2].copy()) if config.scenario == "drop" else (p, v)


def read_joint_anchors(path, config):
    if config.scenario != "prismatic":
        return None
    stage = Usd.Stage.Open(str(path))
    result = []
    for index in range(config.environments):
        joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(f"/World/Joint_{index:05d}"))
        if not joint or joint.GetAxisAttr().Get() != "X":
            raise ValueError("Expected an authored X-axis prismatic joint")
        result.append(tuple(joint.GetLocalPos0Attr().Get()))
    return np.asarray(result, dtype=np.float32)


def export_playback(path, config, frames):
    count = len(frames[0]["z"])
    environment_count = count // config.bodies_per_environment
    stage = author_scene(path, replace(config, environments=environment_count))
    stage.SetTimeCodesPerSecond(1 / config.dt)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(frames[-1]["step"])
    for index in range(count):
        prim = stage.GetPrimAtPath(f"/World/Body_{index:05d}")
        # Recorded physical state: prevent a viewer from simulating it a second time.
        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr().Set(False)
        attr = prim.GetAttribute("xformOp:translate")
        initial = attr.Get()
        for frame in frames:
            if "position_xyz" in frame:
                position = Gf.Vec3d(*map(float, frame["position_xyz"][index]))
            else:
                position = Gf.Vec3d(initial[0], initial[1], frame["z"][index])
            attr.Set(position, frame["step"])
    if config.scenario == "prismatic":
        for index in range(environment_count):
            joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(f"/World/Joint_{index:05d}"))
            joint.CreateJointEnabledAttr().Set(False)
            if "joint_q" in frames[0]:
                position = frames[0]["position_xyz"][index]
                q = frames[0]["joint_q"][index]
                joint.CreateLocalPos0Attr().Set(Gf.Vec3f(position[0]-q, position[1], position[2]))
    if "position_xyz" in frames[0]:
        recorded = np.array([f["position_xyz"] for f in frames], dtype=np.float64)
        lo = recorded[:, :, :2].min(axis=(0, 1)) - 2
        hi = recorded[:, :, :2].max(axis=(0, 1)) + 2
        ground = stage.GetPrimAtPath("/World/Ground")
        ground.GetAttribute("xformOp:translate").Set(
            Gf.Vec3d(float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), config.ground_z - 0.1))
        ground.GetAttribute("xformOp:scale").Set(Gf.Vec3f(float(hi[0] - lo[0]), float(hi[1] - lo[1]), 0.2))
    stage.GetRootLayer().customLayerData = {
        "mode": "Recorded NPU physical-state playback; not a live PhysicsManager backend",
        "displayed_environments": environment_count,
        "displayed_bodies": count,
        "simulated_environments": config.environments,
    }
    stage.GetRootLayer().Save()
    return {"exported_bodies": count, "samples": len(frames), "mode": "recorded NPU states"}
