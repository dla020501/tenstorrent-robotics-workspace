"""공개 USD 로봇 두 대를 CPU PhysX 진단용 장면에 배치한다.

이 장면은 Isaac Lab 원본 실행의 대체 재현 결과가 아니다. 관측·제어·접촉을
원본 PhysX 자산에 대조하기 위한 독립 엔진 진단이며 원본 자산은 수정하지 않는다.
"""
import math
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Sdf
from .convert_assets import DEFAULT_SOURCE,HOME_JOINT_POSITIONS
from .paths import OUTPUTS


def build_scene(output=None,box_mass=1.,unique_materials=False):
    output=Path(output or OUTPUTS/'reproduction/physx_reference/scene-task-nominal.usda')
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.)
    world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
    scene=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene')
    scene.GetPrim().AddAppliedSchema('PhysxSceneAPI')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
    for name,kind,value in [('physxScene:enableGPUDynamics',Sdf.ValueTypeNames.Bool,False),('physxScene:enableStabilization',Sdf.ValueTypeNames.Bool,False),('physxScene:solverType',Sdf.ValueTypeNames.Token,'TGS')]:
        scene.GetPrim().CreateAttribute(name,kind).Set(value)
    material=UsdPhysics.MaterialAPI.Apply(stage.DefinePrim('/World/Material','Material'))
    material.CreateStaticFrictionAttr(1.);material.CreateDynamicFrictionAttr(1.);material.CreateRestitutionAttr(0.)
    # 원본 terrain과 payload USD 모두 multiply다. 계수만 복사하면 SDK 기본
    # average가 적용되어, 예를 들어 로봇 0.5와 지면 1.0이 0.75가 된다.
    material.GetPrim().AddAppliedSchema('PhysxMaterialAPI')
    for attribute in ['frictionCombineMode','restitutionCombineMode']:
        material.GetPrim().CreateAttribute('physxMaterial:'+attribute,Sdf.ValueTypeNames.Token).Set('multiply')
    pad_material=UsdPhysics.MaterialAPI.Apply(stage.DefinePrim('/World/PadMaterial','Material'))
    pad_material.CreateStaticFrictionAttr(50.);pad_material.CreateDynamicFrictionAttr(50.);pad_material.CreateRestitutionAttr(0.)
    pad_material.GetPrim().AddAppliedSchema('PhysxMaterialAPI')
    pad_material.GetPrim().CreateAttribute('physxMaterial:frictionCombineMode',Sdf.ValueTypeNames.Token).Set('multiply')
    ground=UsdGeom.Xform.Define(stage,'/World/Ground');ground.AddTranslateOp().Set(Gf.Vec3d(0,0,-.05))
    cube=UsdGeom.Cube.Define(stage,'/World/Ground/Shape');cube.CreateSizeAttr(2.)
    cube.AddScaleOp().Set(Gf.Vec3f(10,10,.05));UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    for agent in range(2):
        root=UsdGeom.Xform.Define(stage,f'/World/Robot_{agent}')
        root.AddTranslateOp().Set(Gf.Vec3d((-1 if agent==0 else 1)*.6667,0,.4))
        root.AddOrientOp().Set(Gf.Quatf(math.cos(agent*math.pi/2),Gf.Vec3f(0,0,math.sin(agent*math.pi/2))))
        asset=stage.DefinePrim(f'/World/Robot_{agent}/Asset','Xform')
        asset.GetReferences().AddReference(str(DEFAULT_SOURCE))
    if unique_materials:
        # 공유 prototype의 material을 바꾸면 다른 shape까지 같은 마찰로 바뀐다.
        # 진단용 사본만 deinstance한 후 collision shape별 material을 작성한다.
        while True:
            instances=[p for p in stage.Traverse() if p.IsInstanceable()]
            if not instances:break
            for prim in instances:prim.SetInstanceable(False)
    for prim in stage.Traverse():
        if prim.GetName() in ['Link4','Link5']:
            prim.AddAppliedSchema('PhysxContactReportAPI')
            prim.CreateAttribute('physxContactReport:threshold',Sdf.ValueTypeNames.Float).Set(0.)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            # 원본 task는 원본 USD의 32/16 solver 설정을 4/0으로 덮어쓴다.
            prim.AddAppliedSchema('PhysxArticulationAPI')
            for name,kind,value in [('enabledSelfCollisions',Sdf.ValueTypeNames.Bool,True),('solverPositionIterationCount',Sdf.ValueTypeNames.Int,4),('solverVelocityIterationCount',Sdf.ValueTypeNames.Int,0)]:
                prim.CreateAttribute('physxArticulation:'+name,kind).Set(value)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.AddAppliedSchema('PhysxRigidBodyAPI')
            for name,value in [('linearDamping',0.),('angularDamping',0.),('maxDepenetrationVelocity',1.),('maxLinearVelocity',1000.),('maxAngularVelocity',math.degrees(1000.))]:
                prim.CreateAttribute('physxRigidBody:'+name,Sdf.ValueTypeNames.Float).Set(value)
        if prim.GetName()=='ContactPad':
            prim.AddAppliedSchema('PhysxContactReportAPI')
            prim.CreateAttribute('physxContactReport:threshold',Sdf.ValueTypeNames.Float).Set(0.)
            if not unique_materials:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(pad_material.GetPrim()),bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose='physics')
        if prim.IsA(UsdPhysics.RevoluteJoint):
            name=prim.GetName();position=HOME_JOINT_POSITIONS.get(name,0.)
            prim.AddAppliedSchema('PhysicsJointStateAPI:angular')
            prim.CreateAttribute('state:angular:physics:position',Sdf.ValueTypeNames.Float).Set(math.degrees(position))
            prim.CreateAttribute('state:angular:physics:velocity',Sdf.ValueTypeNames.Float).Set(0.)
            arm=name.startswith('arm_');drive=UsdPhysics.DriveAPI.Apply(prim,'angular')
            # Isaac Lab의 PD는 Nm/rad, USD/ovphysx의 angular drive는 Nm/degree다.
            # degree 오차에 곱해도 같은 토크가 나오도록 pi/180을 곱한다.
            drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(math.radians(200. if arm else 25.))
            drive.CreateDampingAttr(math.radians(25. if arm else .5));drive.CreateMaxForceAttr(9.8 if arm else 23.5)
            drive.CreateTargetPositionAttr(math.degrees(position));drive.CreateTargetVelocityAttr(0.)
            prim.AddAppliedSchema('PhysxJointAPI')
            prim.CreateAttribute('physxJoint:maxJointVelocity',Sdf.ValueTypeNames.Float).Set(150. if arm else math.degrees(30.))
    if unique_materials:
        colliders=[p for p in stage.Traverse() if str(p.GetPath()).startswith('/World/Robot_') and p.HasAPI(UsdPhysics.CollisionAPI)]
        for i,prim in enumerate(colliders):
            is_pad='/ContactPad/' in str(prim.GetPath())
            unique=stage.DefinePrim(f'/World/UniqueMaterials/Shape_{i}','Material')
            material_api=UsdPhysics.MaterialAPI.Apply(unique)
            material_api.CreateStaticFrictionAttr(50. if is_pad else .5)
            material_api.CreateDynamicFrictionAttr(50. if is_pad else .5);material_api.CreateRestitutionAttr(0.)
            unique.AddAppliedSchema('PhysxMaterialAPI')
            unique.CreateAttribute('physxMaterial:frictionCombineMode',Sdf.ValueTypeNames.Token).Set('multiply' if is_pad else 'average')
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(unique),bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose='physics')
    box=UsdGeom.Xform.Define(stage,'/World/Payload');UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
    shape=UsdGeom.Cube.Define(stage,'/World/Payload/Shape');shape.CreateSizeAttr(2.)
    shape.AddTranslateOp().Set(Gf.Vec3d(0,0,.35));shape.AddScaleOp().Set(Gf.Vec3f(.2667,.1905,.35))
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    shape.GetPrim().AddAppliedSchema('PhysxCollisionAPI')
    shape.GetPrim().CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(1e-5)
    for prim in [cube.GetPrim(),shape.GetPrim()]:UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(material.GetPrim()),materialPurpose='physics')
    mass=UsdPhysics.MassAPI.Apply(box.GetPrim());mass.CreateMassAttr(box_mass);mass.CreateCenterOfMassAttr(Gf.Vec3f(0,0,.35))
    # Flatten은 원본 USD와 상대 메시 경로를 보존하면서 외부 참조의 변동을 차단한다.
    stage.Flatten().Export(str(output))
    return output

if __name__=='__main__':print(build_scene())
