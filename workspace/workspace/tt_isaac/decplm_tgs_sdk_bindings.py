"""Read resolved CPU SDK settings on the complete original USD actors.

Uses the installed SDK's own headers and typed native pointers, read-only after
warmup. This establishes that SDK's parser behavior, not the original project's
unidentified Kit build or the pinned PhysX5.4.2 solver's binary equivalence.
"""
import ast
import ctypes
import math
import os
from pathlib import Path
import site
import subprocess
import sys
import traceback

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest
from .decplm_tgs_source_bindings import ASSETS,BASE,FINETUNE,call_keywords

SDK=Path('/workspace/state/cache/rattler/cache/pkgs/ovphysx-sdk-0.6.3-hb0f4dca_1/ovphysx')
BODY_FIELDS=('mass','linear_damping','angular_damping','max_depenetration_velocity',
             'max_linear_velocity','max_angular_velocity','contact_slop','cfm_scale')


def build_probe(directory):
    source=r'''
#include "PxPhysicsAPI.h"
#include "geometry/PxConvexCoreGeometry.h"
#include <vector>
using namespace physx;
static PxRigidBody* body(void* p,int link){
 return link?static_cast<PxRigidBody*>(static_cast<PxArticulationLink*>(p)):
             static_cast<PxRigidBody*>(static_cast<PxRigidDynamic*>(p));
}
static PxRigidActor* actor(void* p,int link){return link<0?static_cast<PxRigidActor*>(static_cast<PxRigidStatic*>(p)):body(p,link);}
static PxVec3 dimensions(const PxGeometry& geometry){
 if(geometry.getType()==PxGeometryType::eBOX)return static_cast<const PxBoxGeometry&>(geometry).halfExtents*2.f;
 if(geometry.getType()==PxGeometryType::eSPHERE)return PxVec3(static_cast<const PxSphereGeometry&>(geometry).radius*2.f);
 if(geometry.getType()==PxGeometryType::eCAPSULE){const auto& g=static_cast<const PxCapsuleGeometry&>(geometry);return PxVec3(2.f*(g.radius+g.halfHeight),2.f*g.radius,2.f*g.radius);}
 if(geometry.getType()==PxGeometryType::eCONVEXCORE){const auto& g=static_cast<const PxConvexCoreGeometry&>(geometry);
  if(g.getCoreType()==PxConvexCore::eCYLINDER){const auto& c=g.getCore<PxConvexCore::Cylinder>();return PxVec3(c.height,2.f*c.radius,2.f*c.radius)+PxVec3(2.f*g.getMargin());}}
 if(geometry.getType()==PxGeometryType::eCONVEXMESH){const auto& g=static_cast<const PxConvexMeshGeometry&>(geometry);
  PxVec3 e=g.convexMesh->getLocalBounds().getExtents();PxMat33 m=g.scale.toMat33();
  return (m.column0.abs()*e.x+m.column1.abs()*e.y+m.column2.abs()*e.z)*2.f;}
 return PxVec3(0.f);
}
extern "C" unsigned version(){return PX_PHYSICS_VERSION;}
extern "C" void read_scene(void* p,float* out){
 auto* s=static_cast<PxScene*>(p);const auto& scale=s->getPhysics().getTolerancesScale();
 out[0]=scale.length;out[1]=scale.speed;out[2]=s->getGravity().magnitude();out[3]=s->getBounceThresholdVelocity();
 out[4]=s->getFrictionOffsetThreshold();out[5]=s->getFrictionCorrelationDistance();out[6]=float(s->getSolverType());
 out[7]=s->getFlags().isSet(PxSceneFlag::eENABLE_GPU_DYNAMICS);out[8]=s->getFlags().isSet(PxSceneFlag::eENABLE_STABILIZATION);
}
extern "C" void read_body(void* p,int link,float* out){
 const auto* b=body(p,link);
 out[0]=b->getMass();out[1]=b->getLinearDamping();out[2]=b->getAngularDamping();
 out[3]=b->getMaxDepenetrationVelocity();out[4]=b->getMaxLinearVelocity();out[5]=b->getMaxAngularVelocity();
 out[6]=b->getContactSlopCoefficient();out[7]=link?static_cast<PxArticulationLink*>(p)->getCfmScale():0.f;
}
extern "C" void read_iterations(void* p,int link,unsigned* out){
 if(link){auto* a=static_cast<PxArticulationReducedCoordinate*>(p);a->getSolverIterationCounts(out[0],out[1]);
  out[2]=a->getNbLinks();out[3]=a->getDofs();out[4]=unsigned(a->getArticulationFlags());}
 else{static_cast<PxRigidDynamic*>(p)->getSolverIterationCounts(out[0],out[1]);out[2]=1;out[3]=6;out[4]=0;}
}
extern "C" unsigned read_shapes(void* p,int link,float* out){
 auto* b=actor(p,link);unsigned count=b->getNbShapes();std::vector<PxShape*> shapes(count);b->getShapes(shapes.data(),count);
 for(unsigned i=0;i<count;++i){const auto& g=shapes[i]->getGeometry();PxVec3 d=dimensions(g);
  out[i*6]=shapes[i]->getContactOffset();out[i*6+1]=shapes[i]->getRestOffset();out[i*6+2]=float(g.getType());
  out[i*6+3]=d.x;out[i*6+4]=d.y;out[i*6+5]=d.z;}
 return count;
}
extern "C" const char* shape_name(void* p,int link,unsigned index){
 auto* b=actor(p,link);PxShape* shape=nullptr;b->getShapes(&shape,1,index);return shape?shape->getName():nullptr;
}
'''
    file=directory/'read-settings.cpp';file.write_text(source)
    shared=directory/'read-settings.so'
    command=['c++','-std=c++17','-shared','-fPIC','-O2','-DNDEBUG','-Wl,-z,defs',
             '-I'+str(SDK/'include/physx'),str(file),'-o',str(shared)]
    result=subprocess.run(command,capture_output=True,text=True)
    (directory/'compile.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Installed SDK typed getter compilation failed: '+result.stderr)
    lib=ctypes.CDLL(str(shared));p=ctypes.c_void_p
    lib.version.restype=ctypes.c_uint
    lib.read_scene.argtypes=[p,p];lib.read_scene.restype=None
    lib.read_body.argtypes=[p,ctypes.c_int,p];lib.read_body.restype=None
    lib.read_iterations.argtypes=[p,ctypes.c_int,p];lib.read_iterations.restype=None
    lib.read_shapes.argtypes=[p,ctypes.c_int,p];lib.read_shapes.restype=ctypes.c_uint
    lib.shape_name.argtypes=[p,ctypes.c_int,ctypes.c_uint];lib.shape_name.restype=ctypes.c_char_p
    return lib,dict(command=command,bridge_sha256=digest(file),library_sha256=digest(shared),
        headers_sha256={str(p):digest(p) for p in (SDK/'include/physx').rglob('*.h')})


def scene(directory):
    from pxr import Usd,UsdGeom,UsdPhysics,Gf,Sdf,Plug
    # Register the real installed codeless schema BEFORE first Stage creation.
    # This exposes actual schema fallback values without a PhysxSchema facade.
    Plug.Registry().RegisterPlugins(str(SDK/'schemas/physx'))
    robot=ASSETS/'usds/go2/go2_d1_center_contact_pad_flat_corrected.usda'
    payload=ASSETS/'usds/cube/cube.usda'
    stage=Usd.Stage.CreateNew(str(directory/'scene.usda'))
    UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    physics=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene')
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));physics.CreateGravityMagnitudeAttr(9.81)
    physics.GetPrim().AddAppliedSchema('PhysxSceneAPI')
    for name,kind,value in (('enableGPUDynamics',Sdf.ValueTypeNames.Bool,False),
            ('broadphaseType',Sdf.ValueTypeNames.Token,'MBP'),('solverType',Sdf.ValueTypeNames.Token,'TGS'),
            ('enableStabilization',Sdf.ValueTypeNames.Bool,False)):
        physics.GetPrim().CreateAttribute('physxScene:'+name,kind).Set(value)
    if 'self.sim.dt = 1.0 / 200.0' not in BASE.read_text():raise ValueError('Original task physics timestep changed')
    physics.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond',Sdf.ValueTypeNames.UInt).Set(200)
    defaults=read_json(DATA/'decplm/tgs-source-bindings/authoring.json')['physx_defaults']
    for name,key in (('bounceThreshold','bounce_threshold_velocity'),('frictionOffsetThreshold','friction_offset_threshold'),
            ('frictionCorrelationDistance','friction_correlation_distance')):
        physics.GetPrim().CreateAttribute('physxScene:'+name,Sdf.ValueTypeNames.Float).Set(defaults[key])
    floor=UsdGeom.Plane.Define(stage,'/World/Ground');floor.CreateAxisAttr('Z')
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim());floor.GetPrim().AddAppliedSchema('PhysxCollisionAPI')
    rigid=call_keywords(ASSETS/'go2_d1.py','RigidBodyPropertiesCfg')
    articulation=call_keywords(ASSETS/'go2_d1.py','ArticulationRootPropertiesCfg')
    if 'self.robot.spawn.articulation_props.enabled_self_collisions = True' not in BASE.read_text():
        raise ValueError('Original task self-collision override changed')
    articulation['enabled_self_collisions']=True
    def camel(name):
        parts=name.split('_');return parts[0]+''.join(word.title() for word in parts[1:])
    def author(prim,prefix,values):
        prim.AddAppliedSchema(prefix[0].upper()+prefix[1:]+'API')
        for key,value in values.items():
            if value is None or key=='fix_root_link':continue
            if key=='max_angular_velocity':value=math.degrees(value)
            kind=Sdf.ValueTypeNames.Bool if isinstance(value,bool) else Sdf.ValueTypeNames.Int if isinstance(value,int) else Sdf.ValueTypeNames.Float
            field_prefix='physics' if prefix=='physxRigidBody' and key in ('rigid_body_enabled','kinematic_enabled') else prefix
            prim.CreateAttribute(field_prefix+':'+camel(key),kind).Set(value)
    for i in range(2):
        root=UsdGeom.Xform.Define(stage,f'/World/Robot_{i}')
        root.AddTranslateOp().Set(Gf.Vec3d((-1 if i==0 else 1)*.6667,0,.4))
        root.AddOrientOp().Set(Gf.Quatf(math.cos(i*math.pi/2),Gf.Vec3f(0,0,math.sin(i*math.pi/2))))
        stage.DefinePrim(f'/World/Robot_{i}/Asset','Xform').GetReferences().AddReference(str(robot))
    # Exact original payload asset and source scale, not a substituted box.
    node=next(n for n in ast.parse(FINETUNE.read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BOX_SIZE' for t in n.targets))
    scale=ast.literal_eval(node.value)
    box=stage.DefinePrim('/World/Payload','Xform');box.GetReferences().AddReference(str(payload))
    UsdGeom.Xformable(box).GetScaleOp().Set(Gf.Vec3f(*scale))
    UsdPhysics.MassAPI.Apply(box).CreateMassAttr(1.)
    # Keep all inherited payload properties unauthored except source overrides.
    author(box,'physxRigidBody',call_keywords(FINETUNE,'RigidBodyPropertiesCfg'))
    robot_bodies=[];roots=[];payload_colliders=[]
    for prim in stage.Traverse():
        name=str(prim.GetPath())
        if name.startswith('/World/Robot_'):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):author(prim,'physxArticulation',articulation);roots.append(name)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):author(prim,'physxRigidBody',rigid);robot_bodies.append(name)
        elif name.startswith('/World/Payload') and prim.HasAPI(UsdPhysics.CollisionAPI):
            author(prim,'physxCollision',call_keywords(FINETUNE,'CollisionPropertiesCfg'));payload_colliders.append(name)
    if (len(roots),len(robot_bodies),len(payload_colliders))!=(2,52,1):
        raise ValueError('Require both complete original26-body robot assets and original payload collider')
    fallback={}
    for path,fields in (('/World/Payload',('physxRigidBody:solverPositionIterationCount','physxRigidBody:solverVelocityIterationCount',
            'physxRigidBody:angularDamping','physxRigidBody:maxDepenetrationVelocity')),):
        prim=stage.GetPrimAtPath(path)
        fallback[path]={field:dict(value=prim.GetAttribute(field).Get(),authored=prim.GetAttribute(field).HasAuthoredValueOpinion()) for field in fields}
    stage.GetRootLayer().Save()
    stage.Flatten().Export(str(directory/'scene.usdc'))
    return dict(robots=robot_bodies,articulations=roots,payload='/World/Payload',payload_colliders=payload_colliders,
        fallback=fallback,robot_asset=str(robot),payload_asset=str(payload),payload_scale=list(scale),
        ground='/World/Ground',time_steps_per_second=200,
        scope='Complete two original USD robots and original payload plus infinite ground plane for settings query; no sensors, policy, original resets or task stepping')


def parameter_arrays(report,directory):
    import mujoco
    model_path=DATA/'decplm/scene-mjx.mjb'
    model=mujoco.MjModel.from_binary_path(str(model_path))
    if (model.nbody,model.ngeom,model.nv)!=(54,118,54):raise ValueError('Original complete model changed')
    body_fields={name:np.zeros(model.nbody,np.float32) for name in BODY_FIELDS}
    body_fields['max_depenetration_velocity'].fill(1e32)
    contact=np.zeros(model.ngeom,np.float32);rest=np.zeros_like(contact);mapped=[];body_map=[]
    requests=np.zeros((3,2),np.float32)
    roots=np.unique(model.body_rootid[model.jnt_bodyid])
    def shape(name,geometry,row):
        gid=model.geom(geometry).id
        if gid in [m['geom'] for m in mapped]:raise ValueError('Duplicate SDK/native collision mapping')
        contact[gid]=row['contact_offset'];rest[gid]=row['rest_offset']
        mapped.append(dict(usd=name,geom=gid,geom_name=geometry,contact_offset=row['contact_offset']))
    for body in report['bodies']:
        path=body['path'];robot=path.startswith('/World/Robot_')
        if robot:
            agent=int(path.split('/')[2].split('_')[-1]);name=f'robot{agent}/'+path.rsplit('/',1)[-1]
        else:name='payload'
        bid=model.body(name).id;body_map.append(dict(usd=path,body=bid,body_name=name))
        for field in BODY_FIELDS:body_fields[field][bid]=body[field]
        if not robot:requests[int(np.flatnonzero(roots==bid)[0])]=[body['position_iterations'],body['velocity_iterations']]
        for row in body['shapes']:
            relative=row['name'][len(path)+1:]
            geometry=name+'__'+relative.replace('/','__') if robot else 'payload_box'
            shape(row['name'],geometry,row)
    for row in report['ground_shapes']:shape(row['name'],'floor',row)
    for articulation in report['articulations']:
        agent=int(articulation['path'].split('/')[2].split('_')[-1]);bid=model.body(f'robot{agent}/base').id
        requests[int(np.flatnonzero(roots==bid)[0])]=[articulation['position_iterations'],articulation['velocity_iterations']]
    expected=np.flatnonzero(model.geom_contype|model.geom_conaffinity)
    np.testing.assert_array_equal(sorted(m['geom'] for m in mapped),expected)
    if len(body_map)!=53 or len(expected)!=72:raise ValueError('Incomplete full-scene parameter mapping')
    file=directory/'parameters.npz'
    np.savez(file,**body_fields,contact_offset=contact,rest_offset=rest,actor_requests=requests,actor_roots=roots)
    return dict(passed=True,model_sha256=digest(model_path),arrays_sha256=digest(file),
        body_mapping=body_map,shape_mapping=mapped,collision_shapes=len(expected),actor_requests=requests.tolist(),
        native_parameter_integration_verified=False,
        scope='Every original53dynamic body and72collider maps to the full54body/118geom native model;46visual geoms receive no collision offset; no installed-SDK values have been applied to NPU stepping')


def run():
    os.environ['OVPHYSX_DISABLE_GPU']='1'
    project=ROOT/'Decentralized-Pinch-Lift-Move'
    site.addsitedir(str(project/'.venv-physx/lib/python3.12/site-packages'))
    directory=DATA/'decplm/tgs-sdk-bindings';directory.mkdir(exist_ok=True)
    if (directory/'reference.json').exists():raise FileExistsError('Preserve previous SDK settings query')
    report=dict(state='checking',passed=False,started_at=now(),source_sha256=digest(__file__),
        npu_device_opened=False,isaac_kit_running=False,original_isaac_parameter_binding_verified=False,
        pinned_physx_5_4_2_binary_equivalence=False,task_success=False,bodies=[],articulations=[])
    path=directory/'reference.json';physics=None;stage=None
    try:
        from pxr import Usd
        import ovphysx,ovstage
        from ovphysx import PhysX,_bindings
        lib,report['probe']=build_probe(directory)
        report['sdk_version']=dict(ovphysx=getattr(ovphysx,'__version__','unknown'),physx_encoded=lib.version())
        report['scene']=info=scene(directory)
        report['scene_sha256']=digest(directory/'scene.usdc')
        sources=[Path(info['robot_asset']),Path(info['payload_asset']),ASSETS/'go2_d1.py',BASE,FINETUNE,
            SDK/'schemas/physx/PhysxSchema/resources/generatedSchema.usda',SDK/'lib/libovphysx_internal.so.0.6.3']
        report['inputs_sha256']={str(p):digest(p) for p in sources}
        PhysX.set_cpu_mode(True);physics=PhysX()
        if not PhysX.get_cpu_mode():raise RuntimeError('Independent SDK probe requires hard CPU-only mode')
        ovstage.population.register_usd_schemas([str(ovphysx.codeless_schema_root())])
        stage=ovstage.Stage('decplm-original-usd-settings-query')
        ovstage.population.open_usd(stage,str(directory/'scene.usdc'),ordinal=1,domains=ovstage.PopulationDomain.ALL)
        stage.advance_write_floor(ordinal=1).wait();physics.attach_ovstage(stage,read_ordinal=1)
        physics.warmup();physics.wait_all()
        report['warmup_advances_minimal_timestep']=True
        get=physics._lib.ovphysx_get_physx_ptr
        get.argtypes=[ctypes.c_uint64,_bindings.ovphysx_string_t,ctypes.c_int,ctypes.POINTER(ctypes.c_void_p)]
        get.restype=_bindings.ovphysx_result_t
        def pointer(path,kind):
            ptr=ctypes.c_void_p()
            result=get(physics._omni_physx_sdk_handle.value,_bindings.ovphysx_string_t(path),kind,ctypes.byref(ptr))
            if result.status!=0 or not ptr.value:raise ValueError(f'No installed native object at {path}, kind{kind}, status{result.status}')
            return ptr
        values=np.zeros(9,np.float32);lib.read_scene(pointer('/World/PhysicsScene',1),values.ctypes.data)
        report['resolved_scene']={k:float(v) for k,v in zip(('tolerance_length','tolerance_speed','gravity_magnitude',
            'bounce_threshold','friction_offset','friction_correlation','solver_type','gpu_dynamics','stabilization'),values)}
        def shapes(ptr,link):
            shape_values=np.zeros((1024,6),np.float32);count=lib.read_shapes(ptr,link,shape_values.ctypes.data)
            if count>len(shape_values):raise ValueError('Unexpected shape count')
            result=[]
            for i,row in enumerate(shape_values[:count]):
                raw=lib.shape_name(ptr,link,i)
                result.append(dict(name=raw.decode() if raw else None,contact_offset=float(row[0]),rest_offset=float(row[1]),
                    geometry_type=int(row[2]),geometry_aabb_dimensions=row[3:].tolist()))
            return result
        report['ground_shapes']=shapes(pointer(info['ground'],5),-1)
        for name in info['articulations']:
            values=np.zeros(5,np.uint32);lib.read_iterations(pointer(name,8),1,values.ctypes.data)
            report['articulations'].append(dict(path=name,position_iterations=int(values[0]),velocity_iterations=int(values[1]),
                links=int(values[2]),dofs=int(values[3]),flags=int(values[4])))
        for name in info['robots']+[info['payload']]:
            link=name!=info['payload'];ptr=pointer(name,9 if link else 5)
            values=np.zeros(8,np.float32);lib.read_body(ptr,link,values.ctypes.data)
            body=dict(path=name,**{k:float(v) for k,v in zip(BODY_FIELDS,values)},shapes=shapes(ptr,link))
            if not link:
                iterations=np.zeros(5,np.uint32);lib.read_iterations(ptr,0,iterations.ctypes.data)
                body.update(position_iterations=int(iterations[0]),velocity_iterations=int(iterations[1]))
            report['bodies'].append(body);write_json(path,report)
        if len(report['bodies'])!=53 or len(report['articulations'])!=2:raise ValueError('Incomplete original actor query')
        if any((a['links'],a['dofs'],a['position_iterations'],a['velocity_iterations'])!=(26,18,4,0) for a in report['articulations']):
            raise AssertionError('Installed parser did not bind the original articulation requests')
        if any(a['flags']&5 for a in report['articulations']):
            raise AssertionError('Original task requires a floating base and enabled articulation self-collisions')
        report['native_model_mapping']=parameter_arrays(report,directory)
        dt=1./info['time_steps_per_second'];gravity=report['resolved_scene']['gravity_magnitude']
        comparisons=[]
        for body in report['bodies'][:-1]:
            for shape in body['shapes']:
                expected=max(2*dt*dt*max(gravity,1.),min(shape['geometry_aabb_dimensions'])*.02)+max(shape['rest_offset'],0.)
                comparisons.append(dict(name=shape['name'],actual=shape['contact_offset'],formula_expected=expected,
                    absolute_error=abs(shape['contact_offset']-expected),passed=bool(np.isclose(shape['contact_offset'],expected,rtol=2e-6,atol=2e-8))))
        report['auto_contact_offset_formula']=dict(passed=all(c['passed'] for c in comparisons),cases=comparisons,
            source_url='https://forums.developer.nvidia.com/t/default-contact-offset-is-10cm/306623',
            documentation_url='https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/collision.html',
            scope='Compare all70 original robot colliders with published Omni PhysX gravity/dt/minimum-geometry-extent formula and directly queried installed native shape bounds; target Kit/version still unverified')
        if any(digest(p)!=sha for p,sha in report['inputs_sha256'].items()):raise AssertionError('Original inputs changed during query')
        report.update(state='checked',passed=True,installed_cpu_sdk_parameter_query_verified=True,
            hard_cpu_only_verified=True,original_assets_unchanged=True,
            scope='Read-only native getters in installed CPU SDK at source200Hz on all original53 bodies/2articulations and all72collision shapes; schema fallback and actual engine binding, not original Kit version, full task execution or NPU success')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:
        cleanup_errors=[]
        if physics is not None and stage is not None:
            try:physics.detach_ovstage()
            except Exception as error:cleanup_errors.append(str(error))
        if stage is not None:
            try:stage.destroy()
            except Exception as error:cleanup_errors.append(str(error))
        if physics is not None:
            try:physics.destroy()
            except Exception as error:cleanup_errors.append(str(error))
        if cleanup_errors:
            report.update(state='failed',passed=False,cleanup_errors=cleanup_errors)
        write_json(path,{**report,'checked_at':now()})
        if cleanup_errors:raise RuntimeError('CPU settings query cleanup failed: '+str(cleanup_errors))
    return report


if __name__=='__main__':
    result=run();print(dict(passed=result['passed'],bodies=len(result['bodies']),articulations=result['articulations'],payload=result['bodies'][-1]))
