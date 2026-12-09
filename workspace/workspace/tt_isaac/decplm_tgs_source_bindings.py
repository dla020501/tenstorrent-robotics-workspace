"""Audit original USD authoring with pinned upstream Isaac Lab functions.

Runs real upstream traversal/setter functions on session layers of the actual
USD assets. A small PhysxSchema attribute-access facade replaces unavailable Kit
plugins; this proves authoring decisions, never actual Kit/PhysX parser binding.
"""
import ast
import copy
import functools
import inspect
import operator
from pathlib import Path
from types import SimpleNamespace

from .storage import ROOT,DATA,write_json,now
from .decplm_parameter_world import digest

LAB=ROOT/'third_party/IsaacLab-v2.1.1'
SIM=LAB/'source/isaaclab/isaaclab/sim'
ASSETS=ROOT/'Decentralized-Pinch-Lift-Move/drail_extensions/drail_extensions/research_bikram/assets'
TASK=ASSETS.parent/'tasks/go2_d1_box_saw'
BASE=TASK/'go2_d1_marl_box_reach/go2_d1_marl_box_reach_env_cfg.py'
FINETUNE=TASK/'go2_d1_marl_box_reach_touch_lift_and_move_finetuning/go2_d1_marl_box_reach_touch_lift_and_move_finetuning_env_cfg.py'


def functions(path,names,namespace):
    tree=ast.parse(Path(path).read_text())
    nodes=[copy.deepcopy(n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise ValueError('Pinned upstream authoring function changed')
    module=ast.Module(body=ast.parse('from __future__ import annotations').body+nodes,type_ignores=[])
    ast.fix_missing_locations(module);exec(compile(module,str(path),'exec'),namespace)


def defaults(path,name):
    node=next(n for n in ast.parse(Path(path).read_text()).body if isinstance(n,ast.ClassDef) and n.name==name)
    def constant(value):
        operations={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow}
        if isinstance(value,ast.BinOp) and type(value.op) in operations:
            return operations[type(value.op)](constant(value.left),constant(value.right))
        return ast.literal_eval(value)
    return {n.target.id:constant(n.value) for n in node.body if isinstance(n,ast.AnnAssign) and n.value is not None}


def call_keywords(path,name):
    tree=ast.parse(Path(path).read_text())
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr==name)
    return {k.arg:ast.literal_eval(k.value) for k in call.keywords}


def run():
    from pxr import Usd,UsdPhysics,Sdf
    directory=DATA/'decplm/tgs-source-bindings';directory.mkdir(exist_ok=True)
    source_files=[SIM/'simulation_cfg.py',SIM/'schemas/schemas_cfg.py',SIM/'schemas/schemas.py',SIM/'utils.py',
        LAB/'source/isaaclab/isaaclab/utils/string.py',ASSETS/'go2_d1.py',BASE,FINETUNE,
        ASSETS/'usds/go2/go2_d1_center_contact_pad_flat_corrected.usda',ASSETS/'usds/cube/cube.usda']
    hashes={str(p):digest(p) for p in source_files}
    namespace=dict(__name__='pinned_isaaclab_authoring_audit',functools=functools,inspect=inspect,Usd=Usd,UsdPhysics=UsdPhysics,Sdf=Sdf)
    messages=[];writes=[];current=[None]
    namespace['omni']=SimpleNamespace(log=SimpleNamespace(warn=messages.append,error=messages.append,info=messages.append))
    namespace['stage_utils']=SimpleNamespace(get_current_stage=lambda:current[0])
    schema_file=SIM/'schemas/schemas_cfg.py'
    type_fields={}
    for label in ('ArticulationRootPropertiesCfg','RigidBodyPropertiesCfg','CollisionPropertiesCfg'):
        node=next(n for n in ast.parse(schema_file.read_text()).body if isinstance(n,ast.ClassDef) and n.name==label)
        type_fields[label]={n.target.id:ast.unparse(n.annotation) for n in node.body if isinstance(n,ast.AnnAssign)}
    functions(source_files[4],['to_camel_case'],namespace)
    functions(SIM/'utils.py',['apply_nested','safe_set_attribute_on_usd_schema','find_global_fixed_joint_prim'],namespace)
    def facade(prefix,label):
        fields={namespace['to_camel_case'](name,to='CC'):annotation for name,annotation in type_fields[label].items()}
        token='Physx'+prefix+'API'
        class Schema:
            def __init__(self,prim):self.prim=prim
            def __bool__(self):
                metadata=self.prim.GetMetadata('apiSchemas')
                return bool(metadata and token in metadata.GetAppliedItems())
            @classmethod
            def Apply(cls,prim):
                metadata=prim.GetMetadata('apiSchemas');tokens=list(metadata.GetAppliedItems()) if metadata else []
                if token not in tokens:prim.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit(tokens+[token]))
                return cls(prim)
            def GetPath(self):return self.prim.GetPath()
            def __getattr__(self,name):
                if not (name.startswith('Create') and name.endswith('Attr') and name[6:-4] in fields):raise AttributeError(name)
                field=name[6:-4];annotation=fields[field]
                value_type=Sdf.ValueTypeNames.Bool if 'bool' in annotation else Sdf.ValueTypeNames.Int if 'int' in annotation else Sdf.ValueTypeNames.Float
                key='physx'+prefix+':'+field[0].lower()+field[1:]
                def create():
                    writes.append(dict(path=str(self.prim.GetPath()),attribute=key))
                    attr=self.prim.GetAttribute(key)
                    return attr if attr else self.prim.CreateAttribute(key,value_type,custom=False)
                return create
        return Schema
    namespace['PhysxSchema']=SimpleNamespace(PhysxArticulationAPI=facade('Articulation','ArticulationRootPropertiesCfg'),
        PhysxRigidBodyAPI=facade('RigidBody','RigidBodyPropertiesCfg'),PhysxCollisionAPI=facade('Collision','CollisionPropertiesCfg'))
    functions(SIM/'schemas/schemas.py',['modify_articulation_root_properties','modify_rigid_body_properties','modify_collision_properties'],namespace)
    class Config:
        def __init__(self,values):self.values=values
        def to_dict(self):return dict(self.values)
    robot=Usd.Stage.Open(str(source_files[-2]));robot.SetEditTarget(robot.GetSessionLayer());current[0]=robot
    root_cfg=defaults(schema_file,'ArticulationRootPropertiesCfg');root_cfg.update(call_keywords(ASSETS/'go2_d1.py','ArticulationRootPropertiesCfg'))
    if 'self.robot.spawn.articulation_props.enabled_self_collisions = True' not in BASE.read_text():
        raise ValueError('Original two-robot self-collision override changed')
    root_cfg['enabled_self_collisions']=True
    roots=[p for p in robot.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    before=[dict(path=str(p.GetPath()),position_iterations=p.GetAttribute('physxArticulation:solverPositionIterationCount').Get(),
        velocity_iterations=p.GetAttribute('physxArticulation:solverVelocityIterationCount').Get()) for p in roots]
    namespace['modify_articulation_root_properties'](str(robot.GetDefaultPrim().GetPath()),Config(root_cfg),stage=robot)
    actual=[]
    for prim in roots:
        value=dict(path=str(prim.GetPath()),position_iterations=prim.GetAttribute('physxArticulation:solverPositionIterationCount').Get(),
            velocity_iterations=prim.GetAttribute('physxArticulation:solverVelocityIterationCount').Get(),
            self_collisions=prim.GetAttribute('physxArticulation:enabledSelfCollisions').Get())
        if (value['position_iterations'],value['velocity_iterations'],value['self_collisions'])!=(4,0,True):
            raise AssertionError('Original articulation authoring did not select actual root and overwrite source USD values')
        actual.append(value)
    if len(roots)!=1:raise ValueError('Review changed articulation-root count in original complete robot')
    rigid=defaults(schema_file,'RigidBodyPropertiesCfg');rigid.update(call_keywords(ASSETS/'go2_d1.py','RigidBodyPropertiesCfg'))
    namespace['modify_rigid_body_properties'](str(robot.GetDefaultPrim().GetPath()),Config(rigid),stage=robot)
    rigid_bodies=[p for p in robot.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if not rigid_bodies or any(p.GetAttribute('physxRigidBody:maxDepenetrationVelocity').Get()!=1. for p in rigid_bodies):
        raise AssertionError('Original robot depenetration authoring missed a body')
    robot_offsets=[dict(path=str(p.GetPath()),contact_offset=p.GetAttribute('physxCollision:contactOffset').Get())
        for p in robot.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    cube=Usd.Stage.Open(str(source_files[-1]));cube.SetEditTarget(cube.GetSessionLayer());current[0]=cube
    collision=defaults(schema_file,'CollisionPropertiesCfg');collision.update(call_keywords(FINETUNE,'CollisionPropertiesCfg'))
    namespace['modify_collision_properties'](str(cube.GetDefaultPrim().GetPath()),Config(collision),stage=cube)
    cube_offsets=[dict(path=str(p.GetPath()),contact_offset=p.GetAttribute('physxCollision:contactOffset').Get(),
        rest_offset_authored=p.GetAttribute('physxCollision:restOffset').HasAuthoredValueOpinion())
        for p in cube.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    if not cube_offsets or any(abs(p['contact_offset']-1e-5)>1e-11 or p['rest_offset_authored'] for p in cube_offsets):
        raise AssertionError('Payload collision override or None-preservation changed')
    physx=defaults(SIM/'simulation_cfg.py','PhysxCfg')
    reference={key:physx[key] for key in ('solver_type','enable_ccd','enable_stabilization','bounce_threshold_velocity',
        'friction_offset_threshold','friction_correlation_distance','min_position_iteration_count','max_position_iteration_count',
        'min_velocity_iteration_count','max_velocity_iteration_count')}
    for path,sha in hashes.items():
        if digest(path)!=sha:raise AssertionError('Authoring audit modified an original source/asset')
    report=dict(passed=True,state='checked',checked_at=now(),source_sha256=hashes,
        upstream=dict(tag='v2.1.1',commit='90b79bb2d44feb8d833f260f2bf37da3487180ba',
            url='https://github.com/isaac-sim/IsaacLab/tree/v2.1.1'),
        articulation_before=before,articulation_after=actual,rigid_bodies_checked=len(rigid_bodies),
        robot_collision_offsets=robot_offsets,payload_collision_offsets=cube_offsets,physx_defaults=reference,
        writes=writes,messages=messages,original_assets_unchanged=True,authoring_selection_verified=True,
        actual_kit_parser_binding_verified=False,original_isaac_parameter_binding_verified=False,
        scope='Actual pinned Isaac Lab authoring functions and traversal on original USD session layers with a PhysxSchema attribute facade; not an installed Kit schema plugin or real simulator execution',
        remaining=['Robot None offsets remain unauthored; SDK shape default .02 is not proof of Kit parser auto-offsets',
            'Actual Kit tolerance scale/schema defaults and solver scheduling remain unverified'])
    write_json(directory/'authoring.json',report)
    return report


if __name__=='__main__':
    result=run();print(dict(passed=result['passed'],articulations=result['articulation_after'],bodies=result['rigid_bodies_checked']))
