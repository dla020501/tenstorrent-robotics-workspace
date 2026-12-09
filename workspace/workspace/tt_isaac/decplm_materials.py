"""Source-derived full-scene shape materials and original bucket sampling.

CPU asset initialization only. Shape labels are exact USD/conversion mappings;
PhysX's internal shape ordinal and CUDA/CPU RNG equivalence are not claimed.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .storage import ROOT,DATA,read_json
from .decplm_parameter_core import BASE,FINETUNE
from .decplm_parameter_world import digest

PROJECT=ROOT/'Decentralized-Pinch-Lift-Move'
USD=PROJECT/'drail_extensions/drail_extensions/research_bikram/assets/usds/go2/go2_d1_center_contact_pad_flat_corrected.usda'
CUBE=USD.parents[1]/'cube/cube.usda'
CONVERSION=PROJECT/'decplm_mujoco/assets/conversion_audit.json'
LOW_LEVEL=BASE.with_name('low_level_locomotion_env_cfg.py')
MODES={'average':0,'min':1,'multiply':2,'max':3}


def specification():
    tree=ast.parse(BASE.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='EventCfg')
    terms=[]
    for name in ('physics_material','physics_material_contactpad'):
        call=next(n.value for n in cls.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
        kw={k.arg:k.value for k in call.keywords}
        if ast.unparse(kw['func'])!='mdp.randomize_rigid_body_material' or ast.literal_eval(kw['mode'])!='startup':
            raise ValueError('Original material function/mode changed')
        params=kw['params'];params={ast.literal_eval(k):v for k,v in zip(params.keys,params.values)}
        asset=params.pop('asset_cfg');body=next(ast.literal_eval(k.value) for k in asset.keywords if k.arg=='body_names')
        values={key:ast.literal_eval(value) for key,value in params.items()}
        terms.append({'name':name,'body_names':body,'asset':ast.literal_eval(asset.args[0]),**values})
    overrides={}
    for node in ast.walk(ast.parse(FINETUNE.read_text())):
        if not isinstance(node,ast.Assign) or len(node.targets)!=1:continue
        target=node.targets[0]
        if isinstance(target,ast.Subscript) and isinstance(target.value,ast.Attribute):
            path=ast.unparse(target.value)
            if path in ('self.physics_material_contactpad.params','self.physics_material_contactpad_1.params'):
                key=ast.literal_eval(target.slice)
                if key in ('static_friction_range','dynamic_friction_range'):
                    overrides[(path,key)]=ast.literal_eval(node.value)
    for agent in range(2):
        prefix='self.physics_material_contactpad'+('_1' if agent else '')+'.params'
        if not all((prefix,key) in overrides for key in ('static_friction_range','dynamic_friction_range')):
            raise ValueError('Original finetuning pad material override changed')
    result=[]
    for agent in range(2):
        for base in terms:
            item={**base,'agent':agent,'asset':'robot' if agent==0 else 'robot_1',
                'name':base['name']+('_1' if agent else ''),'make_consistent':base.get('make_consistent',False)}
            if 'contactpad' in base['name']:
                prefix='self.physics_material_contactpad'+('_1' if agent else '')+'.params'
                for key in ('static_friction_range','dynamic_friction_range'):item[key]=overrides[(prefix,key)]
            if item['num_buckets']!=64:raise ValueError('Review changed original material bucket count')
            result.append(item)
    return result


def geometry(model):
    import mujoco
    from pxr import Usd,UsdShade,UsdPhysics
    conversion=read_json(CONVERSION)
    if conversion['source_sha256']!=digest(USD):raise ValueError('Robot conversion is stale relative to original USD')
    # The task copies terrain material into sim.physics_material. Unbound
    # collision shapes therefore inherit that default, not an invented average.
    text=ast.parse(LOW_LEVEL.read_text());scene=next(n for n in text.body if isinstance(n,ast.ClassDef) and n.name=='MySceneCfg')
    material=next(n for n in ast.walk(scene) if isinstance(n,ast.Call) and ast.unparse(n.func)=='sim_utils.RigidBodyMaterialCfg')
    terrain={k.arg:ast.literal_eval(k.value) for k in material.keywords}
    if 'self.sim.physics_material = self.scene.terrain.physics_material' not in ast.unparse(ast.parse(BASE.read_text())):
        raise ValueError('Original default scene material selection changed')
    default=np.asarray([terrain['static_friction'],terrain['dynamic_friction'],terrain.get('restitution',0.)],dtype='float32')
    mode=[MODES[terrain['friction_combine_mode']],MODES[terrain['restitution_combine_mode']]]
    props=np.broadcast_to(default,(model.ngeom,3)).copy();modes=np.broadcast_to(np.asarray(mode,dtype='int32'),(model.ngeom,2)).copy()
    stage=Usd.Stage.Open(str(USD));cube=Usd.Stage.Open(str(CUBE));rows=[]
    for body,items in conversion['geometry'].items():
        for item in items:
            if not item['collision']:continue
            path=item['usd_path'];prim=stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI):raise ValueError('Source collision shape missing: '+path)
            name=body+'__'+path.split('/'+body+'/',1)[1].replace('/','__')
            bound=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose='physics')[0]
            physical=bool(bound and bound.GetPrim().HasAPI(UsdPhysics.MaterialAPI))
            values=default.copy();shape_mode=mode;origin='scene terrain default'
            if physical:
                api=UsdPhysics.MaterialAPI(bound.GetPrim())
                values=np.asarray([api.GetStaticFrictionAttr().Get(),api.GetDynamicFrictionAttr().Get(),api.GetRestitutionAttr().Get()],dtype='float32')
                shape_mode=[MODES[bound.GetPrim().GetAttribute('physxMaterial:'+name).Get() or 'average']
                    for name in ('frictionCombineMode','restitutionCombineMode')];origin=str(bound.GetPath())
            for agent in range(2):
                identifier=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,f'robot{agent}/'+name)
                if identifier<0 or not (model.geom_contype[identifier] or model.geom_conaffinity[identifier]):
                    raise ValueError('Source collision mapping changed: '+name)
                props[identifier]=values;modes[identifier]=shape_mode
                rows.append({'geom':identifier,'agent':agent,'body':body,'source_path':path,'material_origin':origin})
    floor=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'floor')
    payload=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'payload_box')
    box_materials=[p for p in cube.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI)]
    if len(box_materials)!=1:raise ValueError('Original payload material changed')
    api=UsdPhysics.MaterialAPI(box_materials[0]);props[payload]=[api.GetStaticFrictionAttr().Get(),api.GetDynamicFrictionAttr().Get(),api.GetRestitutionAttr().Get()]
    modes[payload]=[MODES[box_materials[0].GetAttribute('physxMaterial:'+name).Get() or 'average']
        for name in ('frictionCombineMode','restitutionCombineMode')]
    mapped={r['geom'] for r in rows}|{floor,payload}
    actual=set(np.flatnonzero((model.geom_contype!=0)|(model.geom_conaffinity!=0)).tolist())
    if mapped!=actual or len(rows)!=70:raise ValueError('Full-scene collision material mapping is incomplete')
    return props,modes,rows


class MaterialBuckets:
    def __init__(self,model,seed=42,unit_sampler=None,index_sampler=None):
        self.properties,self.modes,self.geometry=geometry(model);self.terms=specification()
        self.rng=np.random.default_rng(seed);self.buckets={};self.assignments={}
        self.profile_sha256=hashlib.sha256(json.dumps({'terms':self.terms,'geometry':self.geometry},sort_keys=True).encode()).hexdigest()
        unit=(lambda shape:self.rng.random(shape,dtype=np.float32)) if unit_sampler is None else unit_sampler
        indices=(lambda high,shape:self.rng.integers(0,high,shape)) if index_sampler is None else index_sampler
        # Isaac Lab constructs all term classes/material tables before startup
        # calls assign shapes. Keep these two phases distinct.
        for term in self.terms:
            lo=np.asarray([term[k][0] for k in ('static_friction_range','dynamic_friction_range','restitution_range')],dtype='float32')
            hi=np.asarray([term[k][1] for k in ('static_friction_range','dynamic_friction_range','restitution_range')],dtype='float32')
            values=np.asarray(unit((term['num_buckets'],3)),dtype='float32')*(hi-lo)+lo
            if term['make_consistent']:values[:,1]=np.minimum(values[:,0],values[:,1])
            self.buckets[term['name']]=values
        for term in self.terms:
            rows=sorted((row for row in self.geometry if row['agent']==term['agent']),key=lambda row:row['geom'])
            ids=np.asarray(indices(term['num_buckets'],(1,len(rows))),dtype='int64')[0]
            samples=self.buckets[term['name']][ids]
            for index,row in enumerate(rows):
                if term['body_names']=='.*' or term['body_names']==row['body']:
                    self.properties[row['geom']]=samples[index]
            self.assignments[term['name']]=ids

    def snapshot(self):
        return {'version':1,'profile_sha256':self.profile_sha256,'properties':self.properties.tolist(),
            'modes':self.modes.tolist(),'buckets':{k:v.tolist() for k,v in self.buckets.items()},
            'assignments':{k:v.tolist() for k,v in self.assignments.items()},'rng_state':copy.deepcopy(self.rng.bit_generator.state),
            'original_shape_ordinal_equivalence':False,'bitwise_isaaclab_rng_equivalence':False}
