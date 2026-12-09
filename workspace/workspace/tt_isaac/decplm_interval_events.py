"""Original task's three persistent wrench intervals, with explicit CPU RNG.

Scheduling runs at control boundaries; vector rotation and physical response
run on NPU. RNG bitwise equivalence to Isaac's CUDA generator is not claimed.
"""
import ast
import copy
import hashlib
import json

import numpy as np

from .decplm_parameter_core import MOVING,FINETUNE


def specification(model):
    import mujoco
    def term(path,name):
        tree=ast.parse(path.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='EventsCfg')
        node=next(n.value for n in cls.body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
        values={k.arg:k.value for k in node.keywords}
        if ast.unparse(values['func'])!='mdp.apply_external_force_torque' or ast.literal_eval(values['mode'])!='interval':
            raise ValueError('Original external wrench event function/mode changed')
        params=values['params'];params={ast.literal_eval(k):v for k,v in zip(params.keys,params.values)}
        asset=params['asset_cfg'];asset_name=ast.literal_eval(asset.args[0])
        body_names=next((ast.literal_eval(k.value) for k in asset.keywords if k.arg=='body_names'),None)
        return {'name':name,'asset':asset_name,'body_names':body_names,
            'interval':list(ast.literal_eval(values['interval_range_s'])),
            'force_range':list(ast.literal_eval(params['force_range'])),
            'torque_range':list(ast.literal_eval(params['torque_range']))}
    payload=term(MOVING,'box_external_force_torque')
    # Resolve the actual finetuning overrides, failing on unsupported expressions.
    tree=ast.parse(FINETUNE.read_text())
    overrides={}
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and len(node.targets)==1:
            target=node.targets[0]
            if isinstance(target,ast.Subscript) and ast.unparse(target.value)=='self.box_external_force_torque.params':
                key=ast.literal_eval(target.slice)
                if key in ('force_range','torque_range'):overrides[key]=list(ast.literal_eval(node.value))
    if set(overrides)!={'force_range','torque_range'}:raise ValueError('Review changed original finetuning force overrides')
    payload.update(overrides)
    robot=term(FINETUNE,'robot_external_force_torque')
    if (payload['asset']!='box' or payload['body_names'] is not None or robot['asset']!='robot'
            or robot['body_names']!=['base','ContactPad']):
        raise ValueError('Review changed original external wrench body selection')
    if 'self.robot_external_force_torque_1.params["asset_cfg"].name = "robot_1"' not in ast.unparse(tree):
        # ast.unparse uses single quotes on supported Python versions.
        if "self.robot_external_force_torque_1.params['asset_cfg'].name = 'robot_1'" not in ast.unparse(tree):
            raise ValueError('Original second-robot force event is no longer explicitly cloned')
    result=[]
    for item,names in ((payload,['payload']),(robot,['robot0/base','robot0/ContactPad']),
                       ({**robot,'name':'robot_external_force_torque_1','asset':'robot_1'},['robot1/base','robot1/ContactPad'])):
        ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name) for name in names]
        if any(i<=0 for i in ids):raise ValueError('Original wrench body missing from full scene')
        result.append({**item,'body_ids':ids,'local_frame':True,'application_point':'center_of_mass'})
    return result


class IntervalWrenchEvents:
    def __init__(self,nbody,terms,seed=42,unit_sampler=None):
        self.nbody=nbody;self.terms=copy.deepcopy(terms)
        self.rng=np.random.default_rng(seed);self.unit_sampler=unit_sampler
        self.profile_sha256=hashlib.sha256(json.dumps(self.terms,sort_keys=True).encode()).hexdigest()
        self.local=np.zeros((nbody,6),dtype='float32')
        self.time_left=np.asarray([self.uniform(t['interval'],(1,))[0] for t in terms],dtype='float32')
        self.control_steps=0;self.reset_count=0;self.events=[]

    def uniform(self,bounds,shape):
        values=(self.unit_sampler(shape) if self.unit_sampler is not None else self.rng.random(shape,dtype=np.float32))
        return np.asarray(values,dtype='float32')*np.float32(bounds[1]-bounds[0])+np.float32(bounds[0])

    def reset(self):
        self.local.fill(0)
        self.time_left[:]=[self.uniform(t['interval'],(1,))[0] for t in self.terms]
        self.reset_count+=1

    def advance(self,dt):
        if not np.isfinite(dt) or dt<=0:raise ValueError('Require a finite positive control interval')
        changed=[];self.control_steps+=1
        for i,term in enumerate(self.terms):
            self.time_left[i]-=np.float32(dt)
            if self.time_left[i]<np.float32(1e-6):
                self.time_left[i]=self.uniform(term['interval'],(1,))[0]
                ids=term['body_ids'];shape=(1,len(ids),3)
                self.local[ids,:3]=self.uniform(term['force_range'],shape)[0]
                self.local[ids,3:]=self.uniform(term['torque_range'],shape)[0]
                item={'control':self.control_steps,'term':term['name'],'body_ids':ids,
                    'local_wrench':self.local[ids].tolist(),'next_interval_seconds':float(self.time_left[i])}
                self.events.append(item);changed.append(item)
        return changed

    def snapshot(self):
        if self.unit_sampler is not None:raise ValueError('Diagnostic random tapes cannot be resumed as runtime RNG')
        return {'version':1,'profile_sha256':self.profile_sha256,'nbody':self.nbody,
            'local_wrench':self.local.tolist(),'time_left':self.time_left.tolist(),
            'rng_state':copy.deepcopy(self.rng.bit_generator.state),'control_steps':self.control_steps,
            'reset_count':self.reset_count,'events':copy.deepcopy(self.events),
            'rng_bitwise_isaac_equivalence':False}

    def restore(self,saved):
        if saved.get('version')!=1 or saved.get('profile_sha256')!=self.profile_sha256 or saved.get('nbody')!=self.nbody:
            raise ValueError('External wrench event profile changed')
        local=np.asarray(saved['local_wrench'],dtype='float32');timer=np.asarray(saved['time_left'],dtype='float32')
        if local.shape!=(self.nbody,6) or timer.shape!=(len(self.terms),) or not np.isfinite(local).all() or not np.isfinite(timer).all():
            raise ValueError('Invalid external wrench scheduler state')
        self.local[:]=local;self.time_left[:]=timer;self.rng.bit_generator.state=copy.deepcopy(saved['rng_state'])
        self.control_steps=int(saved['control_steps']);self.reset_count=int(saved['reset_count']);self.events=copy.deepcopy(saved['events'])
