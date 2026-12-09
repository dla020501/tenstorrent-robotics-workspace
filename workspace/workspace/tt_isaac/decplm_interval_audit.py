"""Compare scheduling with actual pinned Isaac Lab methods on a shared RNG tape.

Only timer/event methods run on Torch CPU; no Kit/PhysX execution is implied.
The source files are preserved with URLs/hashes beside the resulting report.
"""
import ast
import copy
import json
from types import SimpleNamespace
from unittest.mock import patch
import __future__

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .decplm_interval_events import specification,IntervalWrenchEvents


def run():
    import torch,mujoco
    directory=DATA/'decplm/interval-wrenches';upstream=directory/'upstream-v2.1.1'
    for name,record in read_json(upstream/'sources.json').items():
        if digest(upstream/name)!=record['sha256']:raise ValueError('Pinned Isaac Lab scheduling source changed')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));terms=specification(model)
    tree=ast.parse((upstream/'event_manager.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='EventManager')
    methods=[copy.deepcopy(n) for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('apply','reset')]
    event=next(copy.deepcopy(n) for n in ast.parse((upstream/'events.py').read_text()).body
        if isinstance(n,ast.FunctionDef) and n.name=='apply_external_force_torque')
    if len(methods)!=2:raise ValueError('Pinned Isaac Lab event methods changed')
    tree=ast.Module(body=[*methods,event],type_ignores=[]);ast.fix_missing_locations(tree)
    namespace={'torch':torch,'SceneEntityCfg':lambda name:SimpleNamespace(name=name)}
    def uniform(lower,upper,shape,device):return torch.rand(shape,device=device)*(upper-lower)+lower
    namespace['math_utils']=SimpleNamespace(sample_uniform=uniform)
    exec(compile(tree,str(upstream/'event_manager.py'),'exec',flags=__future__.annotations.compiler_flag),namespace)
    port_rng=np.random.default_rng(315);ref_rng=np.random.default_rng(315)
    sampler=lambda shape:port_rng.random(shape,dtype=np.float32)
    port=IntervalWrenchEvents(model.nbody,terms,unit_sampler=sampler)
    reference_local=np.zeros((model.nbody,6),dtype='float32');reference_events=[];step=[0]
    class Asset:
        num_bodies=model.nbody;device='cpu'
        def set_external_force_and_torque(self,forces,torques,env_ids,body_ids):
            reference_local[body_ids,:3]=forces.numpy()[0];reference_local[body_ids,3:]=torques.numpy()[0]
            reference_events.append((step[0],list(body_ids)))
    asset=Asset();scene={term['asset']:asset for term in terms};scene_env=SimpleNamespace(scene=scene)
    configs=[]
    for term in terms:
        configs.append(SimpleNamespace(is_global_time=False,interval_range_s=term['interval'],
            func=namespace['apply_external_force_torque'],params={'force_range':term['force_range'],
                'torque_range':term['torque_range'],'asset_cfg':SimpleNamespace(name=term['asset'],body_ids=term['body_ids'])}))
    manager=SimpleNamespace(_mode_term_cfgs={'interval':configs},_mode_term_names={'interval':[t['name'] for t in terms]},_mode_class_term_cfgs={},
        _interval_term_time_left=[],_env=SimpleNamespace(num_envs=1,scene=scene),device='cpu')
    def torch_rand(*shape,device=None,**kwargs):
        if len(shape)==1 and isinstance(shape[0],(list,tuple)):shape=tuple(shape[0])
        return torch.from_numpy(ref_rng.random(shape,dtype=np.float32))
    report={'state':'checking','passed':False,'scope':'Actual pinned Isaac Lab apply/reset/external-force methods on controlled identical CPU RNG tape; not Kit/PhysX or CUDA RNG equivalence',
        'upstream_sources':read_json(upstream/'sources.json'),'terms':terms,'controls':0,
        'task_success':False,'original_domain_randomization_verified':False,'source_sha256':{
            'adapter':digest(__file__),'scheduler':digest(__file__.replace('decplm_interval_audit.py','decplm_interval_events.py'))}}
    path=directory/'scheduler-audit.json';write_json(path,report)
    try:
        with patch.object(torch,'rand',torch_rand):
            manager._interval_term_time_left=[torch.rand(1)*(t['interval'][1]-t['interval'][0])+t['interval'][0] for t in terms]
            for control in range(1,1201):
                step[0]=control
                if control in (380,1000):
                    reference_local.fill(0);namespace['reset'](manager);port.reset()
                namespace['apply'](manager,'interval',dt=.02);port.advance(.02)
                np.testing.assert_array_equal(port.time_left,np.asarray([v.item() for v in manager._interval_term_time_left],dtype='float32'))
                np.testing.assert_array_equal(port.local,reference_local)
                report['controls']=control
        if [(v['control'],v['body_ids']) for v in port.events]!=reference_events:raise AssertionError('Original event trigger order differs')
        # Runtime RNG/state serialization is tested separately without a tape.
        live=IntervalWrenchEvents(model.nbody,terms,seed=91)
        for _ in range(420):live.advance(.02)
        saved=json.loads(json.dumps(live.snapshot()));restored=IntervalWrenchEvents(model.nbody,terms,seed=0);restored.restore(saved)
        for _ in range(800):
            if live.advance(.02)!=restored.advance(.02):raise AssertionError('Resumed wrench events changed')
            np.testing.assert_array_equal(live.local,restored.local);np.testing.assert_array_equal(live.time_left,restored.time_left)
        if live.snapshot()!=restored.snapshot():raise AssertionError('Resumed scheduler RNG differs')
        report.update(state='checked',passed=True,scheduling_source_equivalence_on_identical_tape=True,
            observed_events=port.events,reset_controls=[380,1000],persistent_force_buffers_exact=True,
            serialized_resume_controls=800,serialized_rng_and_events_exact=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':run()
