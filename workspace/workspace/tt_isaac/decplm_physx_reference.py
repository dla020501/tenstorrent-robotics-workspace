"""Separate CPU PhysX golden reference; never a runtime physics fallback.

Uses the existing project's read-only reference adapter and original USD assets,
with an owned output scene. Success here gives no credit to an NPU task.
"""
import argparse
import hashlib
import os
from pathlib import Path
import site
import sys
import time

import numpy as np

from .storage import ROOT, DATA, now, write_json
from .decplm_task_metrics import payload_metrics


def run(identifier, controls=750):
    project=ROOT/'Decentralized-Pinch-Lift-Move'
    sdk=project/'.venv-physx/lib/python3.12/site-packages'
    if not sdk.is_dir():raise RuntimeError('Existing CPU PhysX SDK environment is unavailable')
    site.addsitedir(str(sdk));sys.path.insert(0,str(project))
    from decplm_mujoco.physx_reference_env import PhysXReferenceEnv
    from decplm_mujoco.physx_reference_scene import build_scene
    from decplm_mujoco.convert_assets import DEFAULT_SOURCE
    import ovphysx
    directory=DATA/'decplm/reference'/identifier
    directory.mkdir(parents=True,exist_ok=False)
    source_paths=[project/'decplm_mujoco'/name for name in
                  ('physx_reference_env.py','physx_reference_scene.py','env.py','evaluation_protocol.py',
                   'physx_randomization.py','math_utils.py','convert_assets.py')]
    source_paths.extend([Path(DEFAULT_SOURCE),DATA/'decplm/policy-weights.npz'])
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    sources=hashes()
    report={'state':'initializing','id':identifier,'pid':os.getpid(),'started_at':now(),
            'physics_backend':'ovphysx-cpu-reference','policy_backend':'numpy-reference',
            'npu_device_opened':False,'isaac_kit_running':False,'original_isaaclab_equivalence':False,
            'task_success':False,'reference_task_success':False,'source_hashes':sources,
            'scope':'Separate full original two-robot CPU PhysX reference with original checkpoints; never replaces native task physics or grants native success',
            'ovphysx_version':getattr(ovphysx,'__version__','unknown'),'controls':0}
    path=directory/'status.json';write_json(path,report)
    weights=np.load(DATA/'decplm/policy-weights.npz')
    def predict(part,observation):
        x=np.asarray(observation,dtype='float32').reshape(-1,52 if part=='high' else 45)
        indices=[i for i in range(0,8,2) if f'{part}.{i}.weight' in weights]
        for i in indices:
            x=x@weights[f'{part}.{i}.weight'].T+weights[f'{part}.{i}.bias']
            if i!=indices[-1]:x=np.where(x>=0,x,np.expm1(np.minimum(x,0.)))
        return x
    env=None;trace=[];held=0;max_hold=0;started=time.perf_counter()
    success={'pinch_success':False,'lift_success':False,'move_success':False}
    try:
        scene=build_scene(directory/'scene.usdc',box_mass=1.,unique_materials=True)
        report['scene_sha256']=hashlib.sha256(scene.read_bytes()).hexdigest()
        env=PhysXReferenceEnv(seed=42,command=(0,0,0,.2),low_noise=False,
                              scene_path=scene,high_noise='none',pose_mode='continuous',
                              domain_randomization=False,initial_jitter=False,monitor_collisions=True)
        origin=np.asarray(payload_metrics(env)['box_xy'])
        report.update(state='running',updated_at=now())
        write_json(path,report)
        for control in range(1,controls+1):
            if env.elapsed[0]>=5:env.command[0,0]=.15
            observation,_=env.observations()
            _,_,_,terminated,truncated,info=env.step(predict('high',observation),lambda x:predict('low',x))
            geometry=payload_metrics(env);forces=env.contact_forces[0]
            pinch=bool(np.all(forces>=.1));held=held+1 if pinch and geometry['box_bottom_height']>.08 else 0
            max_hold=max(max_hold,held)
            command=env.data[0].xmat[env.box_id].reshape(3,3)@np.r_[env.command[0,:2],0.]
            speed=float(np.linalg.norm(command[:2]));delta=np.asarray(geometry['box_xy'])-origin
            projection=float(delta@command[:2]/speed) if speed>1e-8 else 0.
            success['pinch_success']|=pinch;success['lift_success']|=held>=25
            success['move_success']|=bool(held>=25 and speed>1e-8 and projection>=.1)
            row={'control':control,'simulation_seconds':control*.02,**geometry,
                 'pad_box_force_newtons':forces.tolist(),'lift_hold_seconds':held*.02,
                 'commanded_xy_projection_m':projection,'command':env.command[0].tolist(),
                 'failure_flags':info['failure_flags'],'terminated':bool(terminated[0]),'truncated':bool(truncated[0])}
            trace.append({**row,'qpos':env.data[0].qpos.copy(),'qvel':env.data[0].qvel.copy()})
            report.update(controls=control,last=row,reference_success=dict(success),
                          reference_task_success=success['lift_success'] and success['move_success'],
                          maximum_hold_seconds=max_hold*.02,updated_at=now())
            if control%25==0 or terminated[0] or truncated[0]:write_json(path,report);print('CPU_PHYSX_REFERENCE',row,flush=True)
            if terminated[0] or truncated[0]:
                report['state']='terminated' if terminated[0] else 'finished';break
        else:report['state']='finished'
        if hashes()!=sources:raise RuntimeError('Source reference adapter changed during execution; preserve diagnostic but do not accept it')
        report['source_unchanged']=True
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        if trace:
            np.savez(directory/'states.npz',controls=[r['control'] for r in trace],
                     qpos=np.stack([r['qpos'] for r in trace]),qvel=np.stack([r['qvel'] for r in trace]))
            write_json(directory/'measurements.json',[{k:v for k,v in r.items() if k not in ('qpos','qvel')} for r in trace])
        report.update(updated_at=now(),wall_seconds=time.perf_counter()-started);write_json(path,report)
        if env is not None:env.close()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True);parser.add_argument('--controls',type=int,default=750)
    args=parser.parse_args()
    import re
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.id) or not 1<=args.controls<=750:parser.error('Invalid reference run')
    run(args.id,args.controls)
