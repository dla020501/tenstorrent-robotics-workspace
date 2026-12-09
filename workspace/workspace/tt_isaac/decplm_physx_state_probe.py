"""Compare one control in CPU PhysX from a saved native state and native actions.

Only the independent CPU reference is assigned diagnostic initial conditions.
Nothing is restored into, or supplied back to, a live NPU task.
"""
import argparse
import hashlib
import json
from pathlib import Path
import site
import sys
import re

import numpy as np

from .storage import DATA,ROOT,write_json,now
from .decplm_task_metrics import payload_metrics


def checkpoint(path):
    with np.load(path,allow_pickle=False) as archive:
        metadata=json.loads(archive['metadata'].tobytes())
        return metadata,{k:archive[k].copy() for k in archive.files if k!='metadata'}


def run(control,source_run=None):
    if source_run is not None and not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',source_run):
        raise ValueError('Invalid source run')
    project=ROOT/'Decentralized-Pinch-Lift-Move'
    site.addsitedir(str(project/'.venv-physx/lib/python3.12/site-packages'));sys.path.insert(0,str(project))
    from decplm_mujoco.physx_reference_env import PhysXReferenceEnv
    from decplm_mujoco.physx_reference_scene import build_scene
    from decplm_mujoco.math_utils import quat_matrix
    root=DATA/'decplm';captured=root/'reference/native-contact-checkpoints'
    if source_run is not None:captured=root/'rollouts'/source_run/'boundaries'
    start,values=checkpoint(captured/f'control-{control}.npz')
    end,next_values=checkpoint(captured/f'control-{control+1}.npz')
    if (start['source_run']!=end['source_run'] or end['control']!=start['control']+1
        or start['control']!=control or (source_run is not None and start['source_run']!=source_run)):
        raise ValueError('Require adjacent controls from the same actual native run')
    digest=hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest()
    if any(meta['provenance']['model']!=digest for meta in (start,end)):
        raise ValueError('Native checkpoint model changed')
    label=f'physx-{source_run}-state-{control}' if source_run is not None else f'physx-state-{control}'
    directory=root/'reference'/label;directory.mkdir(exist_ok=False)
    report={'state':'initializing','source_run':start['source_run'],'source_control':control,
            'task_success':False,'physics_backend':'ovphysx-cpu-reference',
            'native_physics_contract':start['physics_contract'],
            'checkpoint_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (captured/f'control-{control}.npz',captured/f'control-{control+1}.npz')},
            'scope':'Independent CPU PhysX initialized to a saved NPU pose/velocity with recorded next native actions; no native state modification or success credit'}
    path=directory/'status.json';write_json(path,report);env=None
    try:
        scene=build_scene(directory/'scene.usdc',box_mass=1.,unique_materials=True)
        env=PhysXReferenceEnv(seed=42,command=(0,0,0,.2),low_noise=False,scene_path=scene,
                              domain_randomization=False,initial_jitter=False,monitor_collisions=True)
        qpos=values['physics.qpos'];qvel=values['physics.qvel'];kind=env.Kind
        root_fields={name:{} for name in ('rootPosition','rootOrientation','rootLinearVelocity','rootAngularVelocity')}
        for agent in range(2):
            actor=f'/World/Robot_{agent}/Asset/base';qa=int(env.base_qadr[agent]);body=env.base_ids[agent]
            va=int(env.model.jnt_dofadr[env.model.body_jntadr[body]])
            quaternion=qpos[qa+3:qa+7]
            root_fields['rootPosition'][actor]=qpos[qa:qa+3]
            root_fields['rootOrientation'][actor]=quaternion[[1,2,3,0]]
            root_fields['rootLinearVelocity'][actor]=qvel[va:va+3]
            root_fields['rootAngularVelocity'][actor]=quat_matrix(quaternion)@qvel[va+3:va+6]
        for name,content in root_fields.items():env._write_rows(kind.ARTICULATION,name,content)
        positions={};velocities={}
        for name in env._read(kind.ARTICULATION_JOINT,'jointPosition'):
            agent=int(name.split('/')[2].split('_')[-1]);joint=env.model.joint(f'robot{agent}/'+name.split('/')[-1]).id
            positions[name]=[float(np.degrees(qpos[env.model.jnt_qposadr[joint]]))]
            velocities[name]=[float(np.degrees(qvel[env.model.jnt_dofadr[joint]]))]
        env._write_rows(kind.ARTICULATION_JOINT,'jointPosition',positions)
        env._write_rows(kind.ARTICULATION_JOINT,'jointVelocity',velocities)
        qa=int(env.box_qadr);va=int(env.model.jnt_dofadr[env.model.body_jntadr[env.box_id]])
        quaternion=qpos[qa+3:qa+7];rotation=quat_matrix(quaternion);omega=rotation@qvel[va+3:va+6]
        payload={'position':qpos[qa:qa+3],'orientation':quaternion[[1,2,3,0]],
                 'linearVelocity':qvel[va:va+3]+np.cross(omega,rotation@np.array([0,0,.35])),
                 'angularVelocity':omega}
        for name,content in payload.items():env._write_rows(kind.RIGID_BODY,name,{'/World/Payload':content})
        env._sync_state()
        np.savez(directory/'initial-reference.npz',qpos=env.data[0].qpos,qvel=env.data[0].qvel)
        pos_errors=[];rotation_errors=[]
        for joint in range(env.model.njnt):
            qa=int(env.model.jnt_qposadr[joint]);n=7 if int(env.model.jnt_type[joint])==0 else 1
            actual=env.data[0].qpos[qa:qa+n];expected=qpos[qa:qa+n]
            pos_errors.append(float(np.max(abs(actual[:3 if n==7 else 1]-expected[:3 if n==7 else 1]))))
            if n==7:rotation_errors.append(float(min(np.linalg.norm(actual[3:]-expected[3:]),np.linalg.norm(actual[3:]+expected[3:]))))
        report['initial_state_max_errors']={'position_or_joint_angle':max(pos_errors),'quaternion_sign_invariant':max(rotation_errors),
                                            'velocity':float(np.max(abs(env.data[0].qvel-qvel)))}
        if max(report['initial_state_max_errors'].values())>2e-5:
            raise ValueError('CPU reference state assignment did not match the native checkpoint')
        for name in ('episode_steps','elapsed','command','resample_time','upper_actions','previous_upper','lower_actions'):
            getattr(env,name)[:]=values['env.'+name]
        actions=next_values['env.upper_actions'];lower=next_values['env.lower_actions']
        _,_,_,terminated,truncated,info=env.step(actions,lambda _:lower)
        report.update(state='compared',native_final_geometry=end['last'],cpu_reference_geometry=payload_metrics(env),
                      native_final_pad_forces=end['last']['pad_box_force_newtons'],
                      cpu_reference_pad_forces=env.contact_forces[0].tolist(),
                      reference_failure_flags=info['failure_flags'],
                      max_qpos_difference=float(np.max(abs(env.data[0].qpos-next_values['physics.qpos']))),
                      max_qvel_difference=float(np.max(abs(env.data[0].qvel-next_values['physics.qvel']))))
        np.savez(directory/'final-reference.npz',qpos=env.data[0].qpos,qvel=env.data[0].qvel)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        write_json(path,{**report,'checked_at':now()})
        if env is not None:env.close()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--control',type=int,required=True)
    parser.add_argument('--run',help='Read captured boundaries from this actual NPU run')
    args=parser.parse_args()
    if args.control<1:parser.error('Invalid native control')
    print(json.dumps(run(args.control,args.run),ensure_ascii=False))
