"""Evaluate the actual original two-robot policy with native TGS/materials.

Starts a new task episode; historical solver checkpoints are never resumed.
All physics and policy inference are native TTNN. Host work is observations,
reward/termination, event sampling, progress persistence and rasterization.
"""
import argparse
import os
import re
import time
import traceback

import numpy as np

from .storage import DATA, now, read_json, write_json
from .decplm_parameter_world import digest


def run(identifier,controls=750,policy_training_run='runner-mutable-mass-gains-01'):
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_ISAAC_GRAPH_TRACE='1',TT_ISAAC_COMPACT_CONTACTS='1',
        TT_ISAAC_BROADPHASE_VARIANT='flat2d',TT_ISAAC_DYNAMICS_VARIANT='flat2d',TT_ISAAC_COUPLED_DRIVES='1',
        TT_ISAAC_JOINT_SPEED_LIMITS='1',TT_ISAAC_AUDIT_BROADPHASE='0',TT_METAL_TRACE_ALLOC_TRACKING='1',MUJOCO_GL='egl')
    from .decplm_tgs_env import LearnedTgsNpuEnv,checked_connected,PROFILE
    from .decplm_rsl import native_physics_only
    from .decplm_task_metrics import payload_metrics,SUCCESS_CONTRACT
    from .decplm_rollout import transport_evidence
    checked_connected()
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',identifier) or not 1<=controls<=750:
        raise ValueError('Invalid new original TGS task identifier or episode length')
    directory=DATA/'decplm/rollouts'/identifier;directory.mkdir(parents=True,exist_ok=True)
    path=directory/'status.json'
    if path.exists():raise FileExistsError('Preserve previous original TGS task evidence')
    report=dict(id=identifier,state='initializing',pid=os.getpid(),started_at=now(),updated_at=now(),
        controls=0,requested_controls=controls,frames=[],physics_backend='native-ttnn',policy_backend='native-ttnn',
        physics_cpu_fallback=False,isaac_kit_running=False,model_profile='source_nominal',
        task_success=False,pinch_success=False,lift_success=False,move_success=False,
        success_contract=SUCCESS_CONTRACT,physics_profile=PROFILE,
        execution_configuration=dict(policy_training_run=policy_training_run,physics_profile=PROFILE,
            broadphase_variant='source-contact-offset-aabb',dynamics_variant='flat2d',
            broadphase_trace=False,audit_broadphase=False),
        checkpoint_resume_supported=False,source_sha256=digest(__file__),full_goal_achieved=False,
        complete_physx_tgs_verified=False,original_isaac_parameter_binding_verified=False)
    write_json(path,report);env=None;started=time.perf_counter();held=0.;states=[]
    try:
        env=LearnedTgsNpuEnv(policy_training_run=policy_training_run,seed=42,training=False,low_noise=False,command=(0,0,0,.2))
        import mujoco
        mujoco.mj_saveModel(env.model,str(directory/'startup-properties.mjb'),None)
        initial=payload_metrics(env);origin=np.asarray(initial['box_xy'])
        report.update(state='running',upper_observations=52,lower_observations=45,critic_observations=104,
            origin_xy=origin.tolist(),
            physics_hz=200,policy_hz=50,robots=2,actuators=36,physics_configuration=dict(env.physics_config),
            policy_override=env.policy_override,learned_policy_runtime=env.policy_metadata(),physical_properties=env.property_metadata())
        write_json(path,report)
        print('ORIGINAL_TGS_TASK_READY',time.perf_counter()-started,flush=True)
        with native_physics_only():
            for step in range(controls):
                if (directory/'cancel.requested').exists():report['state']='cancelled';break
                if env.elapsed[0]>=5:env.command[0,0]=.15
                before=time.perf_counter()
                actor,critic,reward,terminated,truncated,info=env.policy_step()
                if actor.shape!=(1,2,52) or critic.shape!=(1,2,104):raise ValueError('Original observation ABI changed')
                summary={**info['physics'],**payload_metrics(env)}
                delta=np.asarray(summary['box_xy'])-origin
                command=env.data[0].xmat[env.box_id].reshape(3,3)@np.r_[env.command[0,:2],0.]
                projection,moved=transport_evidence(delta,command)
                pinch=all(f>=.1 for f in summary['pad_box_force_newtons'])
                held=held+.02 if pinch and summary['box_bottom_height']>.08 else 0.
                report['pinch_success']|=pinch;report['lift_success']|=held>=.5
                report['move_success']|=held>=.5 and moved
                report['task_success']=report['lift_success'] and report['move_success']
                current=dict(control=step+1,**summary,lift_hold_seconds=held,box_xy_displacement_m=float(np.linalg.norm(delta)),
                    commanded_xy_projection_m=projection,planar_world_command=command[:2].tolist(),
                    policy_control_wall_seconds=time.perf_counter()-before,
                    active_collision_groups=sorted({g for p in info['npu_steps'] for g in p['active_groups']}),
                    reward=np.asarray(reward).tolist(),terminated=bool(terminated[0]),truncated=bool(truncated[0]))
                sample=directory/f'control-{step+1:04d}.npz'
                np.savez(sample,qpos=env.data[0].qpos,qvel=env.data[0].qvel,actor=actor,critic=critic,
                    contact_forces=env.contact_forces,upper=env.upper_actions,lower=env.lower_actions,
                    local_wrench=env.wrench_events.local)
                current['output_sha256']=digest(sample);current['file']=sample.name;states.append(current)
                report.update(controls=step+1,last=current,updated_at=now(),wall_seconds=time.perf_counter()-started,
                    runtime=env.world.runtime_metadata(),physical_properties=env.property_metadata(),learned_policy_runtime=env.policy_metadata())
                if step%10==0 or step==controls-1 or terminated[0]:
                    from PIL import Image
                    file=f'frame-{step+1:05d}.png';Image.fromarray(env.render()).save(directory/file)
                    report['frames'].append(dict(control=step+1,time=summary['simulation_seconds'],file=file))
                write_json(directory/'trajectory.json',dict(samples=states,success_contract=SUCCESS_CONTRACT))
                write_json(path,report);print('CONTROL',current,flush=True)
                if terminated[0] or truncated[0]:
                    report['state']='terminated' if terminated[0] else 'finished';break
            else:report['state']='finished'
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        if hasattr(error,'groups'):report['required_collision_groups']=error.groups
        if env is not None:
            np.savez(directory/'error-state.npz',**env.world.read(('qpos','qvel','geom_xpos','geom_xmat')))
        raise
    finally:
        if states:
            positions=[];velocities=[]
            for item in states:
                with np.load(directory/item['file']) as a:positions.append(a['qpos']);velocities.append(a['qvel'])
            np.savez(directory/'states.npz',qpos=np.stack(positions),qvel=np.stack(velocities),
                controls=np.array([item['control'] for item in states]))
        if env is not None:
            report.update(runtime=env.world.runtime_metadata(),completed_physics_steps=env.world.steps,
                learned_policy_runtime=env.policy_metadata(),physical_properties=env.property_metadata())
            env.close()
        report.update(updated_at=now(),wall_seconds=time.perf_counter()-started)
        write_json(path,report)
    return report


def audit(identifier):
    """Recompute task geometry/predicates from every saved actual native pose."""
    import mujoco
    from .decplm_trajectory_audit import audit_samples,SUCCESS_FIELDS
    directory=DATA/'decplm/rollouts'/identifier
    report=read_json(directory/'status.json',{})
    if report.get('state') not in {'finished','terminated','cancelled','failed'} or not report.get('controls'):
        raise ValueError('Require a stopped actual TGS task with recorded controls')
    rows=read_json(directory/'trajectory.json')['samples'];positions=[];velocities=[];hashes={}
    if len(rows)!=report['controls']:raise ValueError('Original TGS control evidence is incomplete')
    for index,row in enumerate(rows,1):
        if row['control']!=index or row['file']!=f'control-{index:04d}.npz':raise ValueError('Original TGS controls are not consecutive')
        path=directory/row['file']
        if row['output_sha256']!=digest(path):raise ValueError('Actual TGS task physical output changed')
        with np.load(path) as a:positions.append(a['qpos']);velocities.append(a['qvel'])
        hashes[row['file']]=row['output_sha256']
    model=mujoco.MjModel.from_binary_path(str(directory/'startup-properties.mjb'))
    result=audit_samples(model,rows,positions,velocities,report['origin_xy'],speed_limits=False)
    for name in SUCCESS_FIELDS:
        if result[name]!=report[name]:result['failures'].append('Original TGS reported predicate disagrees: '+name)
    result.update(passed=not result['failures'],source_run=identifier,checked_at=now(),outputs_sha256=hashes,
        report_sha256=digest(directory/'status.json'),model_sha256=digest(directory/'startup-properties.mjb'),
        source_sha256=digest(__file__),success_contract=report['success_contract'],
        physics_profile=report['physics_profile'],strict_all_joint_speed_bounds_verified=False,
        scope='Independent C payload geometry for every actual adaptive TGS task control and original success/retention predicates; native pair-filtered force observations, not independent SDK force solve')
    write_json(directory/'trajectory-audit.json',result)
    if not result['passed']:raise AssertionError(result['failures'])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['run','audit'],nargs='?',default='run');parser.add_argument('--id',required=True)
    parser.add_argument('--controls',type=int,default=750);parser.add_argument('--policy-training-run',default='runner-mutable-mass-gains-01')
    args=parser.parse_args();audit(args.id) if args.mode=='audit' else run(args.id,args.controls,args.policy_training_run)
