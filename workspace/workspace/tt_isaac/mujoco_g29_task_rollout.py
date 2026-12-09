"""Run original two-agent policies through the verified MuJoCo NPU adapter."""
import argparse
import fcntl
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
from .storage import DATA,now,write_json,read_json
from .decplm_task_metrics import SUCCESS_CONTRACT,payload_metrics,restore_success


def transport_evidence(displacement,world_command):
    delta=np.asarray(displacement,dtype=float)[:2];command=np.asarray(world_command,dtype=float)[:2]
    speed=float(np.linalg.norm(command))
    projection=float(np.dot(delta,command)/speed) if speed>1e-8 else 0.
    return projection,bool(speed>1e-8 and projection>=.1)


def run(identifier,controls,render_every=10,resume_from=None,policy_training_run=None,physics_profile='nominal'):
    if physics_profile!='nominal' or resume_from or policy_training_run:
        raise ValueError('New nominal original-policy episode required for this MuJoCo integration')
    directory=DATA/'decplm'/'rollouts'/identifier;directory.mkdir(parents=True,exist_ok=True)
    # A web launch records its PID before releasing this guard. CLI launches use
    # the same guard, so the first worker report cannot race the launch report.
    with (DATA.parent/'launch.lock').open('w') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        existing=read_json(directory/'status.json',{})
        if existing and not (existing.get('state')=='starting' and existing.get('pid')==os.getpid()):
            raise FileExistsError('Use a new rollout ID to preserve existing evidence')
    report={'id':identifier,'state':'initializing','task_success':False,'pinch_success':False,'lift_success':False,
            'move_success':False,'physics_backend':'native-ttnn','policy_backend':'native-ttnn','model_profile':'source_nominal',
            'isaac_kit_running':False,'physics_cpu_fallback':False,'started_at':now(),'updated_at':now(),'frames':[],'controls':0,
            'pid':os.getpid(),'requested_controls':controls}
    report['success_contract']=SUCCESS_CONTRACT
    report['execution_configuration']={'broadphase_variant':os.environ.get('TT_ISAAC_BROADPHASE_VARIANT','default'),
        'dynamics_variant':os.environ.get('TT_ISAAC_DYNAMICS_VARIANT','default'),
        'broadphase_trace':os.environ.get('TT_ISAAC_TRACE_BROADPHASE','0')=='1',
        'audit_broadphase':os.environ.get('TT_ISAAC_AUDIT_BROADPHASE','0')=='1'}
    report['execution_configuration']['joint_speed_limits']=os.environ.get('TT_ISAAC_JOINT_SPEED_LIMITS','0')=='1'
    report['execution_configuration']['coupled_drives']=os.environ.get('TT_ISAAC_COUPLED_DRIVES','0')=='1'
    report['execution_configuration']['policy_training_run']=policy_training_run
    report['execution_configuration']['physics_profile']=physics_profile
    path=directory/'status.json';write_json(path,report)
    report['execution_configuration'].update(physics_backend='mujoco-g29',mujoco_backend='mujoco-g29-task-v1')
    report['checkpoint_resume_supported']=False
    report['source_closed_integration_verified']=False
    env=None;started=time.perf_counter();held=0.;trace=[]
    try:
        if report['execution_configuration']['coupled_drives']:
            if not read_json(DATA/'decplm/coupled-drive/connected/validation.json',{}).get('passed'):
                raise ValueError('Coupled contact/drive/speed physics needs an independent connected reference gate before a task rollout')
            if not read_json(DATA/'decplm/coupled-drive/world-trace.json',{}).get('passed'):
                raise ValueError('Coupled contact/drive/speed physics needs loaded full-world trace validation before a task rollout')
        from .mujoco_g29_task_env import MujocoTaskEnv as DecplmNpuEnv
        from .decplm_world import MissingCollisionProgram
        import mujoco
        from . import mujoco_g29_task_checkpoint as checkpoint
        selected_policy=None
        if policy_training_run is not None:
            from .decplm_dynamic_policy import policy_descriptor
            selected_policy=policy_descriptor(DATA/'decplm',policy_training_run)
            report['policy_override']=selected_policy
        resumed=None
        if resume_from:
            import re
            from .decplm_jobs import read_rollout,ACTIVE
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',resume_from) or resume_from==identifier:
                raise ValueError('Invalid checkpoint source run')
            source=directory.parent/resume_from
            source_report=read_rollout(source)
            if not source_report or source_report.get('state') in ACTIVE:raise ValueError('Checkpoint source run must have stopped')
            resumed=checkpoint.load(source/'checkpoint.npz',DATA/'decplm',
                                    velocity_limits=report['execution_configuration']['joint_speed_limits'],
                                    implicit_drives=report['execution_configuration']['coupled_drives'],
                                    policy_override=selected_policy,physics_profile=physics_profile)
            if resumed[0]['control']>=controls:raise ValueError('Requested final control must exceed the checkpoint control')
            report.update(controls=resumed[0]['control'],resumed_from=resume_from,
                          resumed_at_control=resumed[0]['control'],last=resumed[0].get('last'))
            write_json(path,report)
        if physics_profile=='mass-gains-events':
            from .decplm_wrench_env import IntervalTrainingNpuEnv,LearnedIntervalNpuEnv
            options={'seed':42,'training':False,'low_noise':False,'command':(0,0,0,.2)}
            env=(IntervalTrainingNpuEnv(**options) if policy_training_run is None else
                 LearnedIntervalNpuEnv(policy_training_run=policy_training_run,**options))
            if policy_training_run is not None:
                if env.policy_override!=selected_policy:raise ValueError('Learned policy changed during interval-world preparation')
                report['learned_policy_runtime']=env.policy_metadata()
            import mujoco
            mujoco.mj_saveModel(env.model,str(directory/'startup-properties.mjb'),None)
            report['physical_properties']=env.property_metadata()
        elif policy_training_run is None:
            env=DecplmNpuEnv(record_directory=directory,seed=42,training=False,low_noise=False,command=(0,0,0,.2))
        else:
            from .decplm_learned_env import LearnedPolicyNpuEnv
            env=LearnedPolicyNpuEnv(policy_training_run=policy_training_run,seed=42,training=False,low_noise=False,command=(0,0,0,.2))
            if env.policy_override!=selected_policy:raise ValueError('Learned policy changed during task preparation')
            report['learned_policy_runtime']=env.policy_metadata()
        from .mujoco_g29_task_run import checked_contract
        checked_contract(identifier)
        initial_geometry=payload_metrics(env)
        origin=np.asarray(initial_geometry['box_xy'])
        if resumed:
            metadata,values=resumed
            checkpoint.restore(env,metadata,values)
            origin,held,success,migrated=restore_success(metadata,origin)
            last={**(metadata.get('last') or {}),**payload_metrics(env),'lift_hold_seconds':held}
            delta=np.asarray(last['box_xy'])-origin
            world_command=env.data[0].xmat[env.box_id].reshape(3,3)@np.r_[env.command[0,:2],0.]
            last.update(box_xy_displacement_m=float(np.linalg.norm(delta)),
                        commanded_xy_projection_m=transport_evidence(delta,world_command)[0],
                        planar_world_command=world_command[:2].tolist())
            report.update(success,controls=metadata['control'],last=last,
                          resumed_from=resume_from,resumed_at_control=metadata['control'])
            if migrated:report['legacy_height_success_credit_discarded']=True
        report.update(state='running',upper_observations=52,lower_observations=45,critic_observations=104,
                      physics_hz=200,policy_hz=50,robots=2,actuators=36,
                      physics_configuration=dict(env.physics_config))
        authored=read_json(DATA/'decplm/source-contact-parameters-audit.json')
        if authored is not None:
            report['physics_configuration']['contact_authoring_properties']={key:authored[key] for key in
                ('robot_max_depenetration_velocity_m_s','native_depenetration_bias_limit_implemented',
                 'payload_contact_offset_m','compiled_payload_margin_m','contact_offset_mapping_implemented')}
        if env.world.velocity_limiter is not None:
            report['physics_configuration'].update(source_arm_velocity_limit_enforced=True,
                joint_speed_limits=env.world.velocity_limiter.metadata(),
                remaining='관절 속도 한도는 질량 행렬을 통한 연동 충격량으로 적용. PhysX 접촉·drive 동시 해법의 동등성은 미검증')
        if env.world.coupled_solver is not None:
            report['physics_configuration'].update(source_arm_velocity_limit_enforced=True,
                implicit_endpoint_motor_force_bounded=True,coupled_implicit_drives=env.world.coupled_solver.metadata(),
                remaining='접촉·모터 토크·관절 속도를 함께 풉니다. 침투 해소 속도·접촉 오프셋·재질 및 PhysX TGS 동등성은 미검증')
        write_json(path,report);print('ENVIRONMENT_READY',time.perf_counter()-started,flush=True)
        # Any accidental host physics step/FK call in the rollout is an error.
        # Coordinate conversion (mj_objectVelocity) and rasterization are allowed.
        with ExitStack() as audit:
            def forbidden(*a,**kw):raise RuntimeError('CPU physics fallback attempted during original-policy NPU rollout')
            for name in ('mj_step','mj_step1','mj_step2','mj_forward','mj_forwardSkip','mj_kinematics',
                         'mj_fwdPosition','mj_fwdVelocity','mj_fwdActuation','mj_fwdAcceleration','mj_Euler','mj_implicit'):
                if hasattr(mujoco,name):audit.enter_context(patch.object(mujoco,name,forbidden))
            for step in range(int(env.episode_steps[0]),controls):
                if (directory/'cancel.requested').exists():report['state']='cancelled';break
                if env.elapsed[0]>=5:env.command[0,0]=.15
                control_started=time.perf_counter()
                actor,critic,reward,terminated,truncated,info=env.policy_step()
                control_wall=time.perf_counter()-control_started
                summary={**info['physics'],**payload_metrics(env)}
                bottom=summary['box_bottom_height'];force=summary['pad_box_force_newtons']
                delta=np.asarray(summary['box_xy'])-origin
                displacement=float(np.linalg.norm(delta))
                world_command=env.data[0].xmat[env.box_id].reshape(3,3)@np.r_[env.command[0,:2],0.]
                projection,commanded_move=transport_evidence(delta,world_command)
                pinch=all(f>=.1 for f in force)
                held=held+.02 if pinch and bottom>.08 else 0.
                report['pinch_success']=report['pinch_success'] or pinch
                report['lift_success']=report['lift_success'] or held>=.5
                report['move_success']=report['move_success'] or (held>=.5 and commanded_move)
                report['task_success']=report['lift_success'] and report['move_success']
                current={'control':step+1,**summary,'box_xy_displacement_m':displacement,'lift_hold_seconds':held,
                         'policy_control_wall_seconds':control_wall,
                         'commanded_xy_projection_m':projection,'planar_world_command':world_command[:2].tolist(),
                         'active_collision_groups':sorted({group for physics in info['npu_steps'] for group in physics['active_groups']}),
                         'reward':np.asarray(reward).tolist(),'terminated':bool(terminated[0]),'truncated':bool(truncated[0])}
                report.update(controls=step+1,last=current,updated_at=now(),wall_seconds=time.perf_counter()-started,
                              contact_storage_counts=dict(env.world.selection_counts),
                              broadphase_audited_steps=env.world.broadphase_audit_steps)
                if env.world.velocity_limiter is not None:
                    report['joint_speed_limits_runtime']=env.world.velocity_limiter.metadata()
                if env.world.coupled_solver is not None:
                    report['coupled_drive_runtime']=env.world.coupled_solver.metadata()
                if policy_training_run is not None:report['learned_policy_runtime']=env.policy_metadata()
                if physics_profile!='nominal':report['physical_properties']=env.property_metadata()
                trace.append({**current,'qpos':env.data[0].qpos.copy(),'qvel':env.data[0].qvel.copy()})
                saved=checkpoint.save(directory/'checkpoint.npz',env,origin,held,report)
                report['checkpoint']={'control':saved['control'],'physics_steps':saved['physics_steps'],
                                      'file':'checkpoint.npz','recorded_at':saved['recorded_at']}
                if step%render_every==0 or step==controls-1 or terminated[0]:
                    from PIL import Image
                    name=f'frame-{step+1:05d}.png';Image.fromarray(env.render()).save(directory/name)
                    report['frames'].append({'control':step+1,'time':summary['simulation_seconds'],'file':name})
                write_json(path,report);print('CONTROL',current,flush=True)
                if terminated[0] or truncated[0]:
                    report['state']='terminated' if terminated[0] else 'finished'
                    break
            else:report['state']='finished'
        if trace:
            np.savez(directory/'states.npz',qpos=np.stack([x['qpos'] for x in trace]),qvel=np.stack([x['qvel'] for x in trace]),
                     controls=np.asarray([x['control'] for x in trace]))
        report['control_flag_words']=env.world.control_flag_words
        report['runtime']=env.world.runtime_metadata()
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}')
        if hasattr(error,'groups'):report['required_collision_groups']=error.groups
        if env is not None and env.world is not None:
            try:
                diagnostic=env.world.read(('qpos','qvel','geom_xpos','geom_xmat'))
                if hasattr(env.world,'last_broadphase'):
                    diagnostic.update({name:env.world.ttnn.to_torch(value).numpy().copy()
                                       for name,value in zip(('broadphase_pairs','broadphase_groups'),env.world.last_broadphase)})
                    program=env.world.broadphase
                    if program.fixed_slots_ready:
                        diagnostic.update({f'broadphase_input_{i}':env.world.ttnn.to_torch(value).numpy().copy()
                                           for i,value in enumerate(program.input_slots)})
                        from .generated_runtime import device_only
                        with device_only(env.world.utils):program._run_into_slots()
                        diagnostic.update({name:env.world.ttnn.to_torch(value).numpy().copy()
                                           for name,value in zip(('broadphase_eager_pairs','broadphase_eager_groups'),program.output_slots)})
                np.savez(directory/'error-state.npz',**diagnostic)
            except Exception as diagnostic_error:report['diagnostic_error']=str(diagnostic_error)
        traceback.print_exc();raise
    finally:
        if trace and not (directory/'states.npz').exists():
            np.savez(directory/'states.npz',qpos=np.stack([x['qpos'] for x in trace]),qvel=np.stack([x['qvel'] for x in trace]),
                     controls=np.asarray([x['control'] for x in trace]))
        if env is not None and env.world is not None:
            report.update(runtime=env.world.runtime_metadata(),completed_physics_steps=env.world.steps)
            if policy_training_run is not None:report['learned_policy_runtime']=env.policy_metadata()
            if physics_profile!='nominal':report['physical_properties']=env.property_metadata()
        report.update(updated_at=now(),wall_seconds=time.perf_counter()-started);write_json(path,report)
        if env is not None:env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',default='original-policy');parser.add_argument('--controls',type=int,default=750)
    parser.add_argument('--render-every',type=int,default=10);parser.add_argument('--resume-from')
    parser.add_argument('--policy-training-run',help='Evaluate this completed original-runner learned upper policy on NPU')
    parser.add_argument('--physics-profile',choices=['nominal','mass-gains-events'],default='nominal')
    args=parser.parse_args()
    import re
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.id) or not 1<=args.controls<=1500 or args.render_every<1:parser.error('Invalid rollout parameters')
    run(args.id,args.controls,args.render_every,args.resume_from,args.policy_training_run,args.physics_profile)
