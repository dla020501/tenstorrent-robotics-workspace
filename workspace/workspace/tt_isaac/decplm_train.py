"""Run the project's original RSL-RL trainer against native NPU physics.

Upper sampling, rollout storage and GAE use explicit Torch CPU. The default
learner is Torch CPU; an optional gated TTNN backend computes loss/backprop/Adam.
Frozen lower inference, controller, physics and runtime reset/FK use TTNN.
This does not establish full randomized/batched training or task success.
"""
import argparse
import hashlib
import importlib.metadata
import os
import re
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .storage import DATA,ROOT,read_json,write_json,now


def original_runner_config():
    # Original finetuning config inherits these base PPO values. No Isaac Kit
    # config classes are imported; exact source files are hashed in each report.
    return {'num_steps_per_env':24,'save_interval':500,'empirical_normalization':False,
            'run_name':'native-ttnn-original-task',
            'logger':'tensorboard','policy':{'class_name':'rsl_rl_drail.modules.DRAILActorCritic',
               'actor_hidden_dims':[128,128],'critic_hidden_dims':[128,128],
               'activation':'ELU','init_noise_std':1.,'learnable_std':True},
            'algorithm':{'class_name':'rsl_rl_demarl.algorithms.PPO','value_loss_coef':1.,
               'use_clipped_value_loss':True,'clip_param':.2,'entropy_coef':.005,
               'num_learning_epochs':5,'num_mini_batches':4,'learning_rate':.001,
               'schedule':'adaptive','gamma':.99,'lam':.95,'desired_kl':.01,
               'max_grad_norm':1.,'symmetry_cfg':None}}


def cpu_checkpoint(source,target):
    """Preserve checkpoint values while removing original CUDA storage tags.

    The original runner load() omits map_location. Materialize its unchanged
    dictionary on the explicitly selected CPU learner before invoking load().
    """
    values=torch.load(source,map_location='cpu',weights_only=True)
    torch.save(values,target)
    return target


def sources(learner_backend='torch-cpu',physics_profile='nominal'):
    from .decplm_checkpoint import provenance
    result=provenance(DATA/'decplm')
    paths=[ROOT/'tt_isaac'/name for name in ('decplm_rsl.py','decplm_train.py','decplm_learner_capture.py')]
    if physics_profile=='mass-gains':paths.extend(ROOT/'tt_isaac'/name for name in
            ('decplm_parameter_env.py','decplm_parameter_world.py','decplm_parameter_connected.py'))
    if learner_backend=='native-ttnn':paths.extend(ROOT/'tt_isaac'/name for name in
            ('decplm_native_learner.py','jax_ppo.py','decplm_ppo.py'))
    project=ROOT/'Decentralized-Pinch-Lift-Move'
    paths.extend(project/'drail_learning'/package/package/path for package,path in (
        ('rsl_rl_demarl','runners/on_policy_runner.py'),('rsl_rl_demarl','algorithms/ppo.py'),
        ('rsl_rl_demarl','storage/rollout_storage.py'),('rsl_rl_drail','runners/on_policy_runner.py')))
    for path in paths:result[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def run(identifier,iterations,seed,nominal_init=False,random_clock=True,checkpoint=None,initial_steps=None,
        capture_learner=False,learner_backend='torch-cpu',native_learner_capture=None,physics_profile='nominal'):
    if learner_backend not in {'torch-cpu','native-ttnn'}:raise ValueError('Unknown learner backend')
    if physics_profile not in {'nominal','mass-gains'}:raise ValueError('Unknown physical property profile')
    directory=DATA/'decplm/training'/identifier
    directory.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();env=None;runner=None;capture=None;native_engine=None
    report={'id':identifier,'state':'initializing','pid':os.getpid(),'started_at':now(),
            'updated_at':now(),'task_success':False,'training_execution_verified':False,
            'physics_backend':'native-ttnn','physics_cpu_fallback':False,
            'learner_backend':learner_backend,'upper_policy_sampling_backend':'torch-cpu',
            'lower_policy_backend':'native-ttnn','iterations_requested':iterations,
            'nominal_initialization':nominal_init,'original_domain_randomization_verified':False,
            'explicit_initial_episode_steps':initial_steps,
            'capture_learner_batches':capture_learner,
            'native_learner_execution_verified':False,
            'physics_profile':physics_profile,
            'scope':'Original RSL-RL runner on complete two-robot task; explicit learner backend, CPU sampling/storage/GAE; no CPU physical stepping',
            'source_hashes':sources(learner_backend,physics_profile)}
    path=directory/'status.json';write_json(path,report)
    try:
        if learner_backend=='native-ttnn':
            if capture_learner:raise ValueError('Native updates use their own device-input/output recorder')
            if native_learner_capture is None:raise ValueError('Provide actual original-training native learner gates')
            from .decplm_ppo import checked_source
            checked_source(Path(native_learner_capture))
            gate=read_json(Path(native_learner_capture)/'native.json',{})
            if not gate.get('passed') or not gate.get('split_update_passed'):
                raise ValueError('Native learner gradient/Adam kernels must pass before opening the physical world')
        report['execution_configuration']={
            'broadphase_variant':os.environ.get('TT_ISAAC_BROADPHASE_VARIANT','default'),
            'dynamics_variant':os.environ.get('TT_ISAAC_DYNAMICS_VARIANT','default'),
            'graph_trace':os.environ.get('TT_ISAAC_GRAPH_TRACE','0')=='1',
            'compact_contacts':os.environ.get('TT_ISAAC_COMPACT_CONTACTS','0')=='1',
            'joint_speed_limits':os.environ.get('TT_ISAAC_JOINT_SPEED_LIMITS','0')=='1',
            'coupled_drives':os.environ.get('TT_ISAAC_COUPLED_DRIVES','0')=='1'}
        if report['execution_configuration']['coupled_drives']:
            from .jax_coupled_drive import POLICY
            for name in ('connected/validation.json','world-trace.json'):
                gate=read_json(DATA/'decplm/coupled-drive'/name,{})
                policy=gate.get('contact_solver_policy',gate.get('runtime',{}).get('contact_solver_policy'))
                if not gate.get('passed') or policy!=POLICY:
                    raise RuntimeError('Coupled training requires current connected and loaded trace gates')
        if importlib.metadata.version('rsl-rl-lib')!='2.3.0':raise RuntimeError('Use the original pinned RSL-RL v2.3.0')
        torch.set_num_threads(1);torch.manual_seed(seed)
        base=ROOT/'Decentralized-Pinch-Lift-Move/drail_learning'
        sys.path[:0]=[str(base/'rsl_rl_drail'),str(base/'rsl_rl_demarl')]
        from rsl_rl_demarl.runners import OnPolicyRunner
        from .decplm_rsl import OriginalRslVecEnv
        from decplm_mujoco.paths import HIGH_CHECKPOINT
        selected=Path(checkpoint) if checkpoint else HIGH_CHECKPOINT
        report['checkpoint_source']=str(selected);report['checkpoint_sha256']=hashlib.sha256(selected.read_bytes()).hexdigest()
        env_options={'seed':seed,'training':not nominal_init,'low_noise':not nominal_init,
                     'command':(0,0,0,.2) if nominal_init else None}
        if physics_profile=='mass-gains':
            from .decplm_parameter_env import ParameterizedTrainingNpuEnv
            env=OriginalRslVecEnv(env=ParameterizedTrainingNpuEnv(**env_options))
            import mujoco
            mujoco.mj_saveModel(env.env.model,str(directory/'startup-properties.mjb'),None)
            report['physical_properties']=env.env.property_metadata()
        else:env=OriginalRslVecEnv(**env_options)
        def physics_progress():
            report.update(completed_policy_steps=env.physics_steps//4,completed_physics_steps=env.physics_steps,
                          episode_resets=env.reset_count,updated_at=now())
            if physics_profile=='mass-gains':report['physical_properties']=env.env.property_metadata()
            write_json(path,report)
        env.progress=physics_progress
        config=original_runner_config();write_json(directory/'runner-config.json',config)
        runner=OnPolicyRunner(env,config,log_dir=str(directory/'runner'),device='cpu')
        materialized=cpu_checkpoint(selected,directory/'checkpoint-input-cpu.pt')
        report['cpu_checkpoint_sha256']=hashlib.sha256(materialized.read_bytes()).hexdigest()
        runner.load(str(materialized),load_optimizer=True,strict=True)
        if initial_steps is not None:
            if random_clock:raise ValueError('Explicit initial steps require disabling random initial episode clock')
            env.episode_length_buf=torch.tensor([initial_steps])
        before={key:value.detach().clone() for key,value in runner.alg.policy.state_dict().items()}
        if capture_learner:
            from .decplm_learner_capture import LearnerCapture
            capture=LearnerCapture(runner.alg,directory/'learner-capture')
        # The default path observes the unchanged original optimizer. The native
        # path below adapts only update(), retaining original runner/storage/GAE.
        optimizer_step=runner.alg.optimizer.step;updates=0
        def observed_step(*args,**kwargs):
            nonlocal updates
            recorded=capture.before_step() if capture is not None else None
            result=optimizer_step(*args,**kwargs);updates+=1
            if capture is not None:capture.after_step(recorded)
            report.update(optimizer_updates=updates,completed_policy_steps=env.physics_steps//4,
                          completed_physics_steps=env.physics_steps,updated_at=now())
            write_json(path,report);return result
        runner.alg.optimizer.step=observed_step
        if learner_backend=='native-ttnn':
            from .decplm_native_learner import NativePPOEngine,PPOUpdateLoop
            native_engine=NativePPOEngine(runner.alg,env.env.world,Path(native_learner_capture),
                                          directory/'native-learner-updates')
            def native_progress():
                nonlocal updates
                updates+=1
                report.update(optimizer_updates=updates,native_learner_runtime=native_engine.metadata(),
                              completed_policy_steps=env.physics_steps//4,completed_physics_steps=env.physics_steps,
                              updated_at=now())
                write_json(path,report)
            runner.alg.update=PPOUpdateLoop(runner.alg,native_engine,native_progress).update
        report.update(state='running',runner_class=type(runner).__module__+'.'+type(runner).__name__,
                      physics_configuration=dict(env.env.physics_config),updated_at=now())
        if env.env.world.coupled_solver is not None:
            report['physics_configuration'].update(implicit_endpoint_motor_force_bounded=True,
                source_arm_velocity_limit_enforced=True,
                coupled_implicit_drives=env.env.world.coupled_solver.metadata())
        write_json(path,report)
        runner.learn(num_learning_iterations=iterations,init_at_random_ep_len=random_clock)
        after=runner.alg.policy.state_dict()
        changes={key:float((after[key]-before[key]).abs().max()) for key in before}
        if not all(torch.isfinite(value).all() for value in after.values()):raise FloatingPointError('Non-finite learned policy')
        if updates!=iterations*5*4:raise AssertionError('Original PPO update count differs from 5 epochs x 4 minibatches')
        if not any(changes.values()):raise AssertionError('Original PPO did not change policy parameters')
        if sources(learner_backend,physics_profile)!=report['source_hashes']:raise RuntimeError('Training source contract changed during execution')
        report.update(state='finished',training_execution_verified=True,optimizer_updates=updates,
                      parameter_max_changes=changes,completed_policy_steps=env.physics_steps//4,
                      completed_physics_steps=env.physics_steps,episode_resets=env.reset_count,
                      runtime=env.env.world.runtime_metadata(),
                      learned_checkpoint=str(directory/'runner/model_latest.pt'))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}')
        if hasattr(error,'groups'):report['required_collision_groups']=error.groups
        if env is not None and env.env.world is not None:
            try:
                geometry=env.env.world.read(('qpos','qvel','ctrl','geom_xpos','geom_xmat'))
                geometry.update(upper_actions=env.env.upper_actions.copy(),lower_actions=env.env.lower_actions.copy())
                np.savez(directory/'error-state.npz',**geometry)
                report['failed_physics_step']=env.env.world.steps+1
            except Exception as diagnostic:report['diagnostic_error']=str(diagnostic)
        traceback.print_exc();raise
    finally:
        report.update(updated_at=now(),wall_seconds=time.perf_counter()-started)
        if env is not None:
            report.update(completed_policy_steps=env.physics_steps//4,completed_physics_steps=env.physics_steps,
                          episode_resets=env.reset_count,
                          last_world_physics_steps=env.env.world.steps if env.env.world is not None else None)
            if physics_profile=='mass-gains' and env.env.world is not None:
                report['physical_properties']=env.env.property_metadata()
                write_json(directory/'physical-properties.json',report['physical_properties'])
                np.savez(directory/'physical-property-inputs.npz',**env.env.world.parameter_host,
                    leg_stiffness=env.env.world.leg_stiffness_host,leg_damping=env.env.world.leg_damping_host)
            if env.env.world is not None and env.env.world.coupled_solver is not None:
                report['coupled_drive_runtime']=env.env.world.coupled_solver.metadata()
        if capture is not None:capture.finish(report['training_execution_verified'])
        if native_engine is not None:
            report['native_learner_runtime']=native_engine.metadata();native_engine.close()
        write_json(path,report)
        if env is not None:env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True);parser.add_argument('--iterations',type=int,default=1)
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--checkpoint')
    parser.add_argument('--nominal-init',action='store_true',help='Explicit nominal reset/noise diagnostic; not the original training distribution')
    parser.add_argument('--no-random-episode-clock',action='store_true')
    parser.add_argument('--initial-episode-steps',type=int,help='Explicit counter-only reset-path diagnostic; physical state is not scripted')
    parser.add_argument('--capture-learner-batches',action='store_true',help='Record actual original PPO gradient/Adam cases for NPU learner validation')
    parser.add_argument('--learner-backend',choices=['torch-cpu','native-ttnn'],default='torch-cpu')
    parser.add_argument('--native-learner-capture',type=Path,help='Completed actual native-physics original-training capture with native gradient/Adam gates')
    parser.add_argument('--physics-profile',choices=['nominal','mass-gains'],default='nominal',
        help='Mass/gains uses the gated mutable full scene; materials/interval events remain absent')
    args=parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.id) or args.iterations<1:parser.error('Invalid training run')
    run(args.id,args.iterations,args.seed,args.nominal_init,not args.no_random_episode_clock,args.checkpoint,args.initial_episode_steps,
        args.capture_learner_batches,args.learner_backend,args.native_learner_capture,args.physics_profile)
