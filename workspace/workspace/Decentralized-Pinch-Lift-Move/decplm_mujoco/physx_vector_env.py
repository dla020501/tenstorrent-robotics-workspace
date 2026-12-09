"""독립 CPU PhysX 환경을 병렬 실행하고 보행 정책 요청만 부모의 CPU/NPU에서 묶는다.

각 worker는 전용 엔진 인스턴스를 유지한다. 상태/보상/reset은 worker에서 처리하며
신경망은 부모에서만 실행하므로 worker가 NPU를 따로 열지 않는다.
"""
import contextlib
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback
import numpy as np
from .paths import ROOT
from .report import atomic_json


def _worker(connection,config,directory):
    os.environ['OMP_NUM_THREADS']='1'
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);env=None
    with (directory/'process.log').open('a',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        try:
            from .physx_training_env import PhysXTrainingEnv
            from .constellation import extra_rewards
            from .env import CONTROL_DT
            profile=config.pop('reward_profile');env=PhysXTrainingEnv(**config)
            atomic_json(directory/'randomization.json',env.randomization.audit)
            def state(actor,critic):
                return {'actor':actor[0],'critic':critic[0],'qpos':env.data[0].qpos.copy(),
                    'qvel':env.data[0].qvel.copy(),'physics':env.state_summary(),
                    'physics_config':env.physics_config,'contact_forces':env.contact_forces[0].copy(),
                    'episode_steps':int(env.episode_steps[0]),
                    'event_clock_seconds':float(env.elapsed[0]+env.randomization.completed_seconds-env.randomization.initial_episode_offset),
                    'command_time_left':float(env.resample_time[0]-env.elapsed[0]),
                    'external_event_next_times':dict(env.randomization.next_times),
                    'external_force_event_count':len(env.randomization.audit['external_force_events'])}
            actor,critic=env.observations();connection.send(('ready',state(actor,critic)))
            while True:
                kind,payload=connection.recv()
                if kind=='close':break
                if kind=='initial_clock':
                    actor,critic=env.set_initial_episode_steps([payload])
                    result=state(actor,critic)
                    atomic_json(directory/'initial_episode_clock.json',{
                        k:result[k] for k in ['episode_steps','event_clock_seconds','command_time_left','physics_config']})
                    connection.send(('initial_clock',result));continue
                if kind=='reset':
                    actor,critic=env.reset([0]);atomic_json(directory/'reset_audits.json',env.reset_audits)
                    atomic_json(directory/'randomization.json',env.randomization.audit)
                    connection.send(('reset',state(actor,critic)));continue
                if kind!='step':raise RuntimeError(f'모르는 worker 요청: {kind}')
                def lower_policy(observations):
                    connection.send(('lower',observations[0]))
                    response,actions=connection.recv()
                    if response!='lower_result':raise RuntimeError(f'보행 추론 응답 불일치: {response}')
                    return actions
                actor,critic,reward,terminated,truncated,info=env.step(payload,lower_policy)
                if profile=='finetune_plus_configured_constellation':
                    extra=extra_rewards(env)*CONTROL_DT;reward=reward+extra.sum(-1).astype(reward.dtype)
                    info['reward_terms'].update(constellation_contact=float(extra[...,0].mean()),
                        constellation_base_velocity=float(extra[...,1].mean()))
                result=state(actor,critic);result.update(reward=reward[0],terminated=bool(terminated[0]),
                    truncated=bool(truncated[0]),reward_terms=info['reward_terms'],failure_flags=env.failure_flags,
                    agent_terminated=info['agent_terminated'][0],agent_timeouts=info['agent_timeouts'][0])
                connection.send(('step',result))
        except (EOFError,BrokenPipeError):pass
        except BaseException:
            with contextlib.suppress(BrokenPipeError,EOFError):connection.send(('error',traceback.format_exc()))
        finally:
            if env is not None:
                try:
                    atomic_json(directory/'reset_audits.json',env.reset_audits)
                    atomic_json(directory/'randomization.json',env.randomization.audit)
                finally:env.close()
            connection.close()


class PhysXVectorEnv:
    def __init__(self,num_envs=1,seed=42,training=True,low_noise=True,episode_seconds=15.,command=None,
                 reward_profile='finetune',directory=None,scene_path=None):
        if num_envs<1:raise ValueError('환경 수는 양수여야 합니다.')
        if reward_profile not in ['finetune','finetune_plus_configured_constellation']:raise ValueError(reward_profile)
        if directory is None:raise ValueError('PhysX worker 기록을 보존할 directory가 필요합니다.')
        # spawn 준비 데이터에 native SDK 경로를 포함한다. 부모의 Torch 버전/장치는 바꾸지 않는다.
        site=ROOT/f'.venv-physx/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
        if not site.is_dir():raise RuntimeError('독립 PhysX SDK 환경이 없습니다.')
        if str(site) not in sys.path:sys.path.append(str(site))
        self.num_envs=num_envs;self._children=[];self._connections=[];self._states=[None]*num_envs
        self._shadow=None;self._shadow_dirty=True;self.closed=False
        self.episode_seconds=episode_seconds;self._initial_clock_set=False
        context=mp.get_context('spawn')
        try:
            from .experiments.audit_material_contract import scene_material_contract
            if scene_path is None:
                from .physx_reference_scene import build_scene
                scene_path=Path(directory).resolve().parent/'native-scene.usdc'
                if not scene_path.exists():build_scene(scene_path,box_mass=2.,unique_materials=True)
            material=scene_material_contract(scene_path)
            if not material['passed']:raise RuntimeError('원본 multiply 재질 계약을 통과하지 못한 학습 장면입니다.')
            for e in range(num_envs):
                env_seed=int(np.random.SeedSequence([seed,6,e]).generate_state(1)[0])
                config={'seed':env_seed,'command':command,'episode_seconds':episode_seconds,
                    'randomize_resets':training,'domain_randomization':training,'low_noise':low_noise,
                    'high_noise':'released_finetune' if training else 'none','scene_path':scene_path,'reward_profile':reward_profile}
                parent,child=context.Pipe();process=context.Process(target=_worker,args=(child,config,Path(directory)/f'env-{e:04d}'))
                process.start();child.close();self._children.append(process);self._connections.append(parent)
            for e in range(num_envs):self._states[e]=self._receive(e,'ready')
            self.physics_config={'engine':'CPU PhysX worker pool','num_envs':num_envs,'physics_workers':num_envs,
                'simulation_device':'cpu','policy_inference':'부모의 선택한 CPU/NPU에서 batch 처리',
                'training_reset_implemented':True,'original_isaaclab_runtime':False,
                'full_source_environment_equivalence_verified':False,
                'scene_sha256':material['scene_sha256'],'material_contract':material,
                'workers':[s['physics_config'] for s in self._states]}
            self._refresh_arrays()
        except BaseException:
            self.close();raise

    def _receive(self,e,expected):
        connection=self._connections[e]
        if not connection.poll(60.):
            process=self._children[e]
            raise TimeoutError(f'PhysX worker {e} 응답 없음: alive={process.is_alive()}, exit={process.exitcode}')
        kind,value=connection.recv()
        if kind=='error':raise RuntimeError(f'PhysX worker {e}: {value}')
        if kind!=expected:raise RuntimeError(f'PhysX worker {e}: expected={expected}, actual={kind}')
        return value

    def _refresh_arrays(self):
        self._actor=np.stack([s['actor'] for s in self._states]);self._critic=np.stack([s['critic'] for s in self._states])
        self.contact_forces=np.stack([s['contact_forces'] for s in self._states]);self._shadow_dirty=True

    def observations(self):return self._actor.copy(),self._critic.copy()

    def set_initial_episode_steps(self,steps):
        from .episode_contract import validate_initial_steps
        from .env import CONTROL_DT
        values=validate_initial_steps(steps,self.num_envs,self.episode_seconds,CONTROL_DT)
        if self._initial_clock_set or any(s['episode_steps'] for s in self._states):
            raise RuntimeError('초기 episode 길이는 학습 시작 전에 한 번만 설정합니다.')
        for e,value in enumerate(values):self._connections[e].send(('initial_clock',int(value)))
        for e in range(self.num_envs):self._states[e]=self._receive(e,'initial_clock')
        self._initial_clock_set=True
        self.physics_config.update(initial_episode_steps=values.tolist(),initial_clock_advances_physics=False,
            workers=[s['physics_config'] for s in self._states])
        self._refresh_arrays();return self.observations()

    def reset(self,indices=None):
        ids=list(range(self.num_envs)) if indices is None else list(indices)
        if len(set(ids))!=len(ids) or any(e<0 or e>=self.num_envs for e in ids):raise ValueError('잘못된 reset 환경 번호')
        for e in ids:self._connections[e].send(('reset',None))
        for e in ids:self._states[e]=self._receive(e,'reset')
        self._refresh_arrays();return self.observations()

    def step(self,upper_actions,lower_policy):
        actions=np.asarray(upper_actions).reshape(self.num_envs,2,9)
        if not np.isfinite(actions).all():raise FloatingPointError('비유한 상위 정책 출력')
        for e,connection in enumerate(self._connections):connection.send(('step',actions[e]))
        lower_observations=np.stack([self._receive(e,'lower') for e in range(self.num_envs)])
        lower_actions=np.asarray(lower_policy(lower_observations)).reshape(self.num_envs,2,12)
        if not np.isfinite(lower_actions).all():raise FloatingPointError('비유한 보행 정책 출력')
        for e,connection in enumerate(self._connections):connection.send(('lower_result',lower_actions[e]))
        for e in range(self.num_envs):self._states[e]=self._receive(e,'step')
        self._refresh_arrays()
        terms={name:float(np.mean([s['reward_terms'][name] for s in self._states])) for name in self._states[0]['reward_terms']}
        return (*self.observations(),np.stack([s['reward'] for s in self._states]),
            np.array([s['terminated'] for s in self._states]),np.array([s['truncated'] for s in self._states]),
            {'reward_terms':terms,'physics':self.state_summary(),'failure_flags':[s['failure_flags'] for s in self._states],
             'agent_terminated':np.stack([s['agent_terminated'] for s in self._states]),
             'agent_timeouts':np.stack([s['agent_timeouts'] for s in self._states])})

    def state_summary(self):
        states=[s['physics'] for s in self._states]
        return {'simulation_seconds':float(np.mean([s['simulation_seconds'] for s in states])),
            'box_bottom_height':float(np.mean([s['box_bottom_height'] for s in states])),
            'box_xy':np.mean([s['box_xy'] for s in states],axis=0).tolist(),
            'base_heights':np.mean([s['base_heights'] for s in states],axis=0).tolist(),
            'pad_box_force_newtons':self.contact_forces.mean(axis=0).tolist(),'finite':all(s['finite'] for s in states)}

    def _sync_shadow(self):
        if self._shadow is None:
            from .env import MuJoCoVectorEnv
            self._shadow=MuJoCoVectorEnv(self.num_envs,low_noise=False)
        if self._shadow_dirty:
            import mujoco
            for e,s in enumerate(self._states):
                self._shadow.data[e].qpos[:]=s['qpos'];self._shadow.data[e].qvel[:]=s['qvel']
                mujoco.mj_forward(self._shadow.model,self._shadow.data[e])
            self._shadow_dirty=False

    @property
    def data(self):self._sync_shadow();return self._shadow.data
    @property
    def box_id(self):self._sync_shadow();return self._shadow.box_id
    def render(self,index=0):self._sync_shadow();return self._shadow.render(index)

    def close(self):
        if self.closed:return
        self.closed=True
        for connection in self._connections:
            with contextlib.suppress(BrokenPipeError,EOFError,OSError):connection.send(('close',None))
        for process in self._children:
            process.join(timeout=2.)
            if process.is_alive():process.terminate();process.join(timeout=2.)
            if process.is_alive():process.kill();process.join(timeout=1.)
        for connection in self._connections:connection.close()
        if self._shadow is not None:self._shadow.close()
