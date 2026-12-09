"""원본 범위의 startup/reset을 독립 CPU PhysX에 적용하는 단일 학습 환경.

원본 Isaac Lab 런타임과 전체 보상 동등성을 뜻하지 않는다. NumPy 난수열은 원본
torch 난수열과 다르다. 실행 중인 평가용 PhysXReferenceEnv는 수정하지 않는다.
"""
import numpy as np
from .env import MuJoCoVectorEnv,CONTROL_DT
from .convert_assets import LEG_JOINT_NAMES,ARM_JOINT_NAMES
from .evaluation_protocol import ActorObservation
from .physx_reward_env import PhysXRewardEnv


class EpisodeClockEvents:
    """episode 시간이 0으로 돌아가도 함수형 interval event의 남은 시간을 보존한다."""
    def __init__(self,events):self.events=events;self.completed_seconds=0.;self.initial_episode_offset=0.
    def __getattr__(self,name):return getattr(self.events,name)
    def update_events(self,seconds):return self.events.update_events(seconds+self.completed_seconds-self.initial_episode_offset)


class PhysXTrainingEnv(PhysXRewardEnv):
    def __init__(self,seed=42,command=None,episode_seconds=15.,randomize_resets=True,
                 domain_randomization=True,low_noise=True,high_noise='released_finetune',scene_path=None):
        self._training_ready=False;self._preparing_reset=False
        self.randomize_resets=randomize_resets;self.reset_audits=[];self._episode_index=-1
        self._training_seed=seed;self._noise_profile=high_noise
        super().__init__(seed=seed,command=(0,0,0,.2) if command is None else command,
            low_noise=low_noise,scene_path=scene_path,high_noise=high_noise,
            domain_randomization=domain_randomization,initial_jitter=False,monitor_collisions=True)
        self.fixed_command=None if command is None else np.asarray(command,dtype=float)
        self.episode_seconds=episode_seconds;self.randomization=EpisodeClockEvents(self.randomization)
        if domain_randomization:
            # box 질량은 원본에서 startup에 한 번만 뽑고, 관성도 같은 비율로 바뀐다.
            old_mass=self._read(self.Kind.RIGID_BODY,'mass');old_inertia=self._read(self.Kind.RIGID_BODY,'inertia')
            mass=float(self.randomization.rng.uniform(.1,2.));ratio=mass/float(old_mass['/World/Payload'])
            self.randomization._set_checked(self.Kind.RIGID_BODY,'mass',{'/World/Payload':mass})
            self.randomization._set_checked(self.Kind.RIGID_BODY,'inertia',{'/World/Payload':np.asarray(old_inertia['/World/Payload'])*ratio})
        self.physics_config.update(training_reset_implemented=True,randomized_reset=randomize_resets,
            domain_randomization=domain_randomization,episode_seconds=episode_seconds,
            payload_startup_mass_kg=float(self._read(self.Kind.RIGID_BODY,'mass')['/World/Payload']),
            interval_clock='function event timer를 episode 간 보존; 외력 버퍼는 reset 시 지움',
            full_source_environment_equivalence_verified=False)
        self._training_ready=True;self.reset()

    def observations(self):
        # 원본 actor 노이즈는 ActorObservation 한 곳에서만 적용한다.
        # MuJoCo의 reset sampler를 재사용할 때도 이중 잡음은 만들지 않는다.
        was_training=self.training;self.training=False
        try:return super().observations()
        finally:self.training=was_training

    def set_initial_episode_steps(self,steps):
        from .episode_contract import validate_initial_steps
        values=validate_initial_steps(steps,1,self.episode_seconds,CONTROL_DT)
        if getattr(self,'_initial_clock_set',False) or np.any(self.episode_steps) or self._episode_index!=0:
            raise RuntimeError('초기 episode 길이는 최초 학습 시작 전에 한 번만 설정합니다.')
        # 함수형 외력 timer는 실제 물리 시간으로 계속 흐른다. counter만 건너뛴다.
        self.randomization.initial_episode_offset=float(values[0]*CONTROL_DT)
        self.actor_observation.last_key=None
        return MuJoCoVectorEnv.set_initial_episode_steps(self,values)

    def reset(self,indices=None):
        if not self._training_ready:return super().reset(indices)
        if indices is not None:
            ids=list(indices)
            if not ids:return self.observations()
            if ids!=[0]:raise ValueError('이 PhysX 인스턴스는 환경 0 하나만 포함합니다.')
        self.randomization.completed_seconds+=float(self.elapsed[0])
        self._episode_index+=1;self._preparing_reset=True;self.actor_observation=None
        self.training=self.randomize_resets
        try:MuJoCoVectorEnv.reset(self,[0])
        finally:self.training=False;self._preparing_reset=False
        d=self.data[0];checks=[]
        def checked(kind,attribute,values):
            self.randomization._set_checked(kind,attribute,values)
            checks.append(self.randomization.audit['property_checks'][-1])
        roots=self._read(self.Kind.ARTICULATION,'rootPosition')
        positions={};orientations={}
        for path in roots:
            a=int(path.split('/')[2].split('_')[-1]);adr=self.base_qadr[a]
            positions[path]=d.qpos[adr:adr+3].copy();orientations[path]=d.qpos[adr+3:adr+7][[1,2,3,0]].copy()
        checked(self.Kind.ARTICULATION,'rootPosition',positions)
        checked(self.Kind.ARTICULATION,'rootOrientation',orientations)
        for attribute in ['rootLinearVelocity','rootAngularVelocity']:
            checked(self.Kind.ARTICULATION,attribute,{p:np.zeros(3) for p in roots})
        q={}
        for path in self._read(self.Kind.ARTICULATION_JOINT,'jointPosition'):
            a=int(path.split('/')[2].split('_')[-1]);name=path.split('/')[-1]
            if name in LEG_JOINT_NAMES:index=self.leg_qadr[a][LEG_JOINT_NAMES.index(name)]
            elif name in ARM_JOINT_NAMES:index=self.arm_qadr[a][ARM_JOINT_NAMES.index(name)]
            else:raise RuntimeError(f'모르는 native 관절: {path}')
            q[path]=[np.degrees(d.qpos[index])]
        checked(self.Kind.ARTICULATION_JOINT,'jointPosition',q)
        zero={p:[0.] for p in q}
        for attribute in ['jointVelocity','jointVelocityTarget','jointActuationForce']:
            checked(self.Kind.ARTICULATION_JOINT,attribute,zero)
        checked(self.Kind.ARTICULATION_JOINT,'jointPositionTarget',q)
        checked(self.Kind.RIGID_BODY,'position',{'/World/Payload':np.zeros(3)})
        checked(self.Kind.RIGID_BODY,'orientation',{'/World/Payload':[0.,0.,0.,1.]})
        for attribute in ['linearVelocity','angularVelocity']:
            checked(self.Kind.RIGID_BODY,attribute,{'/World/Payload':np.zeros(3)})
        # 원본 reset의 외력/접촉/actuator 상태 초기화. 질량·재질은 startup 값을 유지한다.
        self.randomization.forces.clear()
        self._write_rows(self.Kind.ARTICULATION_LINK,'force',{p:np.zeros(3) for p in self.randomization.links})
        self._write_rows(self.Kind.RIGID_BODY,'force',{'/World/Payload':np.zeros(3)})
        if self.randomization.enabled:
            self.randomization.leg_kp[:]=25.;self.randomization.leg_kd[:]=.5
            self.randomization._gains()
        self._reward_gains=None;self._reward_previous_dq=None;self._reward_effort={};self.native_reward_state=None
        self.failure_flags={'fall':[False,False],'self_collision':[False,False],'collision_monitor_enabled':True}
        self._sync_state()
        # 새 episode의 잡음 상태를 별도로 만들어 step 0 cache/pose hold가 남지 않게 한다.
        observation_seed=int(np.random.SeedSequence([self._training_seed,4,self._episode_index]).generate_state(1)[0])
        self.actor_observation=ActorObservation(observation_seed,self._noise_profile,'continuous')
        self.reset_audits.append({'episode':self._episode_index,'native_property_checks':checks,
            'contact_offsets':self.contact_offsets.tolist(),'contact_quaternions_wxyz':self.contact_rotations.tolist(),
            'sampled_command':self.command[0].tolist(),'observation_seed':observation_seed,
            'continuous_event_clock_seconds':self.randomization.completed_seconds-self.randomization.initial_episode_offset,
            'startup_mass_kg':self.physics_config['payload_startup_mass_kg'],
            'full_source_environment_equivalence_verified':False})
        return self.observations()

    def step(self,upper_actions,lower_policy):
        actor,critic,reward,terminated,truncated,info=super().step(upper_actions,lower_policy)
        # 원본 reward 뒤 command manager 갱신 순서와 맞춰 새 명령으로 다음 관측을 만든다.
        if self.elapsed[0]>=self.resample_time[0]:
            self._sample_command(0);actor,critic=self.observations()
        return actor,critic,reward,terminated,truncated,info
