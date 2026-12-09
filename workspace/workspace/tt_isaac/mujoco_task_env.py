"""Original decPLM policies/observations over the verified MuJoCo NPU world."""
from pathlib import Path
import numpy as np

from .storage import DATA,ROOT,read_json
from .decplm_parameter_world import digest
from .decplm_env import DecplmNpuEnv,MuJoCoVectorEnv
from .mujoco_ground_world import MujocoGroundWorld

PROFILE='mujoco-ground-task-v1'


def checked_ready(profile=None):
    from .mujoco_performance_status import experiments,variant
    profile=DATA if profile is None else Path(profile)
    experiment=next((e for e in experiments(profile.parent) if e['id']=='fullscene-ground-interleaved-01'),None)
    ground=variant(profile.parent,ground=True)
    if (not experiment or not experiment['source_current'] or not experiment['cpu_measurement_verified']
            or not any(m['method']=='ground' and m['measurement_verified'] for m in experiment['methods'])
            or not ground or not ground['native_numeric_verified']):
        raise ValueError('Original-policy adapter requires current complete interleaved/continuous native MuJoCo proof')
    root=profile/'decplm'
    for part in ('high','low','controller'):
        if not read_json(root/f'component-{part}-control-metal.json',{}).get('passed'):
            raise ValueError('Original native policy/controller proof missing: '+part)
    return experiment


class RecordedGroundWorld(MujocoGroundWorld):
    def __init__(self,directory):
        self.record_directory=Path(directory)/'physics';self.record_directory.mkdir(parents=True,exist_ok=False)
        super().__init__()

    def step(self):
        before=self.read(('qpos','qvel','time'))
        info=super().step()
        after=self.read(('qpos','qvel','time','ctrl','qacc','qfrc_constraint','geom_xpos','geom_xmat'))
        flags=[self.ttnn.to_torch(x).numpy().reshape(-1).copy() for x in self.last_broadphase]
        file=self.record_directory/f'step-{self.steps:05d}.npz'
        if file.exists():raise FileExistsError('Preserve actual native physical prefix')
        np.savez(file,**{'before_'+k:v for k,v in before.items()},**{'after_'+k:v for k,v in after.items()},
            pairs=flags[0],groups=flags[1],active_groups=np.array(info['active_groups'],dtype='U32'),
            contact_storage=info['contact_storage'],newton_iterations=info['newton_iterations'])
        return {**info,'record_file':str(file.name),'record_sha256':digest(file)}


class MujocoTaskEnv(DecplmNpuEnv):
    def __init__(self,record_directory,num_envs=1,**kwargs):
        checked_ready()
        if num_envs!=1 or kwargs.get('training',False) or kwargs.get('low_noise',False):
            raise ValueError('Current original-policy integration uses one deterministic evaluation scene')
        if not kwargs.get('self_collisions',True) or kwargs.get('body_friction',.5)!=.5:
            raise ValueError('Use the verified original nominal physical model')
        self.record_directory=Path(record_directory);self.world=None;self.last_lower_input=None
        # Reuse original asset/reset/observation setup; avoid the older base
        # adapter's hardcoded world constructor. All later methods are inherited.
        MuJoCoVectorEnv.__init__(self,num_envs=1,**kwargs)
        import mujoco
        initial={k:getattr(self.data[0],k).copy() for k in ('qpos','qvel','ctrl')}
        self.model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
        self.data=[mujoco.MjData(self.model)]
        for k,v in initial.items():getattr(self.data[0],k)[:]=v
        mujoco.mj_forward(self.model,self.data[0])  # Initial setup only.
        self.world=RecordedGroundWorld(self.record_directory)
        try:
            self.world.reset(**initial)
            source=np.load(DATA/'decplm/runtime/initial.npz')
            self.contact_geom=source[str(self.world.names['contact.geom'])]
            self.contact_body=self.model.geom_bodyid[self.contact_geom]
            self.body_names=[mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,i) or '' for i in range(self.model.nbody)]
            self.contact_limit_rows=self.world.schema['shapes'][str(self.world.names['efc_force'])][0]-len(self.contact_geom)*3
            self._sync_state()
            self.physics_config.update(physics_backend='native-ttnn',physics_device=0,physics_cpu_fallback=False,
                engine=PROFILE,self_collisions=True,nominal_body_friction=.5,contact_equivalence_verified=False,
                rendering='CPU rasterizer',observation_processing='CPU transforms of native state',
                checkpoint_resume_supported=False,batched_physics_supported=False)
        except BaseException:
            self.close();raise

    def lower_observations(self,processed_velocity):
        values=super().lower_observations(processed_velocity)
        self.last_lower_input=values.copy()
        return values

    def policy_step(self):
        actor,_=self.observations()
        high=self.world.policy('high',actor.reshape(2,52))
        result=self.step(high)  # Original DecplmNpuEnv.step, unchanged.
        control=int(self.episode_steps[0]);file=self.record_directory/f'policy-{control:05d}.npz'
        if file.exists():raise FileExistsError('Preserve actual original-policy inputs/outputs')
        np.savez(file,upper_input=actor.reshape(2,52),lower_input=self.last_lower_input.reshape(2,45),
            upper_output=self.upper_actions.reshape(2,9),lower_output=self.lower_actions.reshape(2,12),
            qpos=self.data[0].qpos,qvel=self.data[0].qvel,
            step_files=np.array([r['record_file'] for r in result[-1]['npu_steps']]),
            step_sha256=np.array([r['record_sha256'] for r in result[-1]['npu_steps']]))
        return result
