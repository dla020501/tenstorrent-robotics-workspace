"""Original two-agent task adapter with mutable startup mass and reset gains.

Uses the original task's authored ranges. Material randomization and interval
wrenches are still absent, so this is explicitly partial physical randomization.
The published nominal adapter and its historical checkpoint identity are intact.
"""
import numpy as np

from .decplm_rsl import TrainingNpuEnv,source_reset_without_forward
from .decplm_env import MuJoCoVectorEnv
from .decplm_parameter_world import ParameterizedNpuWorld,digest
from .storage import DATA,read_json


def checked_connected():
    directory=DATA/'decplm/parameterized-connected'
    native=read_json(directory/'native.json',{})
    validation=read_json(directory/'validation.json',{})
    from pathlib import Path
    if not (validation.get('passed') and validation.get('independent_mutable_runtime_verified')
            and validation.get('native_report_sha256')==digest(directory/'native.json')
            and native.get('state')=='native_recorded' and len(native.get('steps',[]))>=8
            and native.get('adapter_sha256')==digest(Path(__file__).with_name('decplm_parameter_world.py'))
            and native.get('source_sha256')==digest(Path(__file__).with_name('decplm_parameter_connected.py'))):
        raise ValueError('Mutable task execution requires current independently checked connected native physics')
    return validation


class ParameterizedTrainingNpuEnv(TrainingNpuEnv):
    def __init__(self,num_envs=1,**kwargs):
        checked_connected()
        if num_envs!=1:raise ValueError('Full mutable contact/drive world currently supports one scene')
        if not kwargs.get('self_collisions',True) or kwargs.get('body_friction',.5)!=.5:
            raise ValueError('Mutable mass/gain execution still uses the source_nominal material profile')
        import mujoco
        from .decplm_parameter_core import body_patterns
        self.world=None
        self.property_rng=np.random.default_rng(np.random.SeedSequence([kwargs.get('seed',42),1701]))
        self.reset_gain_events=0
        MuJoCoVectorEnv.__init__(self,num_envs=1,**kwargs)
        initial={name:getattr(self.data[0],name).copy() for name in ('qpos','qvel','ctrl')}
        self.model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
        patterns=body_patterns()
        bodies=[i for i in range(self.model.nbody) if any(pattern.fullmatch(
            (mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,i) or '').split('/')[-1]) for pattern in patterns)]
        if not bodies:raise ValueError('Original randomized body selection changed')
        scales=self.property_rng.uniform(.75,1.25,len(bodies))
        self.model.body_mass[bodies]*=scales;self.model.body_inertia[bodies]*=scales[:,None]
        payload=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'payload')
        payload_mass=float(self.property_rng.uniform(.1,2.))
        self.model.body_inertia[payload]*=payload_mass/self.model.body_mass[payload]
        self.model.body_mass[payload]=payload_mass
        self.arm_actuators=np.asarray(read_json(DATA/'decplm/parameterized-core/reference.json')['selection']['arm_actuator_ids'])
        self.nominal_arm_stiffness=self.model.actuator_gainprm[self.arm_actuators,0].copy()
        self.nominal_arm_damping=-self.model.actuator_biasprm[self.arm_actuators,2].copy()
        arm_kp,arm_kd,leg_kp,leg_kd=self.sample_gains()
        self.mirror_gains(arm_kp,arm_kd)
        # Asset properties are finalized once, before native execution. Runtime
        # reset, FK, contacts, forces and integration never use CPU forward/step.
        mujoco.mj_setConst(self.model,mujoco.MjData(self.model))
        self.data=[mujoco.MjData(self.model)]
        for name,value in initial.items():getattr(self.data[0],name)[:]=value
        self.world=ParameterizedNpuWorld(self.model,leg_kp,leg_kd)
        try:
            self.world.reset(**initial)
            with np.load(DATA/'decplm/runtime/initial.npz') as source:
                self.contact_geom=source[str(self.world.names['contact.geom'])].copy()
            self.contact_body=self.model.geom_bodyid[self.contact_geom]
            self.body_names=[mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,i) or '' for i in range(self.model.nbody)]
            self.contact_limit_rows=self.world.schema['shapes'][str(self.world.names['efc_force'])][0]-len(self.contact_geom)*3
            self.startup_properties={'body_ids':bodies,'mass_scales':scales.tolist(),'payload_mass_kg':payload_mass,
                'mode':'startup','rng_bitwise_isaac_equivalence':False}
            self._sync_state()
            self.physics_config.update(physics_backend='native-ttnn',physics_device=0,physics_cpu_fallback=False,
                self_collisions=True,nominal_body_friction=.5,rendering='CPU rasterizer',
                observation_processing='CPU coordinate transforms of NPU state',
                physical_randomization='startup mass/inertia and reset motor gains; materials/interval forces absent',
                original_domain_randomization_verified=False)
        except BaseException:
            self.close();raise

    def sample_gains(self):
        return (self.nominal_arm_stiffness*self.property_rng.uniform(.75,1.25,12),
                self.nominal_arm_damping*self.property_rng.uniform(.75,1.25,12),
                25.*self.property_rng.uniform(.75,1.25,(2,12)),
                .5*self.property_rng.uniform(.75,1.25,(2,12)))

    def mirror_gains(self,stiffness,damping):
        self.model.actuator_gainprm[self.arm_actuators,0]=stiffness
        self.model.actuator_biasprm[self.arm_actuators,1]=-stiffness
        self.model.actuator_biasprm[self.arm_actuators,2]=-damping

    def reset(self,indices=None):
        if getattr(self,'world',None) is None:return super().reset(indices)
        if indices is not None and not len(indices):return self.observations()
        source_reset_without_forward()(self,indices)
        gains=self.sample_gains()
        self.world.set_gains(*gains);self.mirror_gains(*gains[:2])
        data=self.data[0];self.world.reset(data.qpos.copy(),data.qvel.copy(),data.ctrl.copy())
        self.reset_gain_events+=1
        self._sync_state()
        return self.observations()

    def property_metadata(self):
        return {'startup':self.startup_properties,'reset_gain_events':self.reset_gain_events,
            'property_rng_state':self.property_rng.bit_generator.state,
            'runtime':self.world.runtime_metadata()['mutable_physics'],
            'full_original_domain_randomization_verified':False}
