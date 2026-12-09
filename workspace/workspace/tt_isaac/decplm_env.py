"""Original decPLM observation/reward contract with real NPU physics/policies.

CPU MuJoCo is used for initial asset/reset setup, observation coordinate transforms
and rasterization. Runtime stepping, contact forces, PD/motor controls and both
checkpoint MLPs use the shared NPU world; no CPU physics fallback exists.
"""
import sys
import numpy as np
from .storage import DATA,ROOT

sys.path.insert(0,str(ROOT/'Decentralized-Pinch-Lift-Move'))
from decplm_mujoco.env import MuJoCoVectorEnv,CONTROL_DT
from decplm_mujoco.math_utils import quat_matrix


class DecplmNpuEnv(MuJoCoVectorEnv):
    def __init__(self,num_envs=1,**kwargs):
        if num_envs!=1:raise ValueError('This compiled world is one environment with the original two robots')
        if not kwargs.get('self_collisions',True) or kwargs.get('body_friction',.5)!=.5:
            raise ValueError('Use the compiled source_nominal self-collision/material profile')
        self.world=None
        super().__init__(num_envs=1,**kwargs)
        import mujoco
        original=self.data[0]
        initial={name:getattr(original,name).copy() for name in ('qpos','qvel','ctrl')}
        self.model=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
        self.data=[mujoco.MjData(self.model)]
        for name,value in initial.items():getattr(self.data[0],name)[:]=value
        # Initial condition only; all later state refreshes consume NPU arrays.
        mujoco.mj_forward(self.model,self.data[0])
        from .decplm_world import NpuWorld
        self.world=NpuWorld()
        self.world.reset(**initial)
        source=np.load(DATA/'decplm'/'runtime'/'initial.npz')
        self.contact_geom=source[str(self.world.names['contact.geom'])]
        self.contact_body=self.model.geom_bodyid[self.contact_geom]
        self.body_names=[mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,i) or '' for i in range(self.model.nbody)]
        self.contact_limit_rows=self.world.schema['shapes'][str(self.world.names['efc_force'])][0]-len(self.contact_geom)*3
        self._sync_state()
        self.physics_config.update(physics_backend='native-ttnn',physics_device=0,physics_cpu_fallback=False,
                                   self_collisions=True,nominal_body_friction=.5,
                                   contact_equivalence_verified=False,rendering='CPU rasterizer',
                                   observation_processing='CPU coordinate transforms of NPU state')

    def reset(self,indices=None):
        result=super().reset(indices)
        if self.world is not None:
            d=self.data[0];self.world.reset(d.qpos,d.qvel,d.ctrl);self._sync_state()
            result=self.observations()
        return result

    def _sync_state(self):
        fields=('time','qpos','qvel','qacc','ctrl','xpos','xquat','xmat','xipos','ximat',
                'subtree_com','cvel','qfrc_actuator','geom_xpos','geom_xmat')
        values=self.world.read(fields);d=self.data[0]
        for name,value in values.items():
            if name=='time':d.time=float(value)
            else:
                target=getattr(d,name);target[:]=value.reshape(target.shape)

    def _contacts(self,e):
        # These are observations of already-solved NPU forces, not a host
        # contact-force computation or integration path.
        values=self.world.read(('efc_force','contact.frame'))
        force=values['efc_force'][self.contact_limit_rows:].reshape(-1,3)
        if not np.isfinite(force).all():raise FloatingPointError('Non-finite NPU contact forces')
        world_force=np.einsum('nij,ni->nj',values['contact.frame'],force)
        magnitude=np.linalg.norm(force,axis=1)
        forces=np.zeros(2);self_contact=np.zeros(2,dtype=bool)
        sensor_names={'ContactPad','Link4','Link5'}
        target_names={'base','Head_upper','Head_lower','RR_thigh','RL_thigh','FR_thigh','FL_thigh'}
        for a,pad in enumerate(self.pad_ids):
            bodies=self.contact_body
            mask=((bodies[:,0]==pad)&(bodies[:,1]==self.box_id))|((bodies[:,1]==pad)&(bodies[:,0]==self.box_id))
            # Isaac's filtered force matrix sums the force vectors for a body
            # pair before taking the norm, rather than summing point norms.
            sign=np.where(bodies[:,1]==pad,1.,-1.)
            forces[a]=np.linalg.norm((world_force[mask]*sign[mask,None]).sum(axis=0))
            active=np.flatnonzero(magnitude>=.1)
            prefix=f'robot{a}/'
            for first_id,second_id in np.unique(np.sort(bodies[active],axis=1),axis=0):
                names=[self.body_names[first_id],self.body_names[second_id]]
                if all(name.startswith(prefix) for name in names):
                    first,second=[name[len(prefix):] for name in names]
                    if (first in sensor_names and second in target_names) or (second in sensor_names and first in target_names):
                        pair=((bodies[:,0]==first_id)&(bodies[:,1]==second_id))|((bodies[:,0]==second_id)&(bodies[:,1]==first_id))
                        sign=np.where(bodies[:,1]==first_id,1.,-1.)
                        if np.linalg.norm((world_force[pair]*sign[pair,None]).sum(axis=0))>=.1:
                            self_contact[a]=True;break
        self.contact_history[e].append(forces);self.self_collision_history[e].append(self_contact)
        self.contact_forces[e]=forces

    def step(self,upper_actions,lower_policy=None):
        if lower_policy is not None:raise ValueError('The original locomotion checkpoint runs on the shared NPU; do not pass a separate backend')
        tt=self.world.ttnn
        device_actions=isinstance(upper_actions,tt.Tensor)
        high=upper_actions if device_actions else self.world.action_tensor(upper_actions)
        actions=tt.to_torch(high).numpy().reshape(1,2,9)
        if not np.isfinite(actions).all():raise FloatingPointError('Non-finite original upper policy action')
        self.previous_upper[:]=self.upper_actions;self.upper_actions[:]=actions
        processed=np.clip(actions[:,:,:3],-.5,.5);processed[np.abs(processed)<.1]=0
        low=self.world.policy('low',self.lower_observations(processed).reshape(2,45))
        self.lower_actions[:]=tt.to_torch(low).numpy().reshape(1,2,12)
        self.world.set_actions(high,low)
        physics=[]
        for _ in range(4):
            physics.append(self.world.step());self._contacts(0)
        self.world.synchronize_observations();self._sync_state()
        self.episode_steps+=1;self.elapsed=self.episode_steps*CONTROL_DT
        reward,terms=self.rewards(processed)
        terminated=np.zeros(1,dtype=bool)
        for b in self.base_ids:
            r=quat_matrix(self.data[0].xquat[b]);roll=np.arctan2(r[2,1],r[2,2]);pitch=np.arcsin(np.clip(-r[2,0],-1,1))
            terminated[0]|=abs(roll)>np.pi/4 or abs(pitch)>np.pi/4
        terminated[0]|=any(np.any(x) for x in self.self_collision_history[0])
        truncated=self.episode_steps>=round(self.episode_seconds/CONTROL_DT)
        if self.elapsed[0]>=self.resample_time[0]:self._sample_command(0)
        actor,critic=self.observations()
        return actor,critic,reward,terminated,truncated,{'reward_terms':terms,'physics':self.state_summary(),'npu_steps':physics}

    def policy_step(self):
        actor,_=self.observations()
        high=self.world.policy('high',actor.reshape(2,52))
        return self.step(high)

    def close(self):
        super().close()
        if self.world is not None:self.world.close();self.world=None
