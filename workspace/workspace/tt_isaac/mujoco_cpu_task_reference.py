"""Independent original-policy CPU trajectory; never drives the live NPU world.

Same adapted model, FP32 policy/controller interfaces, seed, command protocol,
filtered body-pair force vectors and synchronized observation frames. CPU owns
its complete FP64 physical trajectory. This is behavioral reference evidence,
not a CPU fallback, NPU success, or physics-only performance measurement.
"""
import os
from pathlib import Path
import sys
import time
import numpy as np

from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .decplm_task_metrics import box_metrics,SUCCESS_CONTRACT


def directory():return DATA/'decplm/mujoco-adaptive/cpu-task-reference-v1'


def pair_force_vectors(body_pairs,frames,forces):
    """Signed force acting on the lower body ID, summed before taking norms."""
    result={}
    for pair,frame,force in zip(body_pairs,frames,forces,strict=True):
        first,second=map(int,pair);key=tuple(sorted((first,second)))
        vector=np.asarray(frame).reshape(3,3).T@np.asarray(force)[:3]
        vector=vector if second==key[0] else -vector
        result[key]=result.get(key,np.zeros(3))+vector
    return result


def make_env():
    import mujoco
    from .decplm_env import MuJoCoVectorEnv
    from .decplm_control import functions
    from .decplm_env import quat_matrix
    class ReferenceEnv(MuJoCoVectorEnv):
        def __init__(self):
            super().__init__(num_envs=1,seed=42,training=False,low_noise=False,command=(0,0,0,.2))
            original=self.model;initial={n:getattr(self.data[0],n).astype('float32') for n in ('qpos','qvel','ctrl')}
            model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
            if (model.nbody,model.ngeom,model.nv,model.nq,model.nu)!=(54,118,54,57,36):raise ValueError('Complete original scene required')
            for kind,count in ((mujoco.mjtObj.mjOBJ_BODY,model.nbody),(mujoco.mjtObj.mjOBJ_JOINT,model.njnt),(mujoco.mjtObj.mjOBJ_ACTUATOR,model.nu)):
                if [mujoco.mj_id2name(original,kind,i) for i in range(count)]!=[mujoco.mj_id2name(model,kind,i) for i in range(count)]:
                    raise ValueError('Original observation/controller addresses changed')
            self.model=model;self.data=[mujoco.MjData(model)]
            for n,v in initial.items():getattr(self.data[0],n)[:]=v
            mujoco.mj_forward(model,self.data[0]);self.initial=initial
            self.references={part:functions(part)[1] for part in ('high','low','controller')}
            self.body_names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or '' for i in range(model.nbody)]
            self.last_policy={};self.physics_steps=0

        def contacts(self):
            data=self.data[0];pairs=[];frames=[];forces=[]
            for i in range(data.ncon):
                c=data.contact[i];force=np.zeros(6);mujoco.mj_contactForce(self.model,data,i,force)
                pairs.append(self.model.geom_bodyid[c.geom]);frames.append(c.frame.copy());forces.append(force)
            sums=pair_force_vectors(pairs,frames,forces);pad_forces=np.zeros(2);self_contact=np.zeros(2,dtype=bool)
            sensors={'ContactPad','Link4','Link5'};targets={'base','Head_upper','Head_lower','RR_thigh','RL_thigh','FR_thigh','FL_thigh'}
            for agent,pad in enumerate(self.pad_ids):
                pad_forces[agent]=np.linalg.norm(sums.get(tuple(sorted((pad,self.box_id))),np.zeros(3)))
                prefix=f'robot{agent}/'
                for (first,second),vector in sums.items():
                    a,b=self.body_names[first],self.body_names[second]
                    if a.startswith(prefix) and b.startswith(prefix):
                        a,b=a[len(prefix):],b[len(prefix):]
                        if ((a in sensors and b in targets) or (b in sensors and a in targets)) and np.linalg.norm(vector)>=.1:
                            self_contact[agent]=True
            self.contact_history[0].append(pad_forces);self.self_collision_history[0].append(self_contact);self.contact_forces[0]=pad_forces

        def policy_step(self):
            actor,_=self.observations();high=self.references['high'](actor.reshape(2,52)).astype('float32')
            self.previous_upper[:]=self.upper_actions;self.upper_actions[:]=high.reshape(1,2,9)
            processed=np.clip(high.reshape(1,2,9)[:,:,:3],-.5,.5);processed[np.abs(processed)<.1]=0
            low_input=self.lower_observations(processed).reshape(2,45);low=self.references['low'](low_input).astype('float32')
            self.lower_actions[:]=low.reshape(1,2,12);data=self.data[0]
            for _ in range(4):
                data.ctrl[:]=self.references['controller'](data.qpos.astype('float32'),data.qvel.astype('float32'),high,low)
                mujoco.mj_step(self.model,data);self.physics_steps+=1;self.contacts()
            # Same stage boundary as the NPU synchronize_observations method.
            mujoco.mj_kinematics(self.model,data);mujoco.mj_comPos(self.model,data)
            mujoco.mj_transmission(self.model,data);mujoco.mj_fwdVelocity(self.model,data)
            self.episode_steps+=1;self.elapsed=self.episode_steps*.02
            reward,_=self.rewards(processed);terminated=False
            for body in self.base_ids:
                rotation=quat_matrix(data.xquat[body]);roll=np.arctan2(rotation[2,1],rotation[2,2]);pitch=np.arcsin(np.clip(-rotation[2,0],-1,1))
                terminated|=abs(roll)>np.pi/4 or abs(pitch)>np.pi/4
            terminated|=any(np.any(x) for x in self.self_collision_history[0])
            if self.elapsed[0]>=self.resample_time[0]:self._sample_command(0)
            if not all(np.isfinite(v).all() for v in (data.qpos,data.qvel,data.qacc,high,low)):raise FloatingPointError('Nonfinite independent CPU state')
            self.last_policy=dict(upper_input=actor.reshape(2,52).copy(),lower_input=low_input.copy(),upper_output=high.copy(),lower_output=low.copy())
            return reward,bool(terminated)
    return ReferenceEnv()


def sources():
    paths=[Path(__file__),ROOT/'tt_isaac/decplm_env.py',ROOT/'tt_isaac/decplm_control.py',ROOT/'tt_isaac/decplm_task_metrics.py',
        *[ROOT/'Decentralized-Pinch-Lift-Move/decplm_mujoco'/n for n in ('env.py','math_utils.py','convert_assets.py')],
        DATA/'decplm/scene-mjx.mjb',DATA/'decplm/policy-weights.npz',ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2']
    return {str(p):digest(p) for p in paths}


def run():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent C reference required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve independent CPU task reference')
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=sources(),requested_controls=750,controls=0,
        physics_backend='independent-cpu-reference',physics_dtype='float64',policy_controller_dtype='float32',seed=42,
        success_contract=SUCCESS_CONTRACT,task_success=False,npu_task_success=False,
        scope='CPU owns an independent original-policy trajectory; no state/control from this run enters the NPU process; no NPU task or speed credit',started_at=now())
    write_json(folder/'reference.json',report);env=None;rows=[];arrays={k:[] for k in ('qpos','qvel','forces','upper_input','lower_input','upper_output','lower_output')}
    try:
        env=make_env();geom=env.model.geom('payload_box').id;data=env.data[0]
        metrics=lambda:box_metrics(data.geom_xpos[geom],data.geom_xmat[geom],env.model.geom_size[geom],data.xpos[env.box_id])
        initial=metrics();origin=np.asarray(initial['box_xy']);np.savez(folder/'initial.npz',**env.initial,
            contact_offsets=env.contact_offsets,contact_rotations=env.contact_rotations,command=env.command)
        native=DATA/'decplm/rollouts/mujoco-policy-box-8bc17d02b0524731/physics/step-00001.npz'
        with np.load(native) as a:
            for n in ('qpos','qvel'):np.testing.assert_array_equal(env.initial[n],a['before_'+n])
        report['initial_native_check']=dict(file=str(native),sha256=digest(native),matched=True)
        held=0.;maximum_held=0.;events={};success=dict(pinch_success=False,lift_success=False,move_success=False,task_success=False)
        started=time.perf_counter()
        for index in range(750):
            if env.elapsed[0]>=5:env.command[0,0]=.15
            reward,terminated=env.policy_step();m=metrics();force=env.contact_forces[0].copy();pinch=bool(np.all(force>=.1))
            held=held+.02 if pinch and m['box_bottom_height']>.08 else 0.;maximum_held=max(maximum_held,held)
            delta=np.asarray(m['box_xy'])-origin;world_command=data.xmat[env.box_id].reshape(3,3)@np.r_[env.command[0,:2],0.]
            speed=float(np.linalg.norm(world_command[:2]));projection=float(delta@world_command[:2]/speed) if speed>1e-8 else 0.
            predicates=dict(pinch_success=pinch,lift_success=held>=.5,move_success=held>=.5 and speed>1e-8 and projection>=.1)
            predicates['task_success']=predicates['lift_success'] and predicates['move_success']
            for name,value in predicates.items():
                if value and name not in events:events[name]=(index+1)*.02
                success[name]|=bool(value)
            row=dict(control=index+1,simulation_seconds=(index+1)*.02,**m,pad_box_force_newtons=force.tolist(),
                lift_hold_seconds=held,commanded_xy_projection_m=projection,terminated=terminated,reward=np.asarray(reward).tolist())
            rows.append(row)
            for n in ('qpos','qvel'):arrays[n].append(getattr(data,n).copy())
            arrays['forces'].append(force)
            for n,v in env.last_policy.items():arrays[n].append(v)
            report.update(state='running',controls=index+1,last=row,reference_task_predicates=success.copy())
            if index%50==0:write_json(folder/'reference.json',report);print('CPU_TASK_REFERENCE',index+1,row,flush=True)
            if terminated:break
        np.savez(folder/'trajectory.npz',**{n:np.asarray(v) for n,v in arrays.items()})
        write_json(folder/'trajectory.json',rows)
        report.update(state='terminated' if rows[-1]['terminated'] else 'finished',passed=True,execution_verified=True,
            physics_steps=env.physics_steps,complete_requested_controls=len(rows)==750,events_seconds=events,
            maximum_lift_hold_seconds=maximum_held,lift_retained_to_episode_end=held>=.5,
            reference_task_predicates=success,reference_task_success_verified=bool(success['task_success'] and held>=.5 and len(rows)==750),
            output_sha256=digest(folder/'trajectory.npz'),trajectory_sha256=digest(folder/'trajectory.json'),initial_sha256=digest(folder/'initial.npz'),
            behavior_reference_wall_seconds=time.perf_counter()-started)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        if env is not None:env.close()
        write_json(folder/'reference.json',{**report,'checked_at':now()})
    print('CPU_TASK_REFERENCE_DONE',report['controls'],report['reference_task_predicates'],flush=True);return report


if __name__=='__main__':run()
