"""Two real Go2+D1 robots, checkpoint observations and pinch/lift/move rewards.

The physics is a MuJoCo port, not a claim of PhysX trajectory equivalence.
See port_status.json for remaining domain-randomization and sensor differences.
"""
import os
os.environ.setdefault('MUJOCO_GL','egl')
from collections import deque
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .convert_assets import append_robot, HOME_JOINT_POSITIONS, LEG_JOINT_NAMES, ARM_JOINT_NAMES
from .math_utils import quat_matrix, quat_mul, quat_inv, unique_quat, yaw_quat
from .paths import OUTPUTS

DT = .005
CONTROL_DT = .02
HIGH_LEGS = [f'{leg}_{part}_joint' for part in ('calf','thigh','hip') for leg in ('FL','FR','RL','RR')]
ARM_CLIP = np.array([2.35,1.57,1.57,2.35,1.57,2.35])


def build_scene(path=None,self_collisions=True,body_friction=.5):
    root = ET.Element('mujoco',model='decPLM_two_Go2_D1')
    ET.SubElement(root,'compiler',angle='radian',autolimits='true',inertiafromgeom='false')
    ET.SubElement(root,'option',timestep=str(DT),integrator='implicitfast',solver='Newton',iterations='50',cone='elliptic',gravity='0 0 -9.81')
    ET.SubElement(root,'size',njmax='3000',nconmax='600')
    visual = ET.SubElement(root,'visual')
    ET.SubElement(visual,'global',offwidth='960',offheight='540')
    ET.SubElement(visual,'quality',shadowsize='2048')
    ET.SubElement(visual,'headlight',ambient='0.35 0.35 0.35',diffuse='0.8 0.8 0.8',specular='0.2 0.2 0.2')
    defaults = ET.SubElement(root,'default')
    ET.SubElement(defaults,'geom',friction='1 0.005 0.0001',solref='0.01 1',solimp='0.9 0.95 0.001')
    assets = ET.SubElement(root,'asset')
    ET.SubElement(assets,'texture',name='sky',type='skybox',builtin='gradient',rgb1='0.12 0.19 0.24',rgb2='0.4 0.48 0.5',width='512',height='512')
    ET.SubElement(assets,'texture',name='grid',type='2d',builtin='checker',rgb1='0.12 0.16 0.20',rgb2='0.18 0.23 0.27',width='512',height='512')
    ET.SubElement(assets,'material',name='floor',texture='grid',texrepeat='5 5',reflectance='0.03')
    world = ET.SubElement(root,'worldbody')
    ET.SubElement(world,'light',pos='0 -2 4',dir='0 0 -1',diffuse='0.8 0.8 0.8')
    ET.SubElement(world,'light',pos='2 2 3',dir='-1 -1 -1',diffuse='0.5 0.5 0.5')
    ET.SubElement(world,'geom',name='floor',type='plane',size='8 8 0.1',material='floor',contype='1',conaffinity='7')
    payload = ET.SubElement(world,'body',name='payload',pos='0 0 0')
    ET.SubElement(payload,'freejoint',name='payload_free')
    ET.SubElement(payload,'inertial',pos='0 0 .35',mass='1',diaginertia='0.0529300833333 0.0645432966667 0.0358067133333')
    ET.SubElement(payload,'geom',name='payload_box',type='box',pos='0 0 .35',size='.2667 .1905 .35',rgba='0.80 0.61 0.33 1',mass='0',contype='1',conaffinity='7',friction='1 0.005 0.0001')
    actuators = ET.SubElement(root,'actuator')
    for agent in range(2):
        affinity=7 if self_collisions else (5 if agent==0 else 3)
        append_robot(world,assets,actuators,prefix=f'robot{agent}/',pos=((-1 if agent==0 else 1)*.6667,0,.4),quat=yaw_quat(agent*np.pi),contype=(2 if agent==0 else 4),conaffinity=affinity)
    # Source pad coefficient50 needs a translation: MuJoCo combines friction by
    # max/priority, unlike PhysX's authored multiply material-combine mode.
    for body in world.iter('body'):
        if body.get('name','').startswith(('robot0/','robot1/')):
            for geom in body.findall('geom'):
                if geom.get('contype','0') != '0':
                    coefficient=50. if body.get('name','').endswith('/ContactPad') else body_friction
                    geom.set('friction',f'{coefficient} 0.005 0.0001')
                    # 지면의 계수1과 max 결합하면 로봇의 0.5가 무시된다.
                    # 로봇 재질을 우선해 nominal PhysX의 0.5×1 접촉을 맞춘다.
                    geom.set('priority','1')
    xml = ET.tostring(root,encoding='unicode')
    if path is not None:
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        Path(path).write_text(xml)
    return xml


class MuJoCoVectorEnv:
    def __init__(self,num_envs=1,seed=42,training=False,low_noise=True,episode_seconds=15.,command=None,
                 self_collisions=True,body_friction=.5):
        self.num_envs = num_envs
        self.training,self.low_noise = training,low_noise
        self.rng = np.random.default_rng(seed)
        self.physics_config={'self_collisions':self_collisions,'nominal_body_friction':body_friction,
            'pad_friction':50.,'source_arm_velocity_limit_enforced':False,
            'contact_equivalence_verified':False,
            'remaining':'팔 속도 제한·PhysX solver 차이·동적 마찰 및 pad-robot 재질 결합은 동등성 미검증'}
        self.model = mujoco.MjModel.from_xml_string(build_scene(self_collisions=self_collisions,body_friction=body_friction))
        self.data = [mujoco.MjData(self.model) for _ in range(num_envs)]
        self.episode_seconds = episode_seconds
        self.fixed_command = np.asarray(command,dtype=float) if command is not None else None
        self.elapsed = np.zeros(num_envs)
        self.episode_steps = np.zeros(num_envs,dtype=np.int64)
        self.command = np.zeros((num_envs,4))
        self.resample_time = np.zeros(num_envs)
        self.contact_offsets = np.zeros((num_envs,2,3))
        self.contact_rotations = np.zeros((num_envs,2,4))
        self.upper_actions = np.zeros((num_envs,2,9))
        self.previous_upper = np.zeros_like(self.upper_actions)
        self.lower_actions = np.zeros((num_envs,2,12))
        self.previous_contact_pos = np.zeros((num_envs,2,3))
        self.previous_contact_quat = np.zeros((num_envs,2,4))
        self.previous_box_velocity = np.zeros((num_envs,6))
        self.previous_zero_command = np.zeros(num_envs,dtype=bool)
        self.contact_forces = np.zeros((num_envs,2))
        self.contact_history = [deque(maxlen=3) for _ in range(num_envs)]
        self.self_collision_history = [deque(maxlen=3) for _ in range(num_envs)]
        self.box_id = self.model.body('payload').id
        self.box_qadr = self.model.jnt_qposadr[self.model.joint('payload_free').id]
        self.base_ids = [self.model.body(f'robot{a}/base').id for a in range(2)]
        self.pad_ids = [self.model.body(f'robot{a}/ContactPad').id for a in range(2)]
        self.base_qadr = [self.model.jnt_qposadr[self.model.body_jntadr[b]] for b in self.base_ids]
        self.leg_qadr,self.leg_dadr,self.arm_qadr,self.arm_dadr,self.high_qadr = [],[],[],[],[]
        self.leg_ctrl,self.arm_ctrl = [],[]
        self.leg_home = np.array([HOME_JOINT_POSITIONS[j] for j in LEG_JOINT_NAMES])
        self.high_home = np.array([HOME_JOINT_POSITIONS[j] for j in HIGH_LEGS])
        self.arm_home = np.array([HOME_JOINT_POSITIONS[j] for j in ARM_JOINT_NAMES])
        for a in range(2):
            lj = [self.model.joint(f'robot{a}/{j}').id for j in LEG_JOINT_NAMES]
            aj = [self.model.joint(f'robot{a}/{j}').id for j in ARM_JOINT_NAMES]
            hj = [self.model.joint(f'robot{a}/{j}').id for j in HIGH_LEGS]
            self.leg_qadr.append(self.model.jnt_qposadr[lj]);self.leg_dadr.append(self.model.jnt_dofadr[lj])
            self.arm_qadr.append(self.model.jnt_qposadr[aj]);self.arm_dadr.append(self.model.jnt_dofadr[aj])
            self.high_qadr.append(self.model.jnt_qposadr[hj])
            self.leg_ctrl.append(np.array([np.where(self.model.actuator_trnid[:,0]==j)[0][0] for j in lj]))
            self.arm_ctrl.append(np.array([np.where(self.model.actuator_trnid[:,0]==j)[0][0] for j in aj]))
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0,0,.35];self.camera.distance=2.8;self.camera.azimuth=90;self.camera.elevation=-18
        self.reset()

    def _sample_command(self,e):
        if self.fixed_command is not None:
            self.command[e] = self.fixed_command
        else:
            velocity = self.rng.uniform(-.5,.5,3) if self.rng.random()<.6 else np.zeros(3)
            velocity[np.abs(velocity)<.1]=0
            self.command[e] = [*velocity,self.rng.uniform(.1,.3)]
        self.resample_time[e] = self.elapsed[e]+self.rng.uniform(3,10)

    def reset(self,indices=None):
        indices = range(self.num_envs) if indices is None else indices
        for e in indices:
            d=self.data[e];mujoco.mj_resetData(self.model,d)
            self.elapsed[e]=0;self.episode_steps[e]=0;self.upper_actions[e]=0;self.previous_upper[e]=0;self.lower_actions[e]=0
            self.previous_contact_pos[e]=0;self.previous_contact_quat[e]=0
            self.previous_box_velocity[e]=0;self.previous_zero_command[e]=False
            self.contact_history[e].clear();self.self_collision_history[e].clear();self.contact_forces[e]=0
            common_z=self.rng.uniform(.3,.5) if self.training else .3
            common_y=self.rng.uniform(-.05,.05) if self.training else 0.
            for a in range(2):
                qadr=self.base_qadr[a]
                sign=-1 if a==0 else 1
                x=sign*.6667 + (self.rng.uniform(-.05,.05) if self.training else 0.)
                y=self.rng.uniform(-.1,.1) if self.training else 0.
                yaw=a*np.pi + (self.rng.uniform(-np.pi/18,np.pi/18) if self.training else 0.)
                d.qpos[qadr:qadr+3]=[x,y,.4];d.qpos[qadr+3:qadr+7]=yaw_quat(yaw)
                d.qpos[self.leg_qadr[a]]=self.leg_home
                arm=self.arm_home.copy()
                if self.training:
                    noise=self.rng.uniform(-3.14,3.14,6);noise[1]=self.rng.uniform(-np.pi/2,0);noise[2]=self.rng.uniform(0,np.pi*5/18)
                    arm+=noise
                    ids=[self.model.joint(f'robot{a}/{j}').id for j in ARM_JOINT_NAMES]
                    limits=self.model.jnt_range[ids];mid=limits.mean(1);span=np.diff(limits,axis=1).ravel()*.45
                    arm=np.clip(arm,mid-span,mid+span)
                d.qpos[self.arm_qadr[a]]=arm;d.ctrl[self.arm_ctrl[a]]=arm
                self.contact_offsets[e,a]=[sign*.2667,common_y,common_z]
                self.contact_rotations[e,a]=yaw_quat(a*np.pi)
                if self.training:
                    self.contact_offsets[e,a]+=self.rng.uniform([-.02 if a==0 else -.05,-.02,-.05],[.05 if a==0 else .02,.02,.05])
                    r,p,yaw_noise=self.rng.uniform(-np.pi/18,np.pi/18,3)
                    rq=np.array([np.cos(r/2),np.sin(r/2),0,0]);pq=np.array([np.cos(p/2),0,np.sin(p/2),0])
                    self.contact_rotations[e,a]=quat_mul(yaw_quat(a*np.pi+yaw_noise),quat_mul(pq,rq))
            self._sample_command(e)
            mujoco.mj_forward(self.model,d)
        return self.observations()

    def _velocity(self,d,body,local=False):
        velocity=np.zeros(6)
        mujoco.mj_objectVelocity(self.model,d,mujoco.mjtObj.mjOBJ_BODY,body,velocity,int(local))
        return velocity

    def set_initial_episode_steps(self,steps):
        """물리는 진행하지 않고 최초 episode 카운터만 원본 runner처럼 바꾼다."""
        from .episode_contract import validate_initial_steps
        if getattr(self,'_initial_clock_set',False) or np.any(self.episode_steps):
            raise RuntimeError('초기 episode 길이는 학습 시작 전에 한 번만 설정합니다.')
        values=validate_initial_steps(steps,self.num_envs,self.episode_seconds,CONTROL_DT)
        offset=values*CONTROL_DT
        # 명령 재표본의 남은 시간은 episode counter와 독립적이다.
        self.resample_time+=offset;self.episode_steps[:]=values;self.elapsed=offset
        self._initial_clock_set=True
        self.physics_config['initial_episode_steps']=values.tolist()
        self.physics_config['initial_clock_advances_physics']=False
        return self.observations()

    def _frames(self,e,a):
        d=self.data[e];b=self.base_ids[a]
        box_pos=d.xpos[self.box_id];box_q=d.xquat[self.box_id];box_r=quat_matrix(box_q)
        contact_pos=box_pos+box_r@self.contact_offsets[e,a]
        contact_q=quat_mul(box_q,self.contact_rotations[e,a])
        base_r=quat_matrix(d.xquat[b])
        relative_pos=base_r.T@(contact_pos-d.xpos[b])
        relative_q=unique_quat(quat_mul(quat_inv(d.xquat[b]),contact_q))
        return contact_pos,contact_q,relative_pos,relative_q

    def observations(self):
        clean=np.zeros((self.num_envs,2,52),dtype=np.float32)
        for e,d in enumerate(self.data):
            for a,b in enumerate(self.base_ids):
                _,_,position,quaternion=self._frames(e,a)
                clean[e,a,7:19]=d.qpos[self.high_qadr[a]]-self.high_home
                clean[e,a,19]=min(self.elapsed[e],5.)
                vx,vy,wz,height=self.command[e];offset=self.contact_offsets[e,a]
                velocity=np.array([vx,vy,0.])+np.cross([0,0,wz],offset)
                r=quat_matrix(self.contact_rotations[e,a]);transformed=r.T@velocity;angular=r.T@np.array([0,0,wz])
                cmd=np.array([transformed[0],transformed[1],angular[2],height+offset[2]])
                cmd[:3][np.abs(cmd[:3])<.1]=0;clean[e,a,20:24]=cmd
                clean[e,a,24:27]=self._velocity(d,b,True)[:3]
                clean[e,a,27:30]=quat_matrix(d.xquat[b]).T@np.array([0,0,-1.])
                clean[e,a,30:33]=position;clean[e,a,33:37]=quaternion
                clean[e,a,37:43]=d.qpos[self.arm_qadr[a]]-self.arm_home
                clean[e,a,43:52]=self.upper_actions[e,a]
        actor=clean.copy()
        if self.training:
            for sl,magnitude in [(slice(7,19),.01),(slice(19,20),.2),(slice(24,27),.2),(slice(27,30),.05),(slice(30,33),.15),(slice(37,43),.01)]:
                actor[:,:,sl]+=self.rng.uniform(-magnitude,magnitude,actor[:,:,sl].shape)
            # Preserve original finetuning quaternion noise operation='abs'.
            axes=self.rng.normal(size=(self.num_envs,2,3));axes/=np.maximum(np.linalg.norm(axes,axis=-1,keepdims=True),1e-12)
            angle=self.rng.uniform(-np.pi/12,np.pi/12,(self.num_envs,2,1))
            actor[:,:,33:37]=np.concatenate([np.cos(angle/2),axes*np.sin(angle/2)],axis=-1)
        critic=np.repeat(clean.reshape(self.num_envs,1,104),2,axis=1)
        return actor,critic

    def lower_observations(self,processed_velocity):
        out=np.zeros((self.num_envs,2,45),dtype=np.float32)
        for e,d in enumerate(self.data):
            for a,b in enumerate(self.base_ids):
                out[e,a,0:3]=self._velocity(d,b,True)[:3]
                out[e,a,3:6]=quat_matrix(d.xquat[b]).T@np.array([0,0,-1.])
                out[e,a,6:9]=processed_velocity[e,a]
                out[e,a,9:21]=d.qpos[self.leg_qadr[a]]-self.leg_home
                out[e,a,21:33]=d.qvel[self.leg_dadr[a]]
                out[e,a,33:45]=self.lower_actions[e,a]
        if self.low_noise:
            for sl,n in [(slice(0,3),.2),(slice(3,6),.05),(slice(9,21),.01),(slice(21,33),1.5)]:
                out[:,:,sl]+=self.rng.uniform(-n,n,out[:,:,sl].shape)
        return out

    def _contacts(self,e):
        d=self.data[e];forces=np.zeros(2);self_contact=np.zeros(2,dtype=bool)
        sensor_names={'ContactPad','Link4','Link5'};target_names={'base','Head_upper','Head_lower','RR_thigh','RL_thigh','FR_thigh','FL_thigh'}
        for i in range(d.ncon):
            c=d.contact[i];body0,body1=self.model.geom_bodyid[c.geom1],self.model.geom_bodyid[c.geom2]
            force=np.zeros(6);mujoco.mj_contactForce(self.model,d,i,force)
            for a,pad in enumerate(self.pad_ids):
                if {int(body0),int(body1)}=={pad,self.box_id}: forces[a]+=np.linalg.norm(force[:3])
                n0=mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,body0) or ''
                n1=mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,body1) or ''
                pref=f'robot{a}/'
                if n0.startswith(pref) and n1.startswith(pref) and np.linalg.norm(force[:3])>=.1:
                    if (n0[len(pref):] in sensor_names and n1[len(pref):] in target_names) or (n1[len(pref):] in sensor_names and n0[len(pref):] in target_names): self_contact[a]=True
        self.contact_history[e].append(forces);self.self_collision_history[e].append(self_contact)
        self.contact_forces[e]=forces

    def step(self,upper_actions,lower_policy):
        actions=np.asarray(upper_actions,dtype=float).reshape(self.num_envs,2,9)
        if not np.isfinite(actions).all(): raise FloatingPointError('Non-finite policy action')
        self.previous_upper[:]=self.upper_actions;self.upper_actions[:]=actions
        processed=np.clip(actions[:,:,:3],-.5,.5);processed[np.abs(processed)<.1]=0
        lower=np.asarray(lower_policy(self.lower_observations(processed)),dtype=float).reshape(self.num_envs,2,12)
        if not np.isfinite(lower).all(): raise FloatingPointError('Non-finite lower policy action')
        self.lower_actions[:]=lower
        leg_target=self.leg_home+.25*lower
        arm_target=np.clip(self.arm_home+.5*actions[:,:,3:],-ARM_CLIP,ARM_CLIP)
        for _ in range(4):
            for e,d in enumerate(self.data):
                for a in range(2):
                    q,dq=d.qpos[self.leg_qadr[a]],d.qvel[self.leg_dadr[a]]
                    # DCMotor torque-speed envelope, source saturation=23.5Nm /30rad/s.
                    requested=25*(leg_target[e,a]-q)-.5*dq
                    upper=np.clip(23.5*(1-dq/30),0,23.5);lower_limit=np.clip(-23.5*(1+dq/30),-23.5,0)
                    d.ctrl[self.leg_ctrl[a]]=np.clip(requested,lower_limit,upper)
                    d.ctrl[self.arm_ctrl[a]]=arm_target[e,a]
                mujoco.mj_step(self.model,d)
                self._contacts(e)
        self.episode_steps+=1
        self.elapsed=self.episode_steps*CONTROL_DT
        reward,terms=self.rewards(processed)
        agent_terminated=np.zeros((self.num_envs,2),dtype=bool)
        truncated=self.episode_steps>=round(self.episode_seconds/CONTROL_DT)
        for e,d in enumerate(self.data):
            for a,b in enumerate(self.base_ids):
                r=quat_matrix(d.xquat[b]);roll=np.arctan2(r[2,1],r[2,2]);pitch=np.arcsin(np.clip(-r[2,0],-1,1))
                agent_terminated[e,a]|=abs(roll)>np.pi/4 or abs(pitch)>np.pi/4
            if self.self_collision_history[e]:agent_terminated[e]|=np.any(self.self_collision_history[e],axis=0)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all(): raise FloatingPointError('Non-finite MuJoCo state')
            if self.elapsed[e]>=self.resample_time[e]: self._sample_command(e)
        actor,critic=self.observations()
        from .episode_contract import agent_timeouts
        return actor,critic,reward,agent_terminated.any(axis=1),truncated,{'reward_terms':terms,
            'physics':self.state_summary(),'agent_terminated':agent_terminated,
            'agent_timeouts':agent_timeouts(agent_terminated,truncated)}

    def _joint_reward_inputs(self,e,a):
        d=self.data[e];ids=self.arm_dadr[a]
        return d.qacc[ids],d.qfrc_actuator[ids],d.qvel[ids]

    def _box_acceleration_norm(self,e,world_velocity):
        return np.linalg.norm((world_velocity-self.previous_box_velocity[e])/CONTROL_DT)

    def rewards(self,processed):
        names=['leg_action_smoothness','arm_action_smoothness','joint_acc','joint_torques','joint_vel','box_acc','position_tracking','position_tracking_fine_grained','heading_tracking','heading_tracking_fine_grained','arm_action_timed_penalty','leg_action_timed_penalty','outside_distance_timed_penalty','position_tracking_arm_contactpad','position_tracking_arm_contactpad_fine_grained','normal_tracking_arm_contactpad','normal_tracking_arm_contactpad_fine_grained','arm_contactpad_box_contact','lost_contact_penalty','box_contact_frame_linear_velocity_penalty','box_contact_frame_angular_velocity_penalty','box_lift_from_ground_penalty','box_lin_vel_xy_tracking','box_ang_vel_z_tracking','box_contact_frame_height_tracking','zero_velocity_action_penalty','box_orientation_penalty']
        weights=np.array([-.05,-.05,-.0001,-.0005,-.01,-.0001,.5,.25,.5,.15,-.5,-1,-.5,.5,.5,.5,.5,.5,-.1,-.1,-.1,-.01,1,1,1,-2,-.1])
        values=np.zeros((self.num_envs,2,len(names)))
        for e,d in enumerate(self.data):
            t=self.elapsed[e];box_q=d.xquat[self.box_id];box_r=quat_matrix(box_q);box_velocity=self._velocity(d,self.box_id,True)
            world_velocity=self._velocity(d,self.box_id,False)
            box_acc=self._box_acceleration_norm(e,world_velocity)
            force=np.max(np.array(self.contact_history[e]),axis=0) if self.contact_history[e] else np.zeros(2)
            for a,b in enumerate(self.base_ids):
                pad=self.pad_ids[a];contact_pos,contact_q,relative_pos,relative_q=self._frames(e,a)
                operation=d.xpos[self.box_id]+box_r@np.array([(-1 if a==0 else 1)*.6667,0,0])
                # 원본 target_pos_source는 몸체 전체 회전의 역변환이다.
                # world XY로 자르면 몸체가 기울 때 높이 성분을 놓친다.
                operation_in_base=quat_matrix(d.xquat[b]).T@(operation-d.xpos[b])
                dist=np.linalg.norm(operation_in_base[:2]);distance=max(dist-.15,0)
                operation_q=quat_mul(box_q,yaw_quat(a*np.pi));rel_operation=quat_mul(quat_inv(d.xquat[b]),operation_q)
                rr=quat_matrix(rel_operation);yaw=abs(np.arctan2(rr[1,0],rr[0,0]));heading=max(yaw-np.pi/12,0)
                pad_distance=np.linalg.norm(contact_pos-d.xpos[pad]);alignment=1-np.dot(quat_matrix(d.xquat[pad])[:,0],quat_matrix(contact_q)[:,0])
                # 원본 ang_vel_timed_penalty는 target_quat_w의 차이를 쓴다.
                # base-relative 자세를 쓰면 몸체 회전이 payload 회전으로 섞인다.
                previous_q=self.previous_contact_quat[e,a]
                delta_angle=0.
                if np.any(previous_q):
                    delta_q=unique_quat(quat_mul(contact_q,quat_inv(previous_q)))
                    delta_angle=2*np.arctan2(np.linalg.norm(delta_q[1:]),abs(delta_q[0]))/CONTROL_DT
                # 원본의 zero history에 대한 quat_box_minus 결과는 0이다.
                # 이는 실제 물체 자세를 zero quaternion으로 초기화한다는 뜻은 아니다.
                arm_acceleration,arm_torque,arm_velocity=self._joint_reward_inputs(e,a)
                vals=[np.linalg.norm(self.upper_actions[e,a,:3]-self.previous_upper[e,a,:3]),np.linalg.norm(self.upper_actions[e,a,3:]-self.previous_upper[e,a,3:]),np.linalg.norm(arm_acceleration),np.linalg.norm(arm_torque),np.linalg.norm(arm_velocity),box_acc,1-np.tanh(distance/2),1-np.tanh(distance/.2),1-np.tanh(heading/2),1-np.tanh(heading/.2),np.linalg.norm(self.upper_actions[e,a,3:])*(t<=2),np.linalg.norm(self.upper_actions[e,a,:3])*(t<=4),float(dist>.1)*(t>2),(1-np.tanh(pad_distance/2))*(t>=2),(1-np.tanh(pad_distance/.2))*(t>=2),(1-np.tanh(alignment/2))*(t>=2),(1-np.tanh(alignment/.2))*(t>=2),float(force[a]>=.1)*(t>2),float(force[a]<.1)*(t>2),np.linalg.norm((relative_pos-self.previous_contact_pos[e,a])/CONTROL_DT)*(t<=4),delta_angle*(t<=4),float(contact_pos[2]>.501)*(t<=4),np.exp(-np.sum((self.command[e,:2]-box_velocity[3:5])**2)/.25)*(t>=4),np.exp(-(self.command[e,2]-box_velocity[2])**2/.25)*(t>=4),np.exp(-.5*((d.xpos[self.box_id,2]-self.command[e,3])/.2)**2)*(t>4),np.linalg.norm(processed[e,a])*self.previous_zero_command[e],np.linalg.norm((box_r.T@np.array([0,0,-1.]))[:2])]
                values[e,a]=vals
                self.previous_contact_pos[e,a]=relative_pos;self.previous_contact_quat[e,a]=contact_q
            self.previous_box_velocity[e]=world_velocity
            self.previous_zero_command[e]=np.linalg.norm(self.command[e,:3])==0
        weighted=values*weights*CONTROL_DT
        return weighted.sum(-1).astype(np.float32),{name:float(weighted[:,:,i].mean()) for i,name in enumerate(names)}

    def state_summary(self):
        return {'simulation_seconds':float(self.elapsed.mean()),'box_bottom_height':float(np.mean([d.xpos[self.box_id,2] for d in self.data])),'box_xy':np.mean([d.xpos[self.box_id,:2] for d in self.data],axis=0).tolist(),'base_heights':np.mean([[d.xpos[b,2] for b in self.base_ids] for d in self.data],axis=0).tolist(),'pad_box_force_newtons':self.contact_forces.mean(0).tolist(),'finite':all(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() for d in self.data)}

    def render(self,index=0):
        if self.renderer is None: self.renderer=mujoco.Renderer(self.model,height=540,width=960)
        self.camera.lookat[:2]=self.data[index].xpos[self.box_id,:2]
        self.renderer.update_scene(self.data[index],camera=self.camera)
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None: self.renderer.close();self.renderer=None
