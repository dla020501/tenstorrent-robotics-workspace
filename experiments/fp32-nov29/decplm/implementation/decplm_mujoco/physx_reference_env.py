"""공개 USD를 CPU PhysX에서 제어하는 관측/액션 대조용 단일 환경.

동역학 적분과 접촉은 ovphysx가 수행한다. MuJoCo는 관측 프레임의 순기구학과
영상 렌더링에만 사용하며 mj_step을 호출하지 않는다. 원본 Isaac Lab 전체
환경과의 동등성이 확립되기 전에는 논문 재현 환경으로 표시하지 않는다.
"""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np
import mujoco
import ovphysx,ovstage
from ovphysx import PhysX
from ovphysx.types import SimObjectType as Kind
from .env import MuJoCoVectorEnv,ARM_CLIP,CONTROL_DT
from .convert_assets import LEG_JOINT_NAMES,ARM_JOINT_NAMES
from .math_utils import quat_matrix
from .paths import OUTPUTS
from .experiments.probe_physx_reference import read_rows
from .evaluation_protocol import ActorObservation
from .physx_randomization import ReleasedRandomization


class PhysXReferenceEnv(MuJoCoVectorEnv):
    Kind=Kind

    def __init__(self,seed=42,command=(0,0,0,.2),low_noise=True,scene_path=None,
                 high_noise='none',pose_mode='continuous',domain_randomization=False,
                 initial_jitter=False,monitor_collisions=False):
        self.physx=None;self.stage=None;self.contacts=None;self.illegal_contacts=None
        self.actor_observation=None;self.randomization=None
        self.failure_flags={'fall':[False,False],'self_collision':[False,False]}
        super().__init__(1,seed,training=False,low_noise=low_noise,command=command)
        PhysX.set_cpu_mode(True);self.physx=PhysX()
        try:
            ovstage.population.register_usd_schemas([str(ovphysx.codeless_schema_root())])
            self.stage=ovstage.Stage('decplm-physx-reference-control')
            scene=scene_path or OUTPUTS/'reproduction/physx_reference/scene-task-nominal.usda'
            ovstage.population.open_usd(self.stage,str(scene),ordinal=1,domains=ovstage.PopulationDomain.ALL)
            self.stage.advance_write_floor(ordinal=1).wait();self.physx.attach_ovstage(self.stage,read_ordinal=1)
            self.physx.warmup();self.physx.wait_all()
            links=self._read(Kind.ARTICULATION_LINK,'position')
            pads=[p for p in links if p.endswith('/ContactPad')]
            self.contacts=self.physx.create_contact_binding(sensor_patterns=pads,filter_patterns=['/World/Payload']*len(pads),filters_per_sensor=1,max_contact_data_count=4096)
            self.pad_paths=pads
            self.illegal_sensor_paths=[]
            if monitor_collisions:
                filters=[]
                for agent in range(2):
                    targets=[p for p in links if p.startswith(f'/World/Robot_{agent}/') and p.split('/')[-1] in ['base','Head_upper','Head_lower','RR_thigh','RL_thigh','FR_thigh','FL_thigh']]
                    if len(targets)!=7:raise RuntimeError('원본 collision filter의 7개 body를 찾지 못했습니다.')
                    for name in ['ContactPad','Link4','Link5']:
                        sensor=next(p for p in links if p.startswith(f'/World/Robot_{agent}/') and p.endswith('/'+name))
                        self.illegal_sensor_paths.append(sensor);filters.extend(targets)
                self.illegal_contacts=self.physx.create_contact_binding(sensor_patterns=self.illegal_sensor_paths,
                    filter_patterns=filters,filters_per_sensor=7,max_contact_data_count=8192)
            self._write_joints('jointStiffness',lambda p:np.radians(200.) if p.split('/')[-1].startswith('arm_') else 0.)
            self._write_joints('jointDamping',lambda p:np.radians(25.) if p.split('/')[-1].startswith('arm_') else 0.)
            self._sync_state()
            self.actor_observation=ActorObservation(seed,high_noise,pose_mode)
            self.randomization=ReleasedRandomization(self,seed,domain_randomization,initial_jitter)
        except BaseException:
            self.close();raise

    def _read(self,kind,attribute):return read_rows(self.physx,self.stage,kind,attribute)

    def _write_rows(self,kind,attribute,values):
        """배열 joint와 고정 폭 body의 서로 다른 SDK group layout을 처리한다."""
        with ovstage.PathDictionary(self.stage) as paths:
            with self.physx.write(kind,attribute) as session:
                for group in session.groups:
                    names=paths.get_path_strings(group.prim_list)
                    if kind==Kind.ARTICULATION_JOINT:
                        for name,tensor in zip(names,group.tensors):
                            tensor.assign(np.asarray(values[name],dtype=np.float32).reshape(tuple(tensor.shape)))
                    elif group.tensors:
                        if len(group.tensors)!=1:raise RuntimeError(f'지원하지 않는 {attribute} write layout')
                        tensor=group.tensors[0]
                        tensor.assign(np.asarray([values[name] for name in names],dtype=np.float32).reshape(tuple(tensor.shape)))
                    session.commit(group)
        self.physx.wait_all()

    def _write_joints(self,attribute,value):
        with ovstage.PathDictionary(self.stage) as paths:
            with self.physx.write(Kind.ARTICULATION_JOINT,attribute) as session:
                for group in session.groups:
                    names=paths.get_path_strings(group.prim_list)
                    for name,tensor in zip(names,group.tensors):tensor.assign(np.full(tuple(tensor.shape),value(name),dtype=np.float32))
                    session.commit(group)
        self.physx.wait_all()

    def _sync_state(self):
        d=self.data[0];previous=d.qvel.copy()
        root_pos=self._read(Kind.ARTICULATION,'rootPosition')
        root_q=self._read(Kind.ARTICULATION,'rootOrientation')
        root_v=self._read(Kind.ARTICULATION,'rootLinearVelocity')
        root_w=self._read(Kind.ARTICULATION,'rootAngularVelocity')
        q=self._read(Kind.ARTICULATION_JOINT,'jointPosition');dq=self._read(Kind.ARTICULATION_JOINT,'jointVelocity')
        for agent in range(2):
            path=f'/World/Robot_{agent}/Asset/base';address=self.base_qadr[agent]
            quat=np.asarray(root_q[path])[[3,0,1,2]]
            d.qpos[address:address+3]=root_pos[path];d.qpos[address+3:address+7]=quat
            vaddress=self.model.jnt_dofadr[self.model.body_jntadr[self.base_ids[agent]]]
            d.qvel[vaddress:vaddress+3]=root_v[path]
            d.qvel[vaddress+3:vaddress+6]=quat_matrix(quat).T@root_w[path]
            for name in LEG_JOINT_NAMES+ARM_JOINT_NAMES:
                source=next(p for p in q if p.startswith(f'/World/Robot_{agent}/') and p.endswith('/'+name))
                joint=self.model.joint(f'robot{agent}/{name}').id
                d.qpos[self.model.jnt_qposadr[joint]]=np.radians(q[source][0])
                d.qvel[self.model.jnt_dofadr[joint]]=np.radians(dq[source][0])
        box=self._read(Kind.RIGID_BODY,'position');box_q=self._read(Kind.RIGID_BODY,'orientation')
        box_v=self._read(Kind.RIGID_BODY,'linearVelocity');box_w=self._read(Kind.RIGID_BODY,'angularVelocity')
        d.qpos[self.box_qadr:self.box_qadr+3]=box['/World/Payload']
        quat=np.asarray(box_q['/World/Payload'])[[3,0,1,2]]
        d.qpos[self.box_qadr+3:self.box_qadr+7]=quat
        adr=self.model.jnt_dofadr[self.model.body_jntadr[self.box_id]]
        # PhysX 속도는 COM 기준이므로 바닥 원점의 속도로 바꾼다.
        omega=np.asarray(box_w['/World/Payload']);offset=quat_matrix(quat)@np.array([0,0,.35])
        d.qvel[adr:adr+3]=np.asarray(box_v['/World/Payload'])-np.cross(omega,offset)
        d.qvel[adr+3:adr+6]=quat_matrix(quat).T@omega
        mujoco.mj_forward(self.model,d)
        d.qacc[:]=(d.qvel-previous)/CONTROL_DT

    def reset(self,indices=None):
        if self.physx is not None:raise RuntimeError('이 진단 환경의 새 episode는 새 PhysX 인스턴스로 시작하세요.')
        return super().reset(indices)

    def observations(self):
        actor,critic=super().observations()
        if self.actor_observation is not None:actor=self.actor_observation(actor,int(self.episode_steps[0]))
        return actor,critic

    def step(self,upper_actions,lower_policy):
        actions=np.asarray(upper_actions,dtype=float).reshape(1,2,9)
        if not np.isfinite(actions).all():raise FloatingPointError('Non-finite policy action')
        self.previous_upper[:]=self.upper_actions;self.upper_actions[:]=actions
        processed=np.clip(actions[:,:,:3],-.5,.5);processed[np.abs(processed)<.1]=0
        self.lower_actions[:]=np.asarray(lower_policy(self.lower_observations(processed))).reshape(1,2,12)
        targets=self.leg_home+.25*self.lower_actions[0]
        arms=np.clip(self.arm_home+.5*actions[0,:,3:],-ARM_CLIP,ARM_CLIP)
        def arm_target(path):
            agent=int(path.split('/')[2].split('_')[-1]);name=path.split('/')[-1]
            return np.degrees(arms[agent,ARM_JOINT_NAMES.index(name)]) if name in ARM_JOINT_NAMES else 0.
        self._write_joints('jointPositionTarget',arm_target)
        self.randomization.update_events(float(self.elapsed[0]))
        for _ in range(4):
            q=self._read(Kind.ARTICULATION_JOINT,'jointPosition');dq=self._read(Kind.ARTICULATION_JOINT,'jointVelocity')
            def effort(path):
                name=path.split('/')[-1]
                if name not in LEG_JOINT_NAMES:return 0.
                agent=int(path.split('/')[2].split('_')[-1]);index=LEG_JOINT_NAMES.index(name)
                pos,vel=np.radians(q[path][0]),np.radians(dq[path][0])
                requested=self.randomization.leg_kp[agent,index]*(targets[agent,index]-pos)-self.randomization.leg_kd[agent,index]*vel
                low=np.clip(-23.5*(1+vel/30),-23.5,0);high=np.clip(23.5*(1-vel/30),0,23.5)
                return np.clip(requested,low,high)
            self._write_joints('jointActuationForce',effort)
            self.randomization.apply_forces()
            self.physx.step_sync(.005)
            forces=np.zeros((self.contacts.sensor_count,1,3),dtype=np.float32)
            self.contacts.read_force_matrix(forces)
            for path,force in zip(self.pad_paths,forces[:,0]):
                agent=int(path.split('/')[2].split('_')[-1]);self.contact_forces[0,agent]=np.linalg.norm(force)
            self.contact_history[0].append(self.contact_forces[0].copy())
            if self.illegal_contacts is not None:
                illegal=np.zeros((len(self.illegal_sensor_paths),7,3),dtype=np.float32)
                self.illegal_contacts.read_force_matrix(illegal)
                collision=np.zeros(2,dtype=bool)
                for path,force in zip(self.illegal_sensor_paths,illegal):
                    agent=int(path.split('/')[2].split('_')[-1]);collision[agent]|=bool(np.any(np.linalg.norm(force,axis=-1)>=.1))
                self.self_collision_history[0].append(collision)
        self._sync_state();self.episode_steps+=1;self.elapsed=self.episode_steps*CONTROL_DT
        reward,terms=self.rewards(processed)
        actor,critic=self.observations()
        # 원본 task의 실패 조건: base 높이 추정 대신 roll/pitch 45도와 필터 접촉.
        fallen=[]
        for b in self.base_ids:
            r=quat_matrix(self.data[0].xquat[b])
            fallen.append(bool(abs(np.arctan2(r[2,1],r[2,2]))>np.pi/4 or abs(np.arcsin(np.clip(-r[2,0],-1,1)))>np.pi/4))
        collided=np.any(self.self_collision_history[0],axis=0).tolist() if self.self_collision_history[0] else [False,False]
        self.failure_flags={'fall':fallen,'self_collision':collided,'collision_monitor_enabled':self.illegal_contacts is not None}
        terminated=np.array([any(fallen) or any(collided)])
        truncated=self.episode_steps>=round(self.episode_seconds/CONTROL_DT)
        if not self.state_summary()['finite']:raise FloatingPointError('Non-finite PhysX state')
        from .episode_contract import agent_timeouts
        agent_terminated=np.array([np.asarray(fallen)|np.asarray(collided)])
        return actor,critic,reward,terminated,truncated,{'reward_terms':terms,'physics':self.state_summary(),
            'failure_flags':self.failure_flags,'agent_terminated':agent_terminated,
            'agent_timeouts':agent_timeouts(agent_terminated,truncated)}

    def close(self):
        if self.illegal_contacts is not None:self.illegal_contacts.destroy();self.illegal_contacts=None
        if self.contacts is not None:self.contacts.destroy();self.contacts=None
        if self.stage is not None:
            self.physx.detach_ovstage();self.stage.destroy();self.stage=None
        if self.physx is not None:self.physx.destroy();self.physx=None
        super().close()
