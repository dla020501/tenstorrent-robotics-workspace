"""독립 PhysX의 실제 상태를 학습 보상 입력으로 사용한다.

관절 가속도는 원본처럼 마지막 5ms의 속도 차이, box 가속도는 엔진의 COM 값이다.
팔 토크는 원본 ImplicitActuator의 포화된 PD 추정량이며 측정된 drive force가 아니다.
이 세 입력을 고쳐도 전체 원본 환경·보상과의 동등성은 추가 검증이 필요하다.
"""
import numpy as np
from .env import DT
from .convert_assets import ARM_JOINT_NAMES
from .physx_reference_env import PhysXReferenceEnv


def implicit_effort_degrees(position,velocity,target,stiffness,damping,maximum):
    """SDK Nm/degree gain과 degree 상태로 원본의 Nm/rad PD 추정치를 계산한다."""
    return np.clip(np.asarray(stiffness)*(np.asarray(target)-position)-np.asarray(damping)*velocity,
                   -np.asarray(maximum),np.asarray(maximum))


class PhysXRewardEnv(PhysXReferenceEnv):
    def __init__(self,*args,**kwargs):
        self._reward_previous_dq=None;self._reward_effort={};self._reward_gains=None
        self._reward_previous_q=None;self._reward_position_targets=None
        self.native_reward_state=None
        super().__init__(*args,**kwargs)
        self.physics_config={'engine':'CPU ovphysx','simulation_device':'cpu','original_isaaclab_runtime':False,
            'arm_velocity_limit_authored_deg_s':150.,'joint_acceleration_dt_s':DT,
            'arm_reward_torque':'원본 ImplicitActuator의 포화된 PD 추정량',
            'payload_reward_acceleration':'PhysX COM linear/angularAcceleration',
            'full_source_reward_equivalence_verified':False,'training_reset_implemented':False}

    def _write_joints(self,attribute,value):
        super()._write_joints(attribute,value)
        if attribute!='jointActuationForce':return
        # 이 호출은 각 5ms physics step 직전이다. 마지막 호출의 값을 보존한다.
        self._reward_previous_dq=self._read(self.Kind.ARTICULATION_JOINT,'jointVelocity')
        positions=self._read(self.Kind.ARTICULATION_JOINT,'jointPosition')
        targets=self._read(self.Kind.ARTICULATION_JOINT,'jointPositionTarget')
        self._reward_previous_q=positions;self._reward_position_targets=targets
        if self._reward_gains is None:
            self._reward_gains={name:self._read(self.Kind.ARTICULATION_JOINT,name)
                for name in ['jointStiffness','jointDamping','jointMaxForce']}
        gains=self._reward_gains
        self._reward_effort={p:implicit_effort_degrees(np.asarray(q),np.asarray(self._reward_previous_dq[p]),
            np.asarray(targets[p]),np.asarray(gains['jointStiffness'][p]),np.asarray(gains['jointDamping'][p]),
            np.asarray(gains['jointMaxForce'][p])) for p,q in positions.items() if p.split('/')[-1] in ARM_JOINT_NAMES}

    def rewards(self,processed):
        if self._reward_previous_dq is None:raise RuntimeError('보상 계산 전에 실제 PhysX substep이 필요합니다.')
        current=self._read(self.Kind.ARTICULATION_JOINT,'jointVelocity')
        arm_acceleration=np.zeros((2,6));arm_effort=np.zeros((2,6));arm_velocity=np.zeros((2,6))
        for path,torque in self._reward_effort.items():
            agent=int(path.split('/')[2].split('_')[-1]);index=ARM_JOINT_NAMES.index(path.split('/')[-1])
            arm_velocity[agent,index]=np.radians(current[path][0])
            arm_acceleration[agent,index]=np.radians(current[path][0]-self._reward_previous_dq[path][0])/DT
            arm_effort[agent,index]=float(torque[0])
        linear=self._read(self.Kind.RIGID_BODY,'linearAcceleration')['/World/Payload']
        angular=self._read(self.Kind.RIGID_BODY,'angularAcceleration')['/World/Payload']
        self.native_reward_state={'arm_acceleration_rad_s2':arm_acceleration,'arm_effort_estimate_nm':arm_effort,
            'arm_velocity_rad_s':arm_velocity,'payload_acceleration_world':np.r_[linear,angular],
            'joint_acceleration_dt_s':DT,'implicit_torque_is_estimate':True,'full_source_reward_equivalence_verified':False}
        if not all(np.isfinite(v).all() for v in [arm_acceleration,arm_effort,arm_velocity,self.native_reward_state['payload_acceleration_world']]):
            raise FloatingPointError('실제 PhysX 보상 입력에 비유한 값이 있습니다.')
        return super().rewards(processed)

    def _joint_reward_inputs(self,e,a):
        if e!=0 or self.native_reward_state is None:raise RuntimeError('실제 PhysX 보상 상태가 없습니다.')
        state=self.native_reward_state
        return state['arm_acceleration_rad_s2'][a],state['arm_effort_estimate_nm'][a],state['arm_velocity_rad_s'][a]

    def _box_acceleration_norm(self,e,world_velocity):
        return np.linalg.norm(self.native_reward_state['payload_acceleration_world'])
