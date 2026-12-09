"""실제 CPU PhysX 입력을 원본 implicit actuator 함수 및 5ms 속도 차이와 대조한다."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ..env import DT,CONTROL_DT
from ..paths import OUTPUTS
from ..physx_reward_env import PhysXRewardEnv
from ..convert_assets import ARM_JOINT_NAMES
from ..policy import load_policy,load_locomotion
from ..report import atomic_json


class ProbeEnv(PhysXRewardEnv):
    def _write_joints(self,attribute,value):
        super()._write_joints(attribute,value)
        if attribute=='jointActuationForce':
            self._pre_box_velocity=np.r_[self._read(self.Kind.RIGID_BODY,'linearVelocity')['/World/Payload'],
                self._read(self.Kind.RIGID_BODY,'angularVelocity')['/World/Payload']]


def load_reference(source):
    tree=ast.parse(source.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ImplicitActuator')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='compute')
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    scope={};exec(compile(ast.fix_missing_locations(ast.Module(body=[future,method],type_ignores=[])),str(source),'exec'),scope)
    return scope['compute']


def main():
    torch.set_num_threads(1);root=OUTPUTS/'reproduction/physx_reward_inputs';root.mkdir(exist_ok=True)
    source=Path('/tmp/decplm-isaaclab-reference/actuators/actuator_pd.py')
    if not source.is_file():raise FileNotFoundError('pinned Isaac Lab actuator_pd.py 원본을 먼저 확보해야 합니다.')
    reference=load_reference(source);actor=load_policy().actor;lower=load_locomotion();cases=[]
    for randomized in [False,True]:
        env=ProbeEnv(seed=42,command=[0,0,0,.2],low_noise=True,
            scene_path=OUTPUTS/'reproduction/physx_reference/scene-evaluation-material-v2-2kg.usdc',
            domain_randomization=randomized,initial_jitter=randomized,monitor_collisions=True)
        rows=[]
        try:
            observations,_=env.observations()
            for step in range(20):
                with torch.no_grad():actions=actor(torch.from_numpy(observations.reshape(-1,52))).numpy()
                def low_fn(x):
                    with torch.no_grad():return lower(torch.from_numpy(x.reshape(-1,45))).numpy()
                observations,_,reward,terminated,_,info=env.step(actions,low_fn)
                max_error=0.
                for p,actual in env._reward_effort.items():
                    t=lambda x:torch.tensor(x,dtype=torch.float64)
                    gains=env._reward_gains
                    obj=SimpleNamespace(stiffness=t(np.degrees(gains['jointStiffness'][p])),
                        damping=t(np.degrees(gains['jointDamping'][p])))
                    maximum=t(gains['jointMaxForce'][p]);obj._clip_effort=lambda effort:torch.clamp(effort,-maximum,maximum)
                    control=SimpleNamespace(joint_positions=t(np.radians(env._reward_position_targets[p])),
                        joint_velocities=t([0.]),joint_efforts=t([0.]))
                    reference(obj,control,t(np.radians(env._reward_previous_q[p])),t(np.radians(env._reward_previous_dq[p])))
                    max_error=max(max_error,float(np.max(np.abs(obj.applied_effort.numpy()-actual))))
                velocity=np.r_[env._read(env.Kind.RIGID_BODY,'linearVelocity')['/World/Payload'],
                    env._read(env.Kind.RIGID_BODY,'angularVelocity')['/World/Payload']]
                acceleration_error=float(np.max(np.abs((velocity-env._pre_box_velocity)/DT-env.native_reward_state['payload_acceleration_world'])))
                native=env.native_reward_state;terms=info['reward_terms']
                expected_acc=-.0001*CONTROL_DT*np.linalg.norm(native['arm_acceleration_rad_s2'],axis=-1).mean()
                expected_torque=-.0005*CONTROL_DT*np.linalg.norm(native['arm_effort_estimate_nm'],axis=-1).mean()
                term_error=max(abs(expected_acc-terms['joint_acc']),abs(expected_torque-terms['joint_torques']))
                rows.append({'step':step+1,'source_implicit_effort_max_abs_error_nm':max_error,
                    'payload_sdk_vs_last_substep_acceleration_max_error':acceleration_error,
                    'reward_consumption_max_abs_error':float(term_error),
                    'native_reward_state':{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in native.items()},
                    'old_shadow_arm_effort_norm_nm':np.linalg.norm(env.data[0].qfrc_actuator[env.arm_dadr],axis=-1).tolist(),
                    'finite':bool(np.isfinite(reward).all()),'termination':bool(terminated.any())})
                if terminated.any():break
            cases.append({'randomized':randomized,'rows':rows,'physics_config':env.physics_config,'actual_randomization':env.randomization.audit})
        finally:env.close()
    maximum_effort=max(r['source_implicit_effort_max_abs_error_nm'] for c in cases for r in c['rows'])
    maximum_acc=max(r['payload_sdk_vs_last_substep_acceleration_max_error'] for c in cases for r in c['rows'])
    result={'cases':cases,'source_implicit_effort_max_abs_error_nm':maximum_effort,
        'payload_sdk_vs_last_substep_acceleration_max_error':maximum_acc,
        'passed':bool(maximum_effort<1e-10 and maximum_acc<1e-3 and all(r['finite'] and r['reward_consumption_max_abs_error']<1e-12 for c in cases for r in c['rows'])),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'implementation_sha256':{name:hashlib.sha256((Path(__file__).resolve().parents[2]/name).read_bytes()).hexdigest()
            for name in ['decplm_mujoco/env.py','decplm_mujoco/physx_reward_env.py','decplm_mujoco/physx_reference_env.py',
                         'decplm_mujoco/experiments/probe_physx_reward_inputs.py']},
        'source_url':'https://github.com/isaac-sim/IsaacLab/blob/0b826f7297c617b8f2741c0a14764f68b9a07d0f/source/isaaclab/isaaclab/actuators/actuator_pd.py',
        'joint_acceleration_dt_s':DT,'implicit_torque_is_estimate':True,'paper_reproduced':False,
        'scope':'실제 native 보상 입력 세 종류의 단위·시점·소비를 확인한다. 전체 27항, reset·병렬 학습 및 원본 엔진 동등성은 추가 검증 대상이다.'}
    atomic_json(root/'result.json',result);print(json.dumps({k:v for k,v in result.items() if k!='cases'},ensure_ascii=False))
    if not result['passed']:raise RuntimeError('PhysX 보상 입력 원본 대조 실패')


if __name__=='__main__':main()
