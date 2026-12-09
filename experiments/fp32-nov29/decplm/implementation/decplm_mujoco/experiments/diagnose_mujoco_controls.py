"""Isaac Lab action clip과 실제 joint limit을 혼동한 MuJoCo 목표각 제한을 대조한다.

기존 자산 파일은 바꾸지 않고 진단 인스턴스의 actuator_ctrlrange만 수정한다.
실행 중인 PhysX 평가의 관측용 모델 파일도 그대로 유지한다.
"""
import json
import os
os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np
import torch
import mujoco
from ..env import MuJoCoVectorEnv,ARM_CLIP
from ..policy import load_policy,load_locomotion
from ..paths import OUTPUTS
from ..report import atomic_json


def apply_source_command_limits(env):
    for ids in env.arm_ctrl:env.model.actuator_ctrlrange[ids]=np.stack([-ARM_CLIP,ARM_CLIP],axis=-1)


def apply_legacy_command_limits(env):
    for ids in env.arm_ctrl:
        joints=env.model.actuator_trnid[ids,0]
        env.model.actuator_ctrlrange[ids]=env.model.jnt_range[joints]


def actuator_contract():
    env=MuJoCoVectorEnv(low_noise=False,command=[0,0,0,.2]);d=env.data[0]
    try:
        apply_legacy_command_limits(env)
        joint=env.model.joint('robot0/arm_6_joint').id;aid=env.arm_ctrl[0][5]
        d.qpos[env.arm_qadr[0][5]]=env.model.jnt_range[joint,0]
        d.qvel[:]=0.;d.ctrl[aid]=-2.35;mujoco.mj_forward(env.model,d)
        old=float(d.actuator_force[aid]);old_range=env.model.actuator_ctrlrange[aid].copy();pose=d.xpos.copy()
        apply_source_command_limits(env);mujoco.mj_forward(env.model,d)
        new=float(d.actuator_force[aid])
        report={'joint':'arm_6_joint','physical_range_rad':env.model.jnt_range[joint].tolist(),'command_rad':-2.35,
                'legacy_control_range_rad':old_range.tolist(),'source_control_range_rad':env.model.actuator_ctrlrange[aid].tolist(),
                'legacy_actuator_torque_nm':old,'source_actuator_torque_nm':new,
                'kinematic_position_difference_m':float(np.max(np.abs(d.xpos-pose))),
                'passed':bool(abs(old)<1e-6 and abs(new+9.8)<1e-6)}
        if not report['passed']:raise RuntimeError(f'실제 모터 토크 대조 실패: {report}')
        return report
    finally:env.close()


def main():
    torch.set_num_threads(1);root=OUTPUTS/'reproduction/mujoco_control_limit';root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/'actuator_contract.json',actuator_contract())
    actor=load_policy().actor;lower=load_locomotion();cases=[]
    for corrected in [False,True]:
        env=MuJoCoVectorEnv(seed=42,low_noise=True,episode_seconds=15.,command=[0,0,0,.2])
        if corrected:apply_source_command_limits(env)
        else:apply_legacy_command_limits(env)
        trace=[];qpos=[];max_height=0.;max_arm_speed=0.
        try:
            observations,_=env.observations()
            for step in range(750):
                with torch.no_grad():action=actor(torch.from_numpy(observations.reshape(-1,52))).numpy()
                def lower_fn(x):
                    with torch.no_grad():return lower(torch.from_numpy(x.reshape(-1,45))).numpy()
                observations,_,_,terminated,_,_=env.step(action,lower_fn)
                max_height=max(max_height,env.state_summary()['box_bottom_height'])
                max_arm_speed=max(max_arm_speed,max(float(np.max(np.abs(env.data[0].qvel[ids]))) for ids in env.arm_dadr))
                if step%5==0:qpos.append(env.data[0].qpos.copy())
                if step%10==0:trace.append({'step':step+1,**env.state_summary()})
                if terminated.any():break
            directory=root/('source_command_limits' if corrected else 'legacy_limits');directory.mkdir(exist_ok=True)
            result={'engine':'MuJoCo','seed':42,'simulation_seconds':(step+1)*.02,'source_command_limits':corrected,
                    'max_box_bottom_height':max_height,'max_arm_speed_rad_s':max_arm_speed,'final_physics':env.state_summary(),
                    'paper_reproduced':False,'scope':'모터 목표각 범위만 변경한 대조. source velocity limit·충돌·마찰 차이는 별도다.'}
            atomic_json(directory/'result.json',result);atomic_json(directory/'trace.json',trace)
            np.savez_compressed(directory/'state.npz',qpos=np.asarray(qpos));cases.append(result)
        finally:env.close()
    atomic_json(root/'comparison.json',cases);print(json.dumps(cases,ensure_ascii=False))


if __name__=='__main__':main()
