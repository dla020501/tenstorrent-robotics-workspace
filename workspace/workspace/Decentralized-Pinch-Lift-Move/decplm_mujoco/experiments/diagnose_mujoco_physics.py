"""실제 task의 자체 충돌과 nominal 마찰을 MuJoCo에서 각각 분리해 대조한다."""
import json
import numpy as np
import torch
from ..env import MuJoCoVectorEnv
from ..policy import load_policy,load_locomotion
from ..paths import OUTPUTS
from ..report import atomic_json


def main():
    torch.set_num_threads(1);actor=load_policy().actor;lower=load_locomotion()
    root=OUTPUTS/'reproduction/mujoco_physics';root.mkdir(parents=True,exist_ok=True);cases=[]
    for self_collisions,friction in [(False,1.),(True,1.),(False,.5),(True,.5)]:
        name=f'self-{int(self_collisions)}-friction-{friction}'
        env=MuJoCoVectorEnv(seed=42,low_noise=True,command=[0,0,0,.2],self_collisions=self_collisions,body_friction=friction)
        directory=root/name;directory.mkdir(exist_ok=True);trace=[];maximum=0.;speed=0.;held=0.;best_held=0.
        try:
            observations,_=env.observations()
            for step in range(750):
                with torch.no_grad():actions=actor(torch.from_numpy(observations.reshape(-1,52))).numpy()
                def low_fn(x):
                    with torch.no_grad():return lower(torch.from_numpy(x.reshape(-1,45))).numpy()
                observations,_,_,terminated,_,_=env.step(actions,low_fn)
                state=env.state_summary();maximum=max(maximum,state['box_bottom_height'])
                speed=max(speed,max(float(np.max(np.abs(env.data[0].qvel[ids]))) for ids in env.arm_dadr))
                supported=state['box_bottom_height']>.08 and all(f>=.1 for f in state['pad_box_force_newtons'])
                held=held+.02 if supported else 0.;best_held=max(best_held,held)
                if step%10==0:trace.append({'step':step+1,**state})
                if terminated.any():break
            result={'case':name,'physics_config':env.physics_config,'simulation_seconds':(step+1)*.02,
                'max_box_bottom_height':maximum,'max_arm_speed_rad_s':speed,'longest_supported_above_8cm_seconds':best_held,
                'terminated':bool(terminated.any()),'self_contact_recent':np.any(env.self_collision_history[0],axis=0).tolist() if env.self_collision_history[0] else [False,False],
                'final_physics':env.state_summary(),'paper_reproduced':False,
                'scope':'동일 seed·원본 정책의 단일 정지 명령 대조. box_bottom_height는 box 원점 z이며 회전 시 최저 모서리 높이와 다르다. 포트 물리의 설정 일치 검증이며 논문 성능 재현은 아님.'}
            atomic_json(directory/'result.json',result);atomic_json(directory/'trace.json',trace);cases.append(result)
        finally:env.close()
    atomic_json(root/'comparison.json',cases);print(json.dumps(cases,ensure_ascii=False))


if __name__=='__main__':main()
