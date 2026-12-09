"""같은 PhysX 인스턴스에서 반복 reset의 실제 상태·startup 물성·시간/잡음 이력을 검사한다."""
import json
import numpy as np
import torch
from ..physx_training_env import PhysXTrainingEnv
from ..policy import load_policy,load_locomotion
from ..paths import OUTPUTS
from ..report import atomic_json


def main():
    torch.set_num_threads(1);root=OUTPUTS/'reproduction/physx_training_reset';root.mkdir(exist_ok=True)
    actor=load_policy().actor;lower=load_locomotion();cases=[]
    for randomized in [False,True]:
        env=None;episodes=[]
        try:
            env=PhysXTrainingEnv(seed=42,command=[0,0,0,.2],episode_seconds=.12,
                randomize_resets=randomized,domain_randomization=randomized,
                low_noise=False,high_noise='released_finetune' if randomized else 'none',
                scene_path=OUTPUTS/'reproduction/physx_reference/scene-evaluation-material-v2-2kg.usdc')
            native_id=id(env.physx);mass=env.physics_config['payload_startup_mass_kg']
            material=env._read(env.Kind.ARTICULATION_LINK,'staticFriction')
            for episode in range(4):
                if episode:observations,_=env.reset([0])
                else:observations,_=env.observations()
                assert id(env.physx)==native_id
                assert env.episode_steps[0]==0 and env.elapsed[0]==0
                assert not env.contact_history[0] and not env.self_collision_history[0]
                assert not env.previous_contact_quat.any() and not env.previous_contact_pos.any()
                assert not env.upper_actions.any() and not env.lower_actions.any()
                assert env.native_reward_state is None and not env.randomization.forces
                actual_mass=float(env._read(env.Kind.RIGID_BODY,'mass')['/World/Payload'])
                assert abs(actual_mass-mass)<2e-5
                current_material=env._read(env.Kind.ARTICULATION_LINK,'staticFriction')
                assert all(np.array_equal(material[p],current_material[p]) for p in material)
                # 실제 엔진 link pose와 순기구학 모델도 reset 직후 대조한다.
                max_link_error=0.
                for path,position in env._read(env.Kind.ARTICULATION_LINK,'position').items():
                    a=int(path.split('/')[2].split('_')[-1]);name=path.split('/')[-1]
                    try:body=env.model.body(f'robot{a}/{name}').id
                    except KeyError:continue
                    max_link_error=max(max_link_error,float(np.max(np.abs(env.data[0].xpos[body]-position))))
                if max_link_error>1e-5:raise RuntimeError(f'reset 후 native link pose가 동기화되지 않음: {max_link_error}')
                # 같은 step을 두 번 읽어도 잡음이 바뀌지 않아야 한다.
                again,_=env.observations();assert np.array_equal(again,observations)
                for step in range(6):
                    with torch.no_grad():actions=actor(torch.from_numpy(observations.reshape(-1,52))).numpy()
                    def low_fn(x):
                        with torch.no_grad():return lower(torch.from_numpy(x.reshape(-1,45))).numpy()
                    observations,_,reward,terminated,truncated,_=env.step(actions,low_fn)
                    assert np.isfinite(reward).all()
                    if terminated.any() or truncated.any():break
                episodes.append({'episode':episode,'actual_steps':step+1,'terminated':bool(terminated.any()),
                    'timeout':bool(truncated.any()),'startup_mass_kg':actual_mass,'max_native_link_position_error_after_reset_m':max_link_error,
                    'event_clock_at_start_s':env.reset_audits[-1]['continuous_event_clock_seconds'],
                    'physics':env.state_summary(),'reset_audit':env.reset_audits[-1]})
                # pending 외력도 다음 reset에서 지우는지 검사한다.
                env.randomization.forces['/World/Payload']=np.ones(3)
            before=env._episode_index;env.reset([]);assert env._episode_index==before
            cases.append({'randomized':randomized,'same_native_instance':True,'episodes':episodes,'passed':True,
                'physics_config':env.physics_config})
        except BaseException as error:
            atomic_json(root/'failure.json',{'randomized':randomized,'type':type(error).__name__,'error':str(error)});raise
        finally:
            if env is not None:env.close()
    result={'passed':True,'cases':cases,'paper_reproduced':False,
        'scope':'동일 엔진 인스턴스의 native root/joint/payload reset·startup 물성 보존·이력/잡음 초기화. 전체 보상·센서·원본 환경 및 논문 성능 동등성은 미검증.'}
    atomic_json(root/'result.json',result);print(json.dumps({'passed':True,'episodes':[len(c['episodes']) for c in cases]},ensure_ascii=False))


if __name__=='__main__':main()
