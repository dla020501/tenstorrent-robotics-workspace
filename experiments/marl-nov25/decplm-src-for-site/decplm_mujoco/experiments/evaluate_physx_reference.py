"""독립 CPU PhysX에서 공개 정책의 원본 USD 제어를 기록한다.

단일 seed·고정 명령의 진단이다. 논문의 500 episode 성능 재현으로 표시하지 않는다.
"""
import argparse
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from ..backend import Backend
from ..physx_reference_env import PhysXReferenceEnv,Kind
from ..policy import load_policy,load_locomotion
from ..paths import OUTPUTS
from ..report import atomic_json
from ..evaluation_protocol import CommandSchedule,NOISE_PROFILES,tracking_summary


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path,default=OUTPUTS/'reproduction/physx_reference/scene-task-nominal.usda')
    parser.add_argument('--output',type=Path,default=OUTPUTS/'reproduction/physx_reference/evaluation-task-nominal')
    parser.add_argument('--seconds',type=float,default=15.)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--backend',choices=['cpu','ttnn','tt-xla'],default='cpu')
    parser.add_argument('--device-id',type=int,default=0)
    parser.add_argument('--no-low-noise',action='store_true')
    parser.add_argument('--no-render',action='store_true',help='진단은 실제 상태만 저장하고 영상은 별도 프로세스에서 만듭니다.')
    parser.add_argument('--high-noise',choices=NOISE_PROFILES,default='none')
    parser.add_argument('--pose-mode',choices=['continuous','initial_2s'],default='continuous')
    parser.add_argument('--domain-randomization',action='store_true')
    parser.add_argument('--initial-jitter',action='store_true')
    parser.add_argument('--monitor-collisions',action='store_true')
    parser.add_argument('--random-commands',action='store_true')
    parser.add_argument('--command',type=float,nargs=4,default=[0,0,0,.2])
    parser.add_argument('--move-after',type=float,default=0.,help='이 시각까지 평면 이동·회전 명령만 0으로 유지합니다. 높이 명령은 처음부터 전달합니다.')
    args=parser.parse_args()
    if args.seconds<=0:parser.error('--seconds는 양수여야 합니다.')
    return args


def run_episode(args,predict_actor,predict_lower,statistics,parameter_devices):
    """단일 프로세스와 NPU 추론 서버가 같은 환경·명령·측정을 사용한다."""
    start=time.perf_counter()
    directory=args.output;directory.mkdir(parents=True,exist_ok=True)
    env=PhysXReferenceEnv(seed=args.seed,command=args.command,low_noise=not args.no_low_noise,scene_path=args.scene,
        high_noise=args.high_noise,pose_mode=args.pose_mode,domain_randomization=args.domain_randomization,
        initial_jitter=args.initial_jitter,monitor_collisions=args.monitor_collisions)
    trace=[];qpos=[];writer=None;render_error=None;actor_inputs=[];actor_outputs=[];lower_inputs=[];lower_outputs=[]
    schedule=CommandSchedule(args.seed,None if args.random_commands else args.command,args.move_after)
    env.episode_seconds=args.seconds
    kin_error=0.;maximum_height=0.;steps=0;heights=[];measurements=[]
    try:
        import imageio.v2 as imageio
        try:
            if not args.no_render:writer=imageio.get_writer(directory/'evaluation.mp4',fps=10,codec='libx264',quality=7,macro_block_size=2)
        except Exception as error:render_error=str(error)
        actor,_=env.observations()
        for step in range(round(args.seconds/.02)):
            # 이동 전 대기 여부도 결과에 남겨 서로 다른 명령 스케줄을 숨기지 않는다.
            env.command[0]=schedule.at(step*.02)
            actor,_=env.observations()
            actor_inputs.append(actor.copy())
            actions=np.asarray(predict_actor(actor.reshape(-1,52)),dtype=np.float32)
            actor_outputs.append(actions.copy())
            def lower_fn(x):
                lower_inputs.append(x.copy())
                out=np.asarray(predict_lower(x.reshape(-1,45)),dtype=np.float32)
                lower_outputs.append(out.copy());return out
            actor,_,reward,terminated,_,_=env.step(actions,lower_fn)
            if any(statistics()['xla_cpu_fallback_counters'].values()):
                raise RuntimeError('NPU 추론 중 CPU fallback이 발생해 평가를 중단합니다.')
            steps=step+1;maximum_height=max(maximum_height,env.state_summary()['box_bottom_height'])
            heights.append(env.state_summary()['box_bottom_height'])
            measurements.append({'time':steps*.02,'box_bottom_height':heights[-1],
                                 'box_xy':env.data[0].xpos[env.box_id,:2].tolist(),
                                 'box_quaternion_wxyz':env.data[0].xquat[env.box_id].tolist(),
                                 'box_linear_velocity_world':env._read(Kind.RIGID_BODY,'linearVelocity')['/World/Payload'],
                                 'box_angular_velocity_world':env._read(Kind.RIGID_BODY,'angularVelocity')['/World/Payload'],
                                 'command':env.command[0].tolist(),'failure_flags':env.failure_flags})
            if step%10==0:
                actual=env._read(Kind.ARTICULATION_LINK,'position')
                for path,pos in actual.items():
                    agent=int(path.split('/')[2].split('_')[-1]);name=path.split('/')[-1]
                    try:shadow=env.data[0].xpos[env.model.body(f'robot{agent}/{name}').id]
                    except KeyError:continue
                    kin_error=max(kin_error,float(np.max(np.abs(shadow-pos))))
                point={'step':steps,'mean_reward':float(reward.mean()),**env.state_summary()};trace.append(point)
                print(point,flush=True)
            if step%5==0:
                qpos.append(env.data[0].qpos.copy())
                if writer is not None:
                    try:writer.append_data(env.render())
                    except Exception as error:render_error=str(error);writer.close();writer=None
            if terminated.any():break
        result={'engine':'CPU ovphysx 0.6.3','policy':'original_pretrained','seed':args.seed,'steps':steps,'simulation_seconds':steps*.02,
                'backend':args.backend,'backend_statistics':statistics(),
                'inference_parameter_devices':parameter_devices,
                'simulation_device':'cpu','training_performed':False,'high_observation_noise':args.high_noise!='none','dynamics_randomization':args.domain_randomization,
                'observation_profile':env.actor_observation.describe(),'randomization_audit':'randomization.json',
                'initial_jitter':args.initial_jitter,'collision_monitor_enabled':args.monitor_collisions,
                'robot_failure':any(env.failure_flags['fall']) or any(env.failure_flags['self_collision']),
                'termination_reasons':env.failure_flags,'reward_matches_isaaclab':False,
                'scene':str(args.scene.resolve()),'scene_sha256':hashlib.sha256(args.scene.read_bytes()).hexdigest(),
                'low_noise':not args.no_low_noise,'command':args.command,'max_box_bottom_height':maximum_height,'max_physx_vs_shadow_body_position_error_m':kin_error,
                'move_after_seconds':args.move_after,
                'random_commands':args.random_commands,'command_events':schedule.events,
                'tracking':tracking_summary(measurements),
                'last_5_seconds_height':{'mean':float(np.mean(heights[-250:])),'min':float(np.min(heights[-250:])),'max':float(np.max(heights[-250:]))},
                'final_physics':env.state_summary(),'video':'evaluation.mp4' if render_error is None and not args.no_render else None,'render_error':render_error,
                'wall_seconds':time.perf_counter()-start,'paper_reproduced':False,
                'limitations':['독립 CPU PhysX와 원본 Isaac Lab은 엔진 버전과 이벤트 시스템이 다릅니다.','한 episode의 진단이며 논문 500 episode 평가가 아닙니다.','노이즈는 선택한 배포 코드의 uniform/Quaternion 방식입니다. 논문 Gaussian 표준편차·정책 변형·드롭 기준은 미확인입니다.','실제 적용한 무작위화 범위와 읽기 대조는 randomization.json에 기록합니다.','debug reward는 MuJoCo 포트 수식이며 원본 reward 정합성은 미검증입니다.','영상은 PhysX의 실제 상태를 MuJoCo 순기구학 장면으로 렌더링합니다.']}
        atomic_json(directory/'result.json',result);atomic_json(directory/'trace.json',trace)
        atomic_json(directory/'measurements.json',measurements)
        atomic_json(directory/'randomization.json',env.randomization.audit)
        np.savez_compressed(directory/'state.npz',qpos=np.array(qpos))
        np.savez_compressed(directory/'policy_io.npz',actor_inputs=np.asarray(actor_inputs),actor_outputs=np.asarray(actor_outputs),
                            lower_inputs=np.asarray(lower_inputs),lower_outputs=np.asarray(lower_outputs))
        print(result,flush=True)
        return result
    finally:
        if writer is not None:writer.close()
        env.close()


def main():
    args=parse_args();torch.set_num_threads(1)
    backend=Backend(args.backend,device_id=args.device_id)
    try:
        policy=backend.prepare(load_policy());lower=backend.prepare(load_locomotion())
        return run_episode(args,lambda x:backend.predict(policy.actor,torch.from_numpy(x)).numpy(),
            lambda x:backend.predict(lower,torch.from_numpy(x)).numpy(),backend.statistics,
            {name:str(p.device) for name,p in policy.actor.named_parameters()})
    finally:
        backend.close()
if __name__=='__main__':main()
