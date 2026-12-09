"""python -m decplm_mujoco.cli {verify,eval,train} --backend ttnn"""
import argparse
import fcntl
from pathlib import Path
import sys
import traceback
from .paths import OUTPUTS
from .report import Reporter,atomic_json


def parser():
    p=argparse.ArgumentParser(description='decPLM MuJoCo / Tenstorrent training and evaluation')
    p.add_argument('command',choices=['verify','eval','train'])
    p.add_argument('--backend',choices=['cpu','ttnn','tt-xla'],default='ttnn')
    p.add_argument('--device-id',type=int,default=0)
    p.add_argument('--native-matmul',action='store_true',help='Experiment: use native TF32 GEMM instead of compensated FP32 SFPU')
    p.add_argument('--num-envs',type=int,default=4);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--no-low-noise',action='store_true')
    p.add_argument('--steps',type=int,default=250);p.add_argument('--render',action='store_true')
    p.add_argument('--render-every',type=int,default=5,help='Capture every N control steps; default10FPS')
    p.add_argument('--vx',type=float,default=0);p.add_argument('--vy',type=float,default=0);p.add_argument('--wz',type=float,default=0);p.add_argument('--height',type=float,default=.2)
    p.add_argument('--iterations',type=int,default=3);p.add_argument('--rollout-steps',type=int,default=24)
    p.add_argument('--epochs',type=int,default=5);p.add_argument('--minibatches',type=int,default=4)
    p.add_argument('--learning-rate',type=float,default=None,help='생략하면 체크포인트의 학습률을 사용');p.add_argument('--checkpoint-every',type=int,default=10)
    p.add_argument('--optimizer-mode',choices=['checkpoint','fresh'],default='checkpoint',help='기본값은 체크포인트 Adam 상태 복원')
    p.add_argument('--reward-profile',choices=['finetune','finetune_plus_configured_constellation'],default='finetune',help='추가 constellation 항은 별도 명시 프로필이며 논문 보상 동등성은 미검증')
    p.add_argument('--physics-engine',choices=['mujoco','physx'],default='mujoco',help='physx는 독립 CPU PhysX이며 원본 Isaac Lab 동등성은 미검증')
    p.add_argument('--episode-seconds',type=float,default=15.,help='공개 finetune 기본15초. 논문 평가는 별도14초 프로토콜 사용')
    p.add_argument('--no-random-initial-episode-length',action='store_true',help='진단용: 원본 runner의 최초 episode counter 무작위화 비활성화')
    p.add_argument('--eval-every',type=int,default=0,help='학습 중 평가 주기; 0이면 사용하지 않음')
    p.add_argument('--eval-steps',type=int,default=750,help='중간 평가의 제어 스텝 수')
    return p


def main():
    p=parser();args=p.parse_args()
    for name in ['num_envs','steps','iterations','rollout_steps','epochs','minibatches','checkpoint_every','render_every']:
        if getattr(args,name)<1:p.error(f'--{name.replace("_","-")} must be positive')
    if args.minibatches>args.num_envs*2*args.rollout_steps:p.error('minibatches exceeds rollout samples')
    if args.eval_every<0 or args.eval_steps<1:p.error('평가 주기는 0 이상, 평가 스텝은 양수여야 합니다')
    if args.episode_seconds<=0:p.error('episode 시간은 양수여야 합니다')
    output=args.output_dir or OUTPUTS/{'verify':'verification','eval':'evaluation','train':'training'}[args.command]
    reporter=Reporter(output,args.command,args.backend)
    reporter.progress('실행 준비')
    lock=None;backend=None
    try:
        if args.backend!='cpu':
            reporter.progress('NPU 장치 잠금 대기')
            lock=(OUTPUTS/f'chip-{args.device_id}.lock').open('w')
            fcntl.flock(lock,fcntl.LOCK_EX)
        from .backend import Backend
        backend=Backend(args.backend,args.device_id,accurate=not args.native_matmul)
        if args.command=='verify':
            from .verify import verify
            verify(args,backend,reporter)
        elif args.command=='eval':
            from .evaluate import evaluate
            evaluate(args,backend,reporter)
        else:
            from .train import train
            train(args,backend,reporter)
    except KeyboardInterrupt:
        atomic_json(reporter.directory/'status.json',{'status':'stopped','phase':'stopped'});return 130
    except Exception as error:
        traceback.print_exc()
        atomic_json(reporter.directory/'status.json',{'status':'failed','phase':str(error),'error_type':type(error).__name__})
        return 1
    finally:
        if backend is not None: backend.close()
        if lock is not None: lock.close()
    return 0


if __name__=='__main__':sys.exit(main())
