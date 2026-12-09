"""실제 PhysX 보상 rollout으로 CPU PPO 한 번을 검증하고 NPU 수치 대조 입력을 보존한다.

episode 종료/reset을 포함하지 않는 짧은 진단이다. 장기 native 학습이나 논문
성능 검증 결과로 표시하지 않는다. 다음 NPU 대조도 정확히 같은 rollout을 쓴다.
"""
import hashlib
import time
import numpy as np
import torch
from ..backend import Backend
from ..physx_reward_env import PhysXRewardEnv
from ..policy import load_policy,load_locomotion
from ..training_init import build_optimizer
from ..train import collect_rollout,ppo_loss,cpu_tree
from ..paths import OUTPUTS,HIGH_CHECKPOINT
from ..report import Reporter,atomic_json


class NativeReporter(Reporter):
    def progress(self,phase,*args,**kwargs):
        super().progress(phase.replace('MuJoCo rollout / NPU 정책 추론','CPU PhysX rollout / CPU 기준 정책'),*args,**kwargs)


def main():
    torch.set_num_threads(1);torch.manual_seed(42);started=time.perf_counter()
    output=OUTPUTS/'reproduction/native_ppo_reference';output.mkdir(exist_ok=True)
    reporter=NativeReporter(output,'native_ppo_probe','cpu');backend=Backend('cpu',0);env=None
    try:
        policy=load_policy();lower=load_locomotion()
        optimizer,initialization=build_optimizer(policy)
        before=cpu_tree(policy.state_dict())
        env=PhysXRewardEnv(seed=42,command=[0.,0.,0.,.2],low_noise=True,high_noise='released_finetune',
            domain_randomization=True,initial_jitter=True,monitor_collisions=True,
            scene_path=OUTPUTS/'reproduction/physx_reference/scene-evaluation-material-v2-2kg.usdc')
        rollout,_,reward,terms,episodes=collect_rollout(env,policy,lower,backend,24,env.observations(),np.random.default_rng(42),reporter)
        if episodes:raise RuntimeError('이 짧은 진단에서 episode 종료/reset이 발생했습니다.')
        torch.save({'rollout':rollout,'initialization':initialization,'source_checkpoint_sha256':hashlib.sha256(HIGH_CHECKPOINT.read_bytes()).hexdigest()},output/'rollout.pt')
        fields=['obs','critic','actions','logprob','value','returns','advantage']
        optimizer.zero_grad(set_to_none=True);loss,components=ppo_loss(policy,tuple(rollout[name] for name in fields));loss.backward()
        raw_gradients={name:p.grad.detach().clone() for name,p in policy.named_parameters()}
        norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
        clipped_gradients={name:p.grad.detach().clone() for name,p in policy.named_parameters()}
        optimizer.step()
        final=cpu_tree(policy.state_dict());change=max(float((final[k]-before[k]).abs().max()) for k in before)
        finite=bool(torch.isfinite(loss) and torch.isfinite(norm) and all(torch.isfinite(v).all() for v in final.values()))
        torch.save({'model_state_dict':final,'optimizer_state_dict':cpu_tree(optimizer.state_dict()),'raw_gradients':raw_gradients,
            'clipped_gradients':clipped_gradients,'source_loss':loss.detach().clone()},output/'cpu_update.pt')
        result={'passed':finite and change>0.,'initialization':initialization,'physics':env.physics_config,
            'rollout_control_steps':24,'rollout_samples':int(rollout['obs'].shape[0]),'simulation_seconds':.48,'episode_resets':episodes,
            'mean_reward':reward,'reward_terms':terms,'loss':float(loss.detach()),'gradient_norm':float(norm),
            'loss_components':{k:float(v.detach()) for k,v in components.items()},'weights_changed_max_abs':change,
            'finite':finite,'optimizer_updates':1,'learning_rate':optimizer.param_groups[0]['lr'],
            'rollout_sha256':hashlib.sha256((output/'rollout.pt').read_bytes()).hexdigest(),
            'source_checkpoint_sha256':hashlib.sha256(HIGH_CHECKPOINT.read_bytes()).hexdigest(),
            'native_reward_input_source':'/artifacts/reproduction/physx_reward_inputs/result.json',
            'wall_seconds':time.perf_counter()-started,'training_performed':True,'training_device':'cpu',
            'paper_reproduced':False,'long_training_ready':False,
            'scope':'공개 가중치·Adam에서 실제 native 상태/보상으로 단일 CPU update. 학습 reset·병렬 환경·전체 보상 및 성능 재현은 미검증.'}
        reporter.finish(result,'completed' if result['passed'] else 'failed')
        if not result['passed']:raise RuntimeError('실제 PhysX rollout 기반 PPO update 진단 실패')
    except BaseException as error:
        atomic_json(output/'failure.json',{'type':type(error).__name__,'error':str(error)});raise
    finally:
        if env is not None:env.close()
        backend.close()


if __name__=='__main__':main()
