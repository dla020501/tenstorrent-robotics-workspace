"""같은 rollout으로 초기 optimizer 설정이 정책 이동량에 미치는 영향을 대조한다."""
import copy
import numpy as np
import torch
from ..backend import Backend
from ..env import MuJoCoVectorEnv
from ..policy import load_policy,load_locomotion
from ..paths import HIGH_CHECKPOINT,OUTPUTS
from ..report import Reporter,atomic_json
from ..train import collect_rollout,ppo_loss


def main():
    torch.set_num_threads(1);torch.manual_seed(42)
    directory=OUTPUTS/'reproduction/initial_optimizer_diagnosis'
    reporter=Reporter(directory,'diagnose','cpu');backend=Backend('cpu')
    rng=np.random.default_rng(42)
    env=MuJoCoVectorEnv(4,42,training=True)
    try:rollout,*_=collect_rollout(env,load_policy(),load_locomotion(),backend,24,env.observations(),rng,reporter)
    finally:env.close()
    order=[part for _ in range(5) for part in np.array_split(rng.permutation(len(rollout['obs'])),4)]
    checkpoint=torch.load(HIGH_CHECKPOINT,map_location='cpu',weights_only=True)
    checkpoint_lr=checkpoint['optimizer_state_dict']['param_groups'][0]['lr']
    reports=[]
    for mode in ['previous_fresh_1e-3','fresh_checkpoint_lr','restore_optimizer_and_lr']:
        policy=load_policy();optimizer=torch.optim.Adam(policy.parameters(),lr=1e-3 if mode=='previous_fresh_1e-3' else checkpoint_lr)
        if mode=='restore_optimizer_and_lr':optimizer.load_state_dict(copy.deepcopy(checkpoint['optimizer_state_dict']))
        steps=[]
        for index,ids in enumerate(order):
            batch=tuple(rollout[name][ids] for name in ['obs','critic','actions','logprob','value','returns','advantage'])
            optimizer.zero_grad(set_to_none=True);loss,_=ppo_loss(policy,batch)
            old_mu,old_std=rollout['mu'][ids],rollout['std'][ids]
            mu,std=policy._ppo_mean,policy._ppo_std
            kl=(torch.log(std/old_std+1e-5)+(old_std.square()+(old_mu-mu).square())/(2*std.square())-.5).sum(-1).mean().item()
            lr=optimizer.param_groups[0]['lr']
            if kl>.02:lr=max(1e-5,lr/1.5)
            elif 0<kl<.005:lr=min(.01,lr*1.5)
            for group in optimizer.param_groups:group['lr']=lr
            loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1.);optimizer.step()
            steps.append({'update':index+1,'kl_before_update':kl,'learning_rate':lr,'loss':loss.item()})
        with torch.no_grad():
            dist=policy.distribution(rollout['obs']);old_mu,old_std=rollout['mu'],rollout['std']
            final_kl=(torch.log(dist.stddev/old_std+1e-5)+(old_std.square()+(old_mu-dist.mean).square())/(2*dist.stddev.square())-.5).sum(-1).mean().item()
        reports.append({'mode':mode,'mean_update_kl':float(np.mean([s['kl_before_update'] for s in steps])),'final_rollout_kl':final_kl,'updates':steps})
    result={'seed':42,'num_envs':4,'rollout_steps':24,'samples':len(rollout['obs']),'same_rollout_and_minibatches':True,'checkpoint_lr':checkpoint_lr,'results':reports,'scope':'CPU에서 초기 설정의 영향만 분리한 진단이며 운반 성능 재현 결과가 아닙니다.'}
    atomic_json(directory/'result.json',result)
    print([(r['mode'],r['mean_update_kl'],r['final_rollout_kl']) for r in reports])
if __name__=='__main__':main()
