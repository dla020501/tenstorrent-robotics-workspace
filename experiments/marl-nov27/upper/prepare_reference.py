"""Export the original OpenRL batch, model and optimizer, and observe the author's ten Adam updates."""
from pathlib import Path
import hashlib,json
import torch
from openrl.algorithms.ppo import PPOAlgorithm
from upper_ppo import prepare_batch
from upper_rollout import UPPER,load_checkpoint

root=Path(__file__).resolve().parent
def flatten(xs):
    return torch.cat([x.detach().cpu().reshape(-1) for x in xs]).clone()

def snapshot(m,k):
    params=[(name,p) for name,p in m.models[k].named_parameters() if p.requires_grad]
    opt=m.optimizers[k]
    return dict(names=[name for name,p in params],shapes=[p.shape for name,p in params],
                weights=flatten(p for _,p in params),first=flatten(opt.state[p]['exp_avg'] for _,p in params),
                second=flatten(opt.state[p]['exp_avg_sq'] for _,p in params),
                steps=[float(opt.state[p]['step'].item()) for _,p in params],
                grads=flatten(p.grad for _,p in params) if all(p.grad is not None for _,p in params) else None)

def main():
    torch.set_num_threads(1)
    m=load_checkpoint(UPPER)
    files=[root/'native_upper'/f'collect_cpu_released_{x}.npz' for x in (11,12)]
    s=prepare_batch(m,files)
    sample_sha=hashlib.sha256(b''.join(v.numpy().tobytes() for v in s if v is not None)).hexdigest()
    v=m.models['critic'].value_normalizer
    b=dict(obs=s[0],actions=s[4],vprev=s[5],returns=s[6],oldlog=s[9],advantages=s[10],sample_sha256=sample_sha,
           policy=snapshot(m,'policy'),critic=snapshot(m,'critic'),norm={k:getattr(v,k).detach().cpu().clone() for k in ('running_mean','running_mean_sq','debiasing_term')},
           norm_beta=v.beta,norm_epsilon=v.epsilon,coef={k:getattr(m.cfg,k) for k in ['huber_delta','entropy_coef','clip_param','value_loss_coef','max_grad_norm']})
    for k in ('policy','critic'):
        opts=m.optimizers[k].param_groups[0]
        b[k]['adam']={key:opts[key] for key in ['betas','eps','lr','weight_decay','amsgrad']}
    torch.save(b,root/'input.pt')
    algo=PPOAlgorithm(m.cfg,m,1,'cpu')
    algo.prep_training()
    gold=[]
    for i in range(10):
        losses=algo.ppo_update(s)
        gold.append(dict(policy=snapshot(m,'policy'),critic=snapshot(m,'critic'),
                    values=[float(x.detach().mean()) for x in losses],
                    norm={k:getattr(v,k).detach().cpu().clone() for k in ('running_mean','running_mean_sq','debiasing_term')}))
    torch.save(gold,root/'author_updates.pt')
    print(sample_sha,b['norm'],b['coef'])
    for k in ['policy','critic']:
        print(k,b[k]['names'],b[k]['shapes'],b[k]['steps'],b[k]['adam'])
    torch.save({k:m.models[k].state_dict() for k in m.models},root/'author_control.pt')
if __name__=='__main__':main()
