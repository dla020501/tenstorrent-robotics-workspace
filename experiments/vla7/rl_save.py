import ast,json,torch,numpy as np
from collections import defaultdict
from pathlib import Path
from torch import nn
from typing import Callable,Optional
from types import SimpleNamespace
from tt_smolvla.tt_backend import TTBackend,TTLinear
root=Path(__file__).parent.resolve()
def upstream(source,names,scope):
    tree=ast.parse(source.read_text())
    funcs=[f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name in names]
    assert len(funcs)==len(names)
    for f in funcs:f.decorator_list=[]
    exec(compile(ast.Module(funcs,[]),str(source),'exec'),scope)
features=torch.load(root/'downloads/rl-features.pt',weights_only=True,map_location='cpu')
x=features['x'];ids=features['targets'];rew=torch.tensor(features['rewards'])[:,None]
mask=torch.ones_like(ids,dtype=torch.bool)
be=TTBackend(device_ids=[0]);torch.set_num_threads(2)
pi=nn.Linear(4096,256,bias=False);pi.weight.data.copy_(features['w']);pi=TTLinear(pi,be)
critic=nn.Linear(4096,1);nn.init.zeros_(critic.weight);nn.init.zeros_(critic.bias);critic=TTLinear(critic,be)
ctx={'torch':torch,'np':np,'nn':nn,'Optional':Optional,'Callable':Callable,'defaultdict':defaultdict}
r4=root/'src/RL4VLA/SimplerEnv/simpler_env/policies/openvla/openvla_train.py'
upstream(r4,['train_ppo_step','huber_loss'],ctx)
verl=root/'src/VLA-RFT/train/verl/verl'
vf={'torch':torch};upstream(verl/'utils/torch_functional.py',['masked_mean'],vf)
ctx['verl_F']=SimpleNamespace(masked_mean=vf['masked_mean'])
upstream(verl/'trainer/ppo/core_algos.py',['compute_policy_loss','agg_loss','compute_grpo_outcome_advantage'],ctx)
ri=root/'src/RLinf/rlinf'
upstream(ri/'utils/utils.py',['_reduce_sum','_reduce_mean','masked_mean'],ctx)
upstream(ri/'algorithms/losses.py',['compute_ppo_actor_loss','compute_grpo_actor_loss_fn'],ctx)
def logprices():
    logits=pi(x);lp=logits.log_softmax(-1);v=critic(x[:,-1]);return lp.gather(-1,ids[...,None]).squeeze(-1),-(lp*lp.exp()).sum(-1),v
class Policy:
    def evaluate_actions(self,obs,a):
        lp,ent,v=logprices();return lp.sum(1,keepdim=True),ent.mean(1,keepdim=True),v
be.enabled=False
with torch.no_grad():old=logprices()[0].clone()
end_rewards=torch.zeros_like(old);end_rewards[:,-1]=rew[:,0]
adv,_=ctx['compute_grpo_outcome_advantage'](end_rewards,mask.float(),np.array([0,0,1,1,2,2]))
out=Path('/workspace/workspace/outputs/vla7/rl_train_replay.json')
res={'input':'6 teacher-forced LIBERO-spatial action sequences, 3 demonstrations, binary archived rewards at 2 positions each. 256 action-token softmax. Offline optimizer test. No online rollout.','rewards':features['rewards'],'methods':{}}
for method in ['RL4VLA','VLA-RFT','RLinf-VLA']:
    res['methods'][method]={};trained={}
    for mode in ['cpu','tt']:
        be.enabled=mode=='tt'
        with torch.no_grad():pi.weight.copy_(features['w']);critic.weight.zero_();critic.bias.zero_()
        popt=torch.optim.SGD(pi.parameters(),lr=1e-5);vopt=torch.optim.SGD(critic.parameters(),lr=1e-5)
        popt.zero_grad();vopt.zero_grad()
        if method=='RL4VLA':
            p=Policy();p.params_vla=list(pi.parameters());p.params_vh=list(critic.parameters());p.vla_optimizer=popt;p.vh_optimizer=vopt
            trainer=SimpleNamespace(tpdv={'device':'cpu','dtype':torch.float32},tpdv_vn={'device':'cpu','dtype':torch.float32},ppo_clip=.2,ppo_huber_delta=1.,ppo_entropy_coef=.01,ppo_grad_norm=1.,args=SimpleNamespace(alg_gradient_accum=1),policy=p)
            data=(np.arange(6)[:,None],['libero']*6,ids.numpy(),np.zeros((6,1),'f'),rew.numpy(),np.ones((6,1),'f'),old.sum(1,keepdim=True).numpy(),adv[:,:1].numpy())
            info=ctx['train_ppo_step'](trainer,0,1,data);loss=info['loss'];gnorm=info['grad_norm']
        else:
            lp,ent,v=logprices()
            if method=='VLA-RFT':
                l=ctx['compute_policy_loss'](old,lp,adv,mask.float(),cliprange=.2)[0]
            else:
                l,_=ctx['compute_grpo_actor_loss_fn'](logprobs=lp,old_logprobs=old,clip_ratio_low=.2,clip_ratio_high=.2,advantages=adv,loss_mask=mask)
            l.backward();gnorm=pi.weight.grad.norm().item();popt.step();loss=l.item()
        trained[mode]=pi.weight.detach().clone()
        res['methods'][method][mode]={'loss':loss,'gradient_norm':gnorm,'max_actor_update':float((trained[mode]-features['w']).abs().max())}
    torch.save(trained,root/'generated'/('rl-'+method+'.pt'))
    res['methods'][method]['trained_max_parameter_difference']=float((trained['cpu']-trained['tt']).abs().max())
    res['tt_op_counts']=dict(be.counts);out.write_text(json.dumps(res,indent=2));print(method,res['methods'][method],flush=True)
be.close()
