"""Run identical upstream PPO/GRPO loss functions or OpenVLA full-vocabulary CE using the stock PyTorch action projection."""
import ast,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Callable,Optional
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
import torch_xla
from torch_xla.debug import metrics
from pcie import check
work=Path(__file__).resolve().parent
repos=Path('/data/s2/minseok/vla7')
case,mode=sys.argv[1:3]
torch.manual_seed(7);torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
dev=torch.device('cpu') if mode=='cpu' else torch_xla.device()
def hash_tensor(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def upstream(source,names,scope):
 tree=ast.parse(source.read_text());funcs=[f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name in names]
 assert len(funcs)==len(names)
 for f in funcs:f.decorator_list=[]
 exec(compile(ast.Module(funcs,[]),str(source),'exec'),scope)
 return hashlib.sha256(source.read_bytes()).hexdigest()
fixture=work/'strict/features.pt'
f=torch.load(fixture,weights_only=True)
w=f['w'];x0=f['x'];ids=f['targets'];rw=torch.tensor(f['rewards'],dtype=torch.float32)
r=dict(model=case,mode=mode,device=None if mode=='cpu' else check(),weights_sha256=hash_tensor(w),features_file_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),input_sha256=hash_tensor(x0[0] if case=='OpenVLA' else x0),labels_sha256=hash_tensor(ids[0] if case=='OpenVLA' else ids),rewards=rw.tolist(),upstream_files={},dtype='float32',seed=7,scope='Frozen released OpenVLA backbone and exact recorded LIBERO features; one offline update, not full VLA or native online training.')
if mode!='cpu':metrics.clear_all()
par=None
stage='inputs'
try:
 if case=='OpenVLA':
  base=repos/'downloads/openvla-7b-finetuned-libero-spatial'
  km=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'];key=next(k for k in km if k.endswith('lm_head.weight'))
  with safe_open(base/km[key],framework='pt') as h:full=h.get_tensor(key).float()
  assert torch.equal(w,full[31744:32000]);x=x0[0];target=ids[0].to(dev)+31744
  frozen=F.linear(x,full).detach();lo,hi=frozen[:,:31744].contiguous().to(dev),frozen[:,32000:].contiguous().to(dev);x=x.to(dev)
  par=nn.Parameter(w.clone().to(dev))
  def logits():return torch.cat([lo,F.linear(x,par),hi],1)
  def lossfn():return F.cross_entropy(logits(),target)
  stage='native F.linear, concat, cross_entropy';pred=logits();loss=F.cross_entropy(pred,target)
  r['loss_before']=loss.item();r['tokens_before']=pred.argmax(-1).cpu().tolist();r['shape']=[7,32064]
  stage='autograd, SGD';loss.backward();r['grad_norm']=par.grad.norm().item();opt=torch.optim.SGD([par],lr=1.e-4);opt.step()
  stage='post-update objective';r['loss_after']=lossfn().item()
 else:
  ctx={'torch':torch,'np':np,'nn':nn,'Optional':Optional,'Callable':Callable,'defaultdict':defaultdict}
  rl4=repos/'src/RL4VLA/SimplerEnv/simpler_env/policies/openvla/openvla_train.py'
  ver=repos/'src/VLA-RFT/train/verl/verl'
  ri=repos/'src/RLinf/rlinf'
  vf={'torch':torch}
  upstream(ver/'utils/torch_functional.py',['masked_mean'],vf);ctx['verl_F']=SimpleNamespace(masked_mean=vf['masked_mean'])
  upstream(ver/'trainer/ppo/core_algos.py',['compute_grpo_outcome_advantage'],ctx)
  mask=torch.ones_like(ids,dtype=torch.bool);rewards=torch.zeros_like(ids,dtype=torch.float32);rewards[:,-1]=rw
  adv,_=ctx['compute_grpo_outcome_advantage'](rewards,mask.float(),np.array([0,0,1,1,2,2]))
  old=F.linear(x0,w).log_softmax(-1).gather(-1,ids[...,None]).squeeze(-1)
  x=x0.to(dev);targets=ids.to(dev);maskd=mask.to(dev);oldd=old.to(dev);advd=adv.to(dev)
  par=nn.Parameter(w.clone().to(dev));critic=nn.Linear(4096,1).to(dev);nn.init.zeros_(critic.weight);nn.init.zeros_(critic.bias)
  popt=torch.optim.SGD([par],lr=1e-5);vopt=torch.optim.SGD(critic.parameters(),lr=1e-5)
  def terms():
   ll=F.linear(x,par).log_softmax(-1)
   return ll.gather(-1,targets.unsqueeze(-1)).squeeze(-1),-(ll*ll.exp()).sum(-1),critic(x[:,-1])
  stage='native linear/log_softmax/token choice'
  with torch.no_grad():
   scores=F.linear(x,par);r['tokens_before']=scores.argmax(-1).cpu().tolist();r['shape']=list(scores.shape)
  if case=='RL4VLA':
   r['upstream_files'][str(rl4.relative_to(repos))]=upstream(rl4,['train_ppo_step','huber_loss'],ctx)
   class Policy:
    def evaluate_actions(self,obs,actions):
     lp,ent,v=terms();return lp.sum(1,keepdim=True),ent.mean(1,keepdim=True),v
   p=Policy();p.params_vla=[par];p.params_vh=list(critic.parameters());p.vla_optimizer=popt;p.vh_optimizer=vopt
   trainer=SimpleNamespace(tpdv={'device':dev,'dtype':torch.float32},tpdv_vn={'device':dev,'dtype':torch.float32},ppo_clip=.2,ppo_huber_delta=1.,ppo_entropy_coef=.01,ppo_grad_norm=1.,args=SimpleNamespace(alg_gradient_accum=1),policy=p)
   data=(np.arange(6)[:,None],['libero']*6,ids.numpy(),np.zeros((6,1),'f'),rw[:,None].numpy(),np.ones((6,1),'f'),old.sum(1,keepdim=True).numpy(),adv[:,:1].numpy())
   stage='upstream train_ppo_step including autograd, clip, SGD and metrics'
   info=ctx['train_ppo_step'](trainer,0,1,data);r['loss_before']=info['loss'];r['grad_norm']=info['grad_norm']
  else:
   lp,_,_=terms()
   if case=='VLA-RFT':
    path=ver/'trainer/ppo/core_algos.py';r['upstream_files'][str(path.relative_to(repos))]=upstream(path,['compute_policy_loss','agg_loss'],ctx)
    def objective(lp):return ctx['compute_policy_loss'](oldd,lp,advd,maskd.float(),cliprange=.2)[0]
   else:
    path=ri/'utils/utils.py';r['upstream_files'][str(path.relative_to(repos))]=upstream(path,['_reduce_sum','_reduce_mean','masked_mean'],ctx)
    path=ri/'algorithms/losses.py';r['upstream_files'][str(path.relative_to(repos))]=upstream(path,['compute_ppo_actor_loss','compute_grpo_actor_loss_fn'],ctx)
    def objective(lp):return ctx['compute_grpo_actor_loss_fn'](logprobs=lp,old_logprobs=oldd,clip_ratio_low=.2,clip_ratio_high=.2,advantages=advd,loss_mask=maskd)[0]
   stage='upstream loss';loss=objective(lp);r['loss_before']=loss.item()
   stage='autograd, SGD';loss.backward();r['grad_norm']=par.grad.norm().item();popt.step()
   stage='post-update objective';r['loss_after']=objective(terms()[0]).item()
 stage='final weight comparison';new=par.detach().cpu();initial=w
 r.update(status='executed',changed=int((new!=initial).sum()),delta_max=(new-initial).abs().max().item(),weight_sha256_after=hash_tensor(new),all_finite=bool(new.isfinite().all()) and np.isfinite(float(r['loss_before'])).item() and np.isfinite(float(r['grad_norm'])).item())
 if mode=='cpu':torch.save(new,work/(case+'-reference.pt'))
 else:
  ref=torch.load(work/(case+'-reference.pt'),weights_only=True)
  r.update(max_abs_to_native_cpu=(ref-new).abs().max().item(),mae_to_native_cpu=(ref-new).abs().mean().item())
except Exception as err:
 r.update(status='error',stage=stage,error_type=type(err).__name__,error=str(err)[:2500])
if mode!='cpu':r.update(device_after=check(),fallback_ops=metrics.executed_fallback_ops(),fallback={k:metrics.counter_value(k) for k in metrics.counter_names() if k.startswith('aten::') and metrics.counter_value(k)})
for key in ('grad_norm','loss_before','loss_after'):
 if key in r:r[key]=float(r[key])
(work/(case+'-'+mode+'.json')).write_text(json.dumps(r,indent=2));print({k:r.get(k) for k in ['model','mode','status','stage','loss_before','grad_norm','max_abs_to_native_cpu','error','fallback']})
