"""One continuation update on the same native PhysX rollouts, targets and restored FP32 Adam moments."""
import ast,hashlib,json,math,sys
from pathlib import Path
import torch,torch_xla
from torch_xla.debug import metrics
from torch.nn import functional as F
from pcie import check
work=Path(__file__).resolve().parent
root=Path('/data/s2/minseok/fp32-nov29');up=root/'upper';dp=root/'decplm'
repo=Path('/workspace/workspace/Decentralized-Pinch-Lift-Move')
sys.path[:0]=[str(up),str(dp/'implementation')]
from decplm_mujoco.policy import load_policy
from decplm_mujoco.backend import AccurateLinear,AccurateELU,replace_linear
from decplm_mujoco.training_init import build_optimizer
from decplm_mujoco.npu_math import gaussian_statistics,mean_fp32,clip_grad_norm_npu
import train_vector as tv
name,mode=sys.argv[1:3]
torch.manual_seed(7);torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
if mode=='guided':torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
dev='cpu' if mode=='cpu' else torch_xla.device()
def flat(vals):return torch.cat([t.detach().cpu().reshape(-1) for t in vals])
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def td(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
r=dict(model=name,arm=mode,device=None if mode=='cpu' else check(),dtype='FP32 tensors',updates=1,scope='Replayed the first optimizer update on recorded PhysX inputs; separate from an online training job.')
if mode!='cpu':metrics.clear_all()
try:
 stage='loading identical frozen batch and pretrained optimizer moments'
 if name=='decPLM':
  high=next((repo/'drail_extensions').glob('**/ectjv07i/model_latest.pt'))
  ref=repo/'outputs/tenstorrent/reproduction/native_ppo_reference'
  src=dp/'implementation/decplm_mujoco/train.py'
  ctx=dict(torch=torch,mean_fp32=mean_fp32,gaussian_statistics=gaussian_statistics)
  tree=ast.parse(src.read_text());exec(compile(ast.Module([s for s in tree.body if isinstance(s,ast.FunctionDef) and s.name=='ppo_loss'],[]),str(src),'exec'),ctx)
  fixture=torch.load(ref/'rollout.pt',weights_only=True)
  assert sha(high)==fixture['source_checkpoint_sha256']
  expected=torch.load(ref/'cpu_update.pt',weights_only=True);batch=tuple(fixture['rollout'][q].to(dev) for q in ['obs','critic','actions','logprob','value','returns','advantage'])
  model=load_policy(high)
  if mode=='guided':
   replace_linear(model,AccurateLinear.from_linear)
   for parent in model.modules():
    for key,child in list(parent.named_children()):
     if isinstance(child,torch.nn.ELU):setattr(parent,key,AccurateELU())
  model._npu_training=mode=='guided';model.to(dev)
  optimizer,_=build_optimizer(model,high)
  initial=flat(model.parameters());r.update(batch_sha256=sha(ref/'rollout.pt'),checkpoint_sha256=sha(high),input_shape=list(batch[0].shape),loss_source_sha256=sha(src))
  stage='forward';loss,_=ctx['ppo_loss'](model,batch);r['loss']=loss.item()
  stage='backward';loss.backward()
  if mode!='cpu':torch_xla.sync(wait=True)
  g=flat(p.grad for p in model.parameters())
  stage='clip gradient and restore-state Adam'
  norm=(clip_grad_norm_npu(model.parameters(),1.,lambda:torch_xla.sync(wait=True)) if mode=='guided' else torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
  r['grad_norm']=norm.item();optimizer.step()
  final=flat(model.parameters());gold=flat(expected['model_state_dict'][k] for k,_ in model.named_parameters())
 else:
  b=torch.load(up/'input.pt',weights_only=True)
  r.update(batch_sha256=sha(up/'input.pt'),rollout_sha256=b['sample_sha256'],input_shape=list(b['obs'].shape),source='Author PPO fixture, released checkpoint with official CPU per-epoch reference; same ported loss recipe for CPU/stock, guided recurrent reductions and analytical linear/norm backward on NPU.')
  if mode!='guided':
   def native_net(x,p):
    x=F.relu(F.linear(x,p[0],p[1]));x=F.layer_norm(x,(64,),p[2],p[3],1e-5)
    x=F.linear(x,p[4],p[5]);x=F.layer_norm(x,(64,),p[6],p[7],1e-5);return F.linear(x,p[8],p[9])
   tv.network=native_net
   tv.vmean=lambda v,dim=None:torch.mean(v,dim)
   tv.vsum=lambda v,dim=None:torch.sum(v,dim)
   class Broadcast:
    @staticmethod
    def apply(x,n):return x.expand(n,-1)
   tv.RepeatChannels=Broadcast
  keys=('policy','critic')
  base={k:b[k]['weights'].to(dev).detach().requires_grad_() for k in keys}
  initial=flat(base.values())
  params={k:tv.unflatten(base[k],b[k]['shapes']) for k in keys}
  normal=tuple(b['norm'][k].to(dev) for k in ('running_mean','running_mean_sq','debiasing_term'))
  target,_=tv.normalize_returns(b['returns'].to(dev),normal,b['norm_beta'],b['norm_epsilon'])
  stage='forward';al,cl,vals=tv.objectives(*[b[k].to(dev) for k in ['obs','actions','oldlog','advantages','vprev']],target,params['policy'],params['critic'],b['coef'])
  r['loss']=(al+cl).item();stage='backward';grads=torch.autograd.grad(al+cl,list(base.values()));g=flat(grads)
  stage='clip and restored-state Adam';states=[]
  for k,gg in zip(keys,grads):
   t=b[k]
   if mode=='guided':
    new=tv.update(base[k],gg,t['first'].to(dev),t['second'].to(dev),torch.tensor(t['steps'][0],device=dev),t['adam'],b['coef']['max_grad_norm'])[0]
   else:
    prm=base[k];prm.grad=gg;opt=torch.optim.Adam([prm],lr=t['adam']['lr'],betas=t['adam']['betas'],eps=t['adam']['eps'])
    opt.state[prm].update(step=torch.tensor(t['steps'][0]),exp_avg=t['first'].clone().to(dev),exp_avg_sq=t['second'].clone().to(dev))
    torch.nn.utils.clip_grad_norm_([prm],b['coef']['max_grad_norm']);opt.step();new=prm
   states.append(new)
  final=flat(states);gold=flat(torch.load(up/'author_updates.pt',weights_only=True)[0][k]['weights'] for k in keys)
  r['grad_norm']=g.norm().item()
 delta=(final-gold).abs();r.update(status='executed',all_finite=bool(torch.isfinite(final).all() and torch.isfinite(g).all() and math.isfinite(r['loss'])),parameters=final.numel(),changed=int((initial!=final).sum()),initial_sha=td(initial),update_max=(final-initial).abs().max().item(),result_sha=td(final),mae_vs_independent_archived_cpu=delta.mean().item(),max_vs_independent_archived_cpu=delta.max().item())
 refp=work/(name+'-ppo-native.pt')
 if mode=='cpu':torch.save(dict(grad=g,weights=final),refp)
 else:
  c=torch.load(refp,weights_only=True);r['gradient_mae_vs_fresh_cpu']=(g-c['grad']).abs().mean().item();r['max_weight_vs_fresh_cpu']=(final-c['weights']).abs().max().item();r['mae_weight_vs_fresh_cpu']=(final-c['weights']).abs().mean().item()
except Exception as e:r.update(status='error',stage=stage,error_type=type(e).__name__,error=str(e)[:1800])
if mode!='cpu':r.update(device_after=check(),fallback_ops=metrics.executed_fallback_ops(),fallback={q:metrics.counter_value(q) for q in metrics.counter_names() if q.startswith('aten::') and metrics.counter_value(q)})
(work/(name+'-ppo-'+mode+'.json')).write_text(json.dumps(r,indent=2));print(r)
