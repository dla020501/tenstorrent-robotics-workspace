"""Identical FP32 actor TorchScripts on CPU/stock TT and a matched high-fidelity TT implementation."""
import json,sys,hashlib,traceback
from pathlib import Path
import numpy as np
import torch,torch_xla
from torch_xla.debug import metrics
from pcie import check
work=Path(__file__).resolve().parent
study=Path('/data/s2/minseok/fp32-nov29');upper=study/'upper';dec=study/'decplm'
sys.path[:0]=[str(upper),str(dec/'implementation')]
from vector_ops import network
from decplm_mujoco.backend import AccurateLinear, AccurateELU,replace_linear
from decplm_mujoco.policy import ActorCritic
host=Path('/workspace/workspace/Decentralized-Pinch-Lift-Move/drail_extensions/drail_extensions/research_bikram/resources/pretrained_policy')
dc=next(host.glob('*/team-osu/isaaclab/ectjv07i/model_latest.pt'))
def hash_tensor(x):return hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
def fallback():
 return {k:metrics.counter_value(k) for k in metrics.counter_names() if k.startswith('aten::') and metrics.counter_value(k)}
mode=sys.argv[1];torch.manual_seed(7);torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
if mode=='guided':torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
device='cpu' if mode=='cpu' else torch_xla.device()
hw=None if mode=='cpu' else check()
for name in ('MAPush','decPLM'):
 if name=='MAPush':
  b=torch.load(upper/'input.pt',weights_only=True);obs=b['obs'][:32].contiguous();p=b['policy'];weights=[a.reshape(shape).to(device) for a,shape in zip(p['weights'].split([int(np.prod(s)) for s in p['shapes']]),p['shapes'])]
  script=work/'mapush-author.pt';policy=torch.jit.load(str(script),map_location='cpu').eval()
  def eager(x,params):
   f=torch.nn.functional
   x=f.relu(f.linear(x,params[0],params[1])); x=f.layer_norm(x,(64,),params[2],params[3],1e-5)
   x=f.linear(x,params[4],params[5]);x=f.layer_norm(x,(64,),params[6],params[7],1e-5)
   return f.linear(x,params[8],params[9])
  torch.testing.assert_close(eager(obs,[w.cpu() for w in weights]),policy(obs),rtol=0,atol=0)
  infer=(lambda x:network(x,weights)) if mode=='guided' else (lambda x:eager(x,weights))
  wsha=hash_tensor(p['weights']);source='Published upper actor traced from author modules; trace and author act() matched bitwise on all 32 observations at export.'
 else:
  sample=np.load(dec/'rollouts/author--cpu/42100/policy_io.npz')
  v=sample['actor_inputs'];obs=torch.from_numpy(v.reshape(-1,v.shape[-1])[:32].copy());script=dc.parent/'exported/policy.pt'
  policy=torch.jit.load(str(script),map_location='cpu').eval()
  wc=torch.load(dc,weights_only=True,map_location='cpu')['model_state_dict']
  m=ActorCritic();m.load_state_dict(wc,strict=True);m.eval()
  torch.testing.assert_close(m.actor(obs),policy(obs),rtol=0,atol=0)
  if mode=='guided':
   replace_linear(m.actor,AccurateLinear.from_linear)
   for k,layer in m.actor.named_children():
    if isinstance(layer,torch.nn.ELU):setattr(m.actor,k,AccurateELU())
   infer=m.actor.to(device)
  else:infer=m.actor.to(device)
  wsha=hash_tensor(torch.cat([wc[k].reshape(-1) for k in wc if k.startswith('actor.')]))
  source='Original author exported/policy.pt and original checkpoint; strict state-dict actor outputs equal author export on all 32 observations.'
 record=dict(model=name,mode=mode,scope='released actor inference, 32 real observations; no training or simulation in this test',source=source,input_shape=list(obs.shape),input_sha256=hash_tensor(obs),weights_sha256=wsha,script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),device=hw)
 try:
  direct=torch.jit.load(str(script),map_location='cpu').to(device);replay=direct(obs.to(device)).cpu()
  record['direct_script']={'status':'executed','finite':int(replay.isfinite().sum())}
 except Exception as e:
  record['direct_script']={'status':'error','error':str(e)[:1200]}
 if mode!='cpu':metrics.clear_all()
 try:
  with torch.no_grad():y=infer(obs.to(device));a=y.cpu()
  base=a if mode=='cpu' else torch.load(work/(name+'-reference.pt'),weights_only=True)
  if mode=='cpu':torch.save(a,work/(name+'-reference.pt'))
  delta=(a-base).abs();record.update(status='executed',finite=int(a.isfinite().sum()),total=a.numel(),shape=list(a.shape),output_sha256=hash_tensor(a),output_absmax=a.abs().max().item(),mae=delta.mean().item(),max_abs=delta.max().item(),output=a.tolist())
 except Exception as e:record.update(status='error',error_type=type(e).__name__,error=str(e)[:1500])
 if mode!='cpu':record.update(fallback=fallback(),fallback_ops=metrics.executed_fallback_ops(),device_after=check())
 (work/(name+'-'+mode+'.json')).write_text(json.dumps(record,indent=2));print(name,mode,{k:record.get(k) for k in ['status','finite','total','mae','max_abs','error_type','fallback']},flush=True)
