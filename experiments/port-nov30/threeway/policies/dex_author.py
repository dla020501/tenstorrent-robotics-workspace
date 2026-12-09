"""Run unmodified DiVLA / DexVLA author action-expert training and inference entry points from a real recorded Qwen conditioning and action clip."""
from pathlib import Path
import sys,torch,os,numpy as np,json,traceback,hashlib
import pydantic,pydantic_core,math
D=Path(__file__).resolve().parent;V=Path('/data/s2/minseok/vla7');src=V/'src/DexVLA';name,arm=sys.argv[1:];r={'arm':arm,'model':name,'scope':'Original author entire action expert (Qwen2-VL / FiLM prefix cached on CPU) on three-camera episode_47 frame 24, original FP32-parameter training and sampling functions, then optional skill-assisted mixed placement. No robot rollout, no Stage 3 checkpoint.'}
sys.path[:0]=[str(src),str(src/'policy_heads'),str(V/'dexpy'),str(V/'robotpy'),str(V/'py')];sys.path.extend(['/workspace/workspace/.venv/lib/python3.12/site-packages','/data/s2/minseok/vla-jepa/bundle-runtime/opt/tt-venv/lib/python3.12/site-packages','/workspace/workspace'])
try:
 from models.unet_diffusion.modeling_unet_diffusion import ConditionalUnet1D,UnetDiffusionPolicyConfig
 from models.transformer_diffusion.modeling_scaledp import ScaleDP,ScaleDPPolicyConfig
 d=torch.device('cpu');torch.manual_seed(51);torch.set_num_threads(4)
 if name=='divla':
  m=ConditionalUnet1D(UnetDiffusionPolicyConfig(action_dim=14,state_dim=14,global_cond_dim=1536,prediction_horizon=16));head=m.combine;H=16
 else:
  m=ScaleDP(ScaleDPPolicyConfig(action_dim=14,state_dim=14,cond_dim=1536,prediction_horizon=50,model_size='ScaleDP_L'));p=torch.load(V/'downloads/scale_dp_l/open_scale_dp_l_backbone.ckpt',weights_only=True,mmap=True,map_location='cpu')['nets']['nets'];sd={k.removeprefix('policy.noise_pred_net.'):v for k,v in p.items() if k.startswith('policy.noise_pred_net.') and 'cond_obs_emb' not in k};msg=m.load_state_dict(sd,strict=False);r['loaded_weights']=len(sd)-len(msg.unexpected_keys);r['missing']=msg.missing_keys;H=50;head=m.final_layer.linear
 m.eval().requires_grad_(False);head.requires_grad_(True)
 if arm=='native':
  import torch_xla
  from linkcheck import check
  from torch_xla.debug.metrics import executed_fallback_ops
  d=torch_xla.device()
 if arm in ('cpu-portable','port'):
  # Original public inference constructs its initial noise with a hard-coded .cuda().
  # Only redirect that Tensor.cuda call on the host model, then run the original DDIM loop.
  torch.Tensor.cuda=lambda tensor,*args,**kwargs:tensor.to(d)
  if name=='divla':m.diffusion_step_encoder[0].dtype=torch.float32
  else:
   def fp32_time(t,dim,max_period=10000):
    half=dim//2;freq=torch.exp(-math.log(max_period)*torch.arange(half,dtype=torch.float32,device=t.device)/half);phi=t[:,None].float()*freq[None];out=torch.cat([phi.cos(),phi.sin()],dim=-1);return torch.cat([out,torch.zeros_like(out[:,:1])],dim=-1) if dim%2 else out
   m.t_embedder.timestep_embedding=fp32_time
  r['customization']='Remove hardcoded CUDA allocation during sampling and use FP32 sinusoidal timestep embedding to match FP32 model weights. Full action expert on CPU; optional FP32 NPU linear in actual training and sampling.'
  if arm=='port':
   import torch_xla
   from linkcheck import check
   from torch_xla.debug.metrics import executed_fallback_ops
   from tt_smolvla.tt_backend import TTLinear
   from smol_head import HeadBackend
   head=TTLinear(head,HeadBackend());
   if name=='divla':m.combine=head
   else:m.final_layer.linear=head
 m.to(d);raw=torch.load(D/'fixtures/dex-original-input.pt',weights_only=True);a,st,z=raw['actions'][:,:H].to(d),raw['states'].to(d),raw['hidden_states'].to(d);pad=torch.zeros(1,H,dtype=torch.bool,device=d);r['inputs']={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in raw.items()}
 for mode in ['sampling','training']:
  try:
   torch.manual_seed(210);out=m(actions=a if mode=='training' else None,hidden_states=z,states=st,is_pad=pad)
   if mode=='training':
    loss=out['loss'];val=float(loss.detach().cpu());loss.backward();v=float(head.weight.grad.detach().cpu().norm());torch.optim.SGD(head.parameters(),lr=.0001,foreach=False).step();w=head.weight.detach().cpu();r[mode]={'status':'completed','loss':val,'grad_l2':v}
   else:
    yy=out.detach().cpu();f=D/'work'/f'{name}-portable-actions.pt';r[mode]={'status':'completed','shape':list(yy.shape)}
    if arm=='cpu-portable':torch.save(yy,f)
    if arm=='port' and f.is_file():r[mode]['against_cpu_max']=float((yy-torch.load(f,weights_only=True)).abs().max())
  except Exception as ex:r[mode]={'status':'error','exception':type(ex).__name__,'message':str(ex)[:550],'location':traceback.format_exc().splitlines()[-11:]};traceback.print_exc()
 r['status']='completed' if all(r[q]['status']=='completed' for q in ['sampling','training']) else 'tested with errors'
except Exception as ex:r.update(status='harness-error',exception=type(ex).__name__,message=str(ex)[:650]);traceback.print_exc()
if arm=='port' and hasattr(head,'backend'):r['custom_npu_calls']=dict(head.backend.counts)
if arm in ('port','native') and 'check' in globals():
 try:r.update(pcie=check(),fallback=executed_fallback_ops())
 except Exception as ex:r['hardware_error']=str(ex)
(D/'results'/f'{name}-author-{arm}.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
