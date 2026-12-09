"""Original DreamVLA visual-language policy forward and actual DiT loss on seven real frames."""
from pathlib import Path
import sys,torch,os,json,traceback,hashlib
import numpy as np
import importlib.metadata as md
D=Path(__file__).resolve().parent;E=Path('/data/s2/minseok/port-nov30/expert');arm=sys.argv[1]
sys.path[:0]=[str(E/'src/DreamVLA'),str(E/'src/clip'),'/data/s2/minseok/vla7/py'];sys.path.extend(['/workspace/workspace/.venv/lib/python3.12/site-packages','/workspace/workspace','/data/s2/minseok/vla7/robotpy','/data/s2/minseok/vla-jepa/bundle-runtime/opt/tt-venv/lib/python3.12/site-packages'])
report={'arm':arm,'model':'DreamVLA','scope':'Full upstream DreamVLA.forward(mode=train), two real LIBERO Object camera views, text, proprioception and action labels over 7 consecutive frames. Actual repeated-noise DiT training loss, vision and transformer frozen, only final action projection updated with SGD. Host RGB/token preparation shared. Hybrid keeps frozen policy on CPU, ports head weight product+gradient, CPU optimizer.'}
def record():
 (D/'results'/f'dream-full-{arm}.json').write_text(json.dumps(report,indent=2,allow_nan=False))
try:
 from PIL import Image
 from scipy.spatial.transform import Rotation
 import h5py
 import clip
 from models.dreamvla_model import DreamVLA
 os.chdir(E/'dreamrun');torch.set_num_threads(5);torch.manual_seed(66)
 d=torch.device('cpu');report['stage']='construct checkpoint'
 m=DreamVLA(finetune_type='libero_object',clip_device='cpu',vit_checkpoint_path=str(E/'downloads/dream-frozen/mae_pretrain_vit_base.pth'),sequence_length=7,num_resampler_query=16,num_obs_token_per_image=9,action_pred_steps=3,obs_pred=True,transformer_layers=24,hidden_dim=1024,transformer_heads=16,phase='evaluate',gripper_width=True,use_dit_head=True,sam_feat_pred=True,attn_implementation='sdpa')
 sd=torch.load(E/'downloads/DreamVLA/libero_obj_94.pth',weights_only=True,mmap=True,map_location='cpu')['model_state_dict'];keys=m.load_state_dict({k.removeprefix('module.'):v for k,v in sd.items()},strict=False);report.update(loaded_keys=len(sd),missing_prefixes=sorted({k.split('.')[0] for k in keys.missing_keys}),unexpected=keys.unexpected_keys)
 m.eval().requires_grad_(False);head=m.action_model.net.final_layer.linear;head.requires_grad_(True)
 if not arm.startswith('cpu'):
  from linkcheck import check
  import torch_xla
  from torch_xla.debug.metrics import executed_fallback_ops
  if arm.startswith('native'):d=torch_xla.device()
  else:
   from tt_smolvla.tt_backend import TTLinear
   from smol_head import HeadBackend
   head=TTLinear(head,HeadBackend());m.action_model.net.final_layer.linear=head
 # Preserve previous mixed-precision frozen vision baseline, or force every network parameter to FP32 for the separate fp32 control.
 if arm.endswith('fp32'):m.float()
 else:m.vision_encoder.bfloat16()
 report['floating_parameter_types']={str(dtype):sum(x.numel() for x in m.parameters() if x.dtype==dtype) for dtype in set(x.dtype for x in m.parameters())}
 m.to(d);m._init_model_type();p=next(Path('/data/libero/libero_object').glob('*alphabet*'));task=p.stem.removesuffix('_demo').replace('_',' ')
 with h5py.File(p) as h:
  h=h['data/demo_8'];obs=h['obs'];v=[];w=[];s=[];labels=[]
  for t in range(18,25):
   v.append(m.image_processor(Image.fromarray(np.ascontiguousarray(obs['agentview_rgb'][t][::-1]))));w.append(m.image_processor(Image.fromarray(np.ascontiguousarray(obs['eye_in_hand_rgb'][t]))));st=np.r_[obs['ee_states'][t],obs['gripper_states'][t]];s.append(torch.tensor(np.r_[st[:3],Rotation.from_rotvec(st[3:6]).as_euler('xyz'),st[6:]],dtype=torch.float32));ac=h['actions'][t+1:t+4].copy();ac[:,6]=(ac[:,6]+1)/2;labels.append(torch.tensor(ac,dtype=torch.float32))
 text=clip.tokenize([task],truncate=True)[:,None].repeat(1,7,1);a=torch.stack(labels)[None,:7-m.atten_goal];raw=[torch.stack(v)[None],torch.stack(w)[None],torch.stack(s)[None],text,a]
 report['inputs']=[{'shape':list(x.shape),'sha256':hashlib.sha256(x.numpy().tobytes()).hexdigest()} for x in raw];v,w,s,text,a=[x.to(d) for x in raw]
 report['stage']='original full DreamVLA.forward(mode=train)';print(report['stage'],flush=True);record()
 if 'type-fix' in arm:
  original_type=torch.Tensor.type
  translations={'FloatTensor':torch.float32,'BFloat16Tensor':torch.bfloat16,'HalfTensor':torch.float16,'LongTensor':torch.int64,'BoolTensor':torch.bool}
  def patched_type(t,req=None,*args,**kwargs):
   if isinstance(req,str) and req.startswith('torch.xla.'):
    return t.to(dtype=translations[req.rsplit('.',1)[-1]])
   if req is None:return original_type(t)
   return original_type(t,req,*args,**kwargs)
  torch.Tensor.type=patched_type
  # Match CPU draws exactly including ViT shuffle draws, fixed denoising noise and timestep.
  random_calls=[]
  def record_draw(k,t):
   random_calls.append([k,hashlib.sha256(t.numpy().tobytes()).hexdigest()]);return t.to(d)
  rand,randi,rn=torch.rand,torch.randint,torch.randn_like
  def fixed_rand(*args,**kwargs):return record_draw('uniform',rand(*args,**{**kwargs,'device':'cpu'}))
  def fixed_randint(*args,**kwargs):return record_draw('integer',randi(*args,**{**kwargs,'device':'cpu'}))
  def fixed_like(x,*args,**kwargs):return record_draw('normal',rn(torch.empty(x.shape,dtype=x.dtype),*args,**kwargs))
  torch.rand,torch.randint,torch.randn_like=fixed_rand,fixed_randint,fixed_like
  report.update(customization='Map TT torch Tensor.type dtype-string casts to .to(dtype); generate identical rand/randint/randn_like draws on CPU for cross-device control.',random_calls=random_calls)
 torch.manual_seed(8167);loss=m(v,w,s,text,action_label=a,action=torch.zeros(1,7,7,device=d),mode='train')[0];report['loss']=float(loss.detach().cpu());loss.backward();g=head.weight.grad.detach().cpu();report['grad_l2']=float(g.norm());report['stage']='SGD update';torch.optim.SGD(head.parameters(),lr=.0001,foreach=False).step();new=head.weight.detach().cpu();
 reference=D/('work/dream-full-fp32-ref.pt' if arm.endswith('fp32') else 'work/dream-full-ref.pt')
 if arm in ('cpu','cpu-fp32'):torch.save({'grad':g,'weight_after':new},reference)
 ref=torch.load(reference,weights_only=True);report['error']={'grad_max':float((g-ref['grad']).abs().max()),'weight_after_max':float((new-ref['weight_after']).abs().max())};report['status']='completed'
 if arm.startswith('port'):report['calls']=dict(head.backend.counts)
except Exception as ex:
 report.update(status='error',exception=type(ex).__name__,message=str(ex)[:1800]);traceback.print_exc()
if not arm.startswith('cpu') and 'check' in globals():
 try:report.update(pcie=check(),fallback=executed_fallback_ops())
 except Exception as ex:report['device_check_error']=str(ex)
record();print(report,flush=True)
