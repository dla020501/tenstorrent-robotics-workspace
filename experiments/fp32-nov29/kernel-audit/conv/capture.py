"""Capture real activations, published weights and native upstream gradients in ACT backward execution order."""
import os,sys,json,hashlib,torch,pydantic
from pathlib import Path
from unittest.mock import patch
R=Path(__file__).resolve().parent
SRC=Path(os.getenv('ACT_STUDY','/data/s2/minseok/vla7'))
sys.path[:0]=[str(SRC/'src/lerobot033/src'),str(SRC/'smolvision'),str(SRC/'robotpy'),str(SRC/'py')]
sys.path.extend(['/workspace/workspace/.venv/lib/python3.12/site-packages','/data/s2/minseok/vla-jepa/bundle-runtime/opt/tt-venv/lib/python3.12/site-packages'])
from safetensors.torch import load_file
from lerobot.policies.act.modeling_act import ACTPolicy,ACTConfig
from lerobot.configs.types import PolicyFeature,FeatureType,NormalizationMode
from act_norm import patch as vectornorm
ck=SRC/'downloads/act_aloha_sim_transfer_cube_human'
cfg=json.loads((ck/'config.json').read_text())
cfg.pop('type');cfg.update(device='cpu',pretrained_backbone_weights=None)
for k in ['input_features','output_features']:cfg[k]={j:PolicyFeature(FeatureType(v['type']),tuple(v['shape'])) for j,v in cfg[k].items()}
cfg['normalization_mapping']={k:NormalizationMode(v) for k,v in cfg['normalization_mapping'].items()}
torch.set_num_threads(4);torch.autograd.set_multithreading_enabled(False)
m=ACTPolicy(ACTConfig(**cfg));m.load_state_dict(load_file(ck/'model.safetensors'))
vectornorm(m);m.train()
for layer in m.modules():
 if isinstance(layer,torch.nn.Dropout):layer.eval()
 if isinstance(layer,torch.nn.MultiheadAttention):layer.dropout=0.
 if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def thash(x):return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()
order=[]
def save_layer(name,mod):
 def on_forward(_,args,out):
  x=args[0].detach()
  def on_grad(g):
   f=R/'inputs'/(name+'.pt')
   pkg={'x':x,'w':mod.weight.detach(),'dy':g.detach(),'b':mod.bias.detach() if mod.bias is not None else None,'stride':list(mod.stride),'pad':list(mod.padding),'dilation':list(mod.dilation),'groups':mod.groups}
   torch.save(pkg,f)
   order.append(dict(name=name,x=list(x.shape),w=list(mod.weight.shape),dy=list(g.shape),s=mod.stride,p=mod.padding,input_grad=args[0].requires_grad,x_sha=thash(x),w_sha=thash(mod.weight),dy_sha=thash(g)))
  out.register_hook(on_grad)
 mod.register_forward_hook(on_forward)
for n,l in m.named_modules():
 if isinstance(l,torch.nn.Conv2d):save_layer(n,l)
f=SRC/'generated/act_train_inputs.pt';batch=torch.load(f,weights_only=True)[0]
def noise(x,*a,**kw):return torch.randn(x.shape,dtype=x.dtype,generator=torch.Generator().manual_seed(310)).to(x.device)
with patch('torch.randn_like',side_effect=noise):loss=m(dict(batch))[0]
loss.backward()
with open(R/'layers.json','w') as f2:json.dump(dict(sample_file_sha=digest(f),checkpoint_sha=digest(ck/'model.safetensors'),loss=float(loss.detach()),order=order),f2,indent=2)
print([(i['name'],i['x'],i['w'],i['dy']) for i in order])
