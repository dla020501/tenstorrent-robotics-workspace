import json,h5py,torch,numpy as np
from pathlib import Path
from PIL import Image
from torch import nn
from safetensors.torch import load_file
from tt_smolvla.model import load_policy as _prepare_dependencies
from lerobot.policies.pi0.modeling_pi0 import PI0Policy,PI0Config
from lerobot.configs.types import PolicyFeature,FeatureType
from transformers import AutoTokenizer
from tt_smolvla.tt_backend import TTBackend,TTLinear
from sim_eval import evaluate
root=Path(__file__).resolve().parent;base=root/'downloads/pi0-pytorch';torch.set_num_threads(4);torch.manual_seed(81)
cfg=PI0Config(device='cpu',dtype=torch.bfloat16,empty_cameras=1,compile_model=False,gradient_checkpointing=False,input_features={k:PolicyFeature(FeatureType(v['type']),tuple(v['shape'])) for k,v in json.loads((base/'config.json').read_text())['input_features'].items()},output_features={'action':PolicyFeature(FeatureType.ACTION,(7,))})
m=PI0Policy(cfg).eval()
sd=load_file(base/'model.safetensors')
fixed=m._fix_pytorch_state_dict_keys(sd,cfg)
ret=m.load_state_dict(fixed,strict=False)
print('checkpoint missing',ret.missing_keys,'unexpected',ret.unexpected_keys,flush=True)
assert not ret.unexpected_keys and all(k.endswith('gemma_expert.lm_head.weight') for k in ret.missing_keys)
m.requires_grad_(False)
be=TTBackend(device_ids=[0])
class CastLinear(TTLinear):
    def forward(self,x):
        return super().forward(x.float()).to(x.dtype)
count=0
for layer in m.model.paligemma_with_expert.gemma_expert.model.layers:
    for name in ('gate_proj','up_proj','down_proj'):
        l=getattr(layer.mlp,name)
        setattr(layer.mlp,name,CastLinear(l.float(),be).requires_grad_(True))
        count+=1
m.model.action_out_proj=CastLinear(m.model.action_out_proj.float(),be).requires_grad_(True)
pars=[p for p in m.parameters() if p.requires_grad];init=[p.detach().clone() for p in pars]
def set_weights(vals):
    with torch.no_grad():
        for p,v in zip(pars,vals):p.copy_(v)
tok=AutoTokenizer.from_pretrained(root/'tokens/pi0')
st=load_file(next(base.glob('policy_preprocessor_step*.safetensors')))
def batch(task,im,wr,state):
    def image(x):return torch.from_numpy(np.ascontiguousarray(x)).permute(2,0,1)[None].float()/255
    def get(a):return st['observation.state.'+a].reshape(1,-1)
    t=tok([task.rstrip()+'\n'],padding='max_length',max_length=48,truncation=True,return_tensors='pt')
    return {'observation.images.image':image(im),'observation.images.image2':image(wr),'observation.state':(torch.tensor(state,dtype=torch.float32)[None]-get('mean'))/get('std'),'observation.language.tokens':t.input_ids,'observation.language.attention_mask':t.attention_mask.bool()}
am=st['action.mean'].reshape(1,1,7);astd=st['action.std'].reshape(1,1,7)
p=next(Path('/data/libero/libero_object').glob('*alphabet*'));samples=[]
with h5py.File(p) as f:
    for d,t in [(8,24),(9,48),(46,32)]:
        demo=f[f'data/demo_{d}'];o=demo['obs']
        b=batch(p.stem.removesuffix('_demo').replace('_',' '),o['agentview_rgb'][t][::-1,::-1],o['eye_in_hand_rgb'][t][::-1,::-1],np.r_[o['ee_states'][t],o['gripper_states'][t]])
        inds=np.minimum(np.arange(t+1,t+51),len(demo['actions'])-1)
        b['action']=(torch.tensor(demo['actions'][:][inds],dtype=torch.float32)[None]-am)/astd
        samples.append(b)
def loss(i):
    torch.manual_seed(130+i)
    return m(dict(samples[i]))[0]
def action_raw(b,seed):
    noise=torch.randn(1,50,32,generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():return (m.predict_action_chunk(dict(b),noise=noise)[...,:7]*astd+am).clamp(-1,1)

out=Path('/workspace/workspace/outputs/vla7/pi0_gradients.json')
layers={'out':m.model.action_out_proj}
for j in (0,8,17):
    layers[str(j)+'_down']=m.model.paligemma_with_expert.gemma_expert.model.layers[j].mlp.down_proj
cap={}
for name,layer in layers.items():
    def hook(mod,args,val,name=name):
        x=args[0].detach().float().reshape(-1,args[0].shape[-1]).clone()
        if be.enabled:return
        def grad_hook(g):
            cap[name]=(x,g.detach().float().reshape(-1,g.shape[-1]).clone())
        val.register_hook(grad_hook)
    layer.register_forward_hook(hook)
def compare(a,b):
    a=a.double().flatten();b=b.double().flatten();delta=b-a
    return dict(ref_norm=float(torch.linalg.vector_norm(a)),other_norm=float(torch.linalg.vector_norm(b)),mae=float(delta.abs().mean()),maxabs=float(delta.abs().max()),relative_l2=float(torch.linalg.vector_norm(delta)/(torch.linalg.vector_norm(a)+1e-30)),cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)),nonfinite=int((~b.isfinite()).sum()))
ref={};res=dict(scope='same weights, same real LIBERO Object demonstration 8/frame24, identical time/noise, first full backward. Matmul checks reuse exact CPU operands.',training_losses={},weight_gradients={},fixed_operand_weight_gradients={})
for mode in ('cpu','tt'):
    be.enabled=mode=='tt';m.zero_grad(set_to_none=True);z=loss(0);z.backward();res['training_losses'][mode]=float(z.detach())
    for n,p in m.named_parameters():
        if not p.requires_grad:continue
        if mode=='cpu':ref[n]=p.grad.detach().clone()
        else:res['weight_gradients'][n]=compare(ref[n],p.grad.detach())
    out.write_text(json.dumps(res,indent=2))
for name,(x,g) in cap.items():
    y=g.T@x
    native=be.mm(g,x,transpose_left=True)
    pad=(-x.shape[0])%32
    with_padding=be.mm(torch.nn.functional.pad(g,(0,0,0,pad)),torch.nn.functional.pad(x,(0,0,0,pad)),transpose_left=True)
    res['fixed_operand_weight_gradients'][name]=dict(input=list(x.shape),upstream=list(g.shape),unaligned=compare(y,native),zero_padded=compare(y,with_padding))
    out.write_text(json.dumps(res,indent=2))
be.close()
