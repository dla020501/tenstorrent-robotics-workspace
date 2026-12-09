import os
import collections
from audit import select_device, release_device, record_update, write_summary
import json,h5py,torch,numpy as np
from pathlib import Path
from PIL import Image
from torch import nn
from safetensors.torch import load_file
from tt_smolvla.model import load_policy as _prepare_dependencies
from lerobot.policies.pi0.modeling_pi0 import PI0Policy,PI0Config
from lerobot.configs.types import PolicyFeature,FeatureType
from transformers import AutoTokenizer
from vector_backend import TTBackend,TTLinear
from sim_eval import evaluate
root=Path(__file__).resolve().parent;base=root/'downloads/pi0-pytorch';torch.set_num_threads(6);torch.set_float32_matmul_precision('highest');torch.manual_seed(81)
cfg=PI0Config(device='cpu',dtype=torch.float32,empty_cameras=1,compile_model=False,gradient_checkpointing=False,input_features={k:PolicyFeature(FeatureType(v['type']),tuple(v['shape'])) for k,v in json.loads((base/'config.json').read_text())['input_features'].items()},output_features={'action':PolicyFeature(FeatureType.ACTION,(7,))})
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
    for d,t in [(8,24),(9,48),(46,32)]+[(12,16),(16,24),(20,32),(24,40),(28,48),(32,56),(36,64),(40,72)]:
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
out=Path('/data/s2/minseok/port-nov30/demo/results/pi0_torch.json')
res=dict(scope='strictly checked published PyTorch checkpoint, entire set of Gemma action-expert MLP projections plus final action projection; PaliGemma frozen. Matmuls on selected linears in FP32, output cast to input dtype. SGD two updates LR 1e-5. Official flow matching loss; LIBERO object task0.',scope_linears=count+1,parameters=sum(p.numel() for p in pars),checkpoint_keys=len(sd),missing_unused_keys=ret.missing_keys,train={},rollouts=[])
def save():out.write_text(json.dumps(res,indent=2))
res['scope']='Full FP32 frozen pi0 LeRobot checkpoint, only 32-channel action_out_proj trained. Official flow matching objective, two SGD steps.'
res['float_parameter_elements']={k:dict(collections.Counter({str(dtype):sum(p.numel() for p in mod.parameters() if p.dtype==dtype) for dtype in {p.dtype for p in mod.parameters()}})) for k,mod in {'policy':m}.items()}
assert all(set(counts)=={'torch.float32'} for counts in res['float_parameter_elements'].values()),res['float_parameter_elements']
res['seed']=7;res['chip']=os.environ['TT_VISIBLE_DEVICES'];res['inference_scope']='CPU FP32 frozen policy; only trainable final output projection uses selected evaluation backend'
res['error_arithmetic']='FP32 subtraction, abs and mean'
out.write_text(json.dumps(res,indent=2))
params={};before={}
for mode in ['cpu','tt']:
    if mode=='tt':select_device()
    set_weights(init);be.enabled=mode=='tt';m.eval()
    with torch.no_grad():
        before[mode]=action_raw(samples[2],42)
        v0=[float(loss(i)) for i in range(len(samples))]
    opt=torch.optim.SGD(pars,lr=1e-5)
    for i in range(2):
        opt.zero_grad(set_to_none=True);loss(i).backward();opt.step()
    with torch.no_grad():vf=[float(loss(i)) for i in range(len(samples))]
    params[mode]=[p.detach().clone() for p in pars]
    res['train'][mode]=dict(before=v0,after=vf);save();print(mode,v0,vf,flush=True)
    record_update(res,mode,init,params[mode])
    if mode=='tt': release_device(be)
d=before['cpu']-before['tt'];assert d.dtype in (np.float32,torch.float32),d.dtype;res.update(mae6=float(d[:,:,:6].abs().mean()),maxabs6=float(d[:,:,:6].abs().max()),counts=dict(be.counts),max_weight_difference=max(float((a-b).abs().max()) for a,b in zip(params['cpu'],params['tt'])));save()
write_summary("pi0_torch",res)
params['base']=init
for event in os.environ.get('ROLLOUT_PLAN','').split():
    tr,ev,init_id=event.split('/')
    os.environ['INIT_ID']=init_id
    if ev=='tt':select_device()

    be.enabled=ev=='tt';set_weights(params[tr]);m.eval();calls=0
    def action(task,im,wrist,state):
        global calls
        b=batch(task,im,wrist,state)
        a=action_raw(b,42+calls);calls+=1
        return a[0,:32].numpy()
    os.environ['REPLAY_SERIES']='pi0_torch-'+tr+'-'+ev+'-init'+init_id
    z=evaluate(action,'libero_object');res['rollouts'].append(dict(train=tr,eval=ev,init_id=int(init_id),**z));save();print(z,flush=True)
    if ev=='tt': release_device(be)
    write_summary("pi0_torch",res)
be.close()

