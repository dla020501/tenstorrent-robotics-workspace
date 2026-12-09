import sys,os,json,time,hashlib
from pathlib import Path
import numpy as np,torch,pyarrow.parquet as pq,av
from torch import nn
from safetensors.torch import load_file
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.configs.types import PolicyFeature,FeatureType,NormalizationMode
from vector_backend import TTBackend,TTLinear
import gymnasium as gym,gym_aloha,gym_pusht
kind=sys.argv[1];act=kind=='act';root=Path('/data/s2/minseok/vla7')
ds='aloha_sim_transfer_cube_human' if act else 'pusht'
checkpoint=root/'downloads'/(kind+'_'+ds);key='observation.images.top' if act else 'observation.image'
torch.set_num_threads(4);torch.manual_seed(31)
cfg=json.loads((checkpoint/'config.json').read_text())
cfg.pop('type');cfg['device']='cpu'
for prop in ('input_features','output_features'):
    cfg[prop]={k:PolicyFeature(type=FeatureType(v['type']),shape=tuple(v['shape'])) for k,v in cfg[prop].items()}
cfg['normalization_mapping']={k:NormalizationMode(v) for k,v in cfg['normalization_mapping'].items()}
cfg['pretrained_backbone_weights']=None
cfg=(ACTConfig if act else DiffusionConfig)(**cfg)
model=(ACTPolicy if act else DiffusionPolicy)(cfg)
model.load_state_dict(load_file(checkpoint/'model.safetensors'),strict=True)
model.requires_grad_(False)
backend=TTBackend(device_ids=[0])
if act:
    head=TTLinear(model.model.action_head,backend)
    model.model.action_head=head
else:
    old=model.diffusion.unet.final_conv[-1]
    dense=nn.Linear(old.in_channels,old.out_channels)
    dense.weight=nn.Parameter(old.weight[:,:,0].clone());dense.bias=nn.Parameter(old.bias.clone())
    head=TTLinear(dense,backend)
    model.diffusion.unet.final_conv[-1]=nn.Sequential()
    class Pointwise(nn.Module):
        def __init__(self,linear):
            super().__init__()
            self.linear=linear
        def forward(self,x):
            return self.linear(x.transpose(1,2)).transpose(1,2)
    model.diffusion.unet.final_conv[-1]=Pointwise(head)
head.requires_grad_(True)
orig={k:v.clone() for k,v in head.state_dict().items()}
def sample(ep,t):
    pre=root/'demos'/ds
    rows=pq.read_table(pre/'data/chunk-000'/f'episode_{ep:06d}.parquet')
    start=t if act else t-1
    count=1 if act else 2
    v=av.open(str(pre/'videos/chunk-000'/key/f'episode_{ep:06d}.mp4'))
    images=[]
    for i,frame in enumerate(v.decode(video=0)):
        if start<=i<start+count:images.append(frame.to_ndarray(format='rgb24'))
        if i>=start+count:break
    v.close()
    images=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255
    states=torch.tensor(rows['observation.state'][start:start+count].to_pylist(),dtype=torch.float32)
    h=cfg.chunk_size if act else cfg.horizon
    a=torch.tensor(rows['action'][start:start+h].to_pylist(),dtype=torch.float32)
    return {key:images if act else images[None], 'observation.state':states if act else states[None],'action':a[None],'action_is_pad':torch.zeros(1,h,dtype=torch.bool)}
samples=[sample(0,20),sample(0,39),sample(1,20)]
def score(i):
    torch.manual_seed(101+i)
    model.train()
    # Freeze BatchNorm running state across comparison arms, retain policy training objective.
    for layer in model.modules():
        if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()
    return model(dict(samples[i]))[0]
def single(ep,i):
    model.eval();model.reset();torch.manual_seed(31)
    s=samples[i]
    batch={k:(s[k] if act else s[k][:,-1]) for k in (key,'observation.state')}
    with torch.no_grad():return model.select_action(batch).detach().numpy().copy()
res={'trainable_parameters':sum(x.numel() for x in head.parameters()),'scope':'final action projection, rest frozen','train':{},'rollouts':[]}
from capture_video import Recorder
work=Path(__file__).parent
arm=os.environ['POLICY_ARM']
output=work/'records'/(kind+'-'+arm+'.json')
def save():output.write_text(json.dumps(res,indent=2))
def fingerprint(state):return hashlib.sha256(b''.join(k.encode()+state[k].detach().contiguous().numpy().tobytes() for k in sorted(state))).hexdigest()
res['initial_weight_sha256']=fingerprint(orig);res['trained_weight_sha256']={}
trained={};base={}
for k in ('cpu','tt'):
    backend.enabled=k=='tt';head.load_state_dict(orig)
    base[k]=single(1,2)
    with torch.no_grad(): initloss=[score(i).item() for i in range(3)]
    opt=torch.optim.SGD(head.parameters(),lr=1e-4)
    for i in range(2):
        opt.zero_grad();l=score(i);l.backward();opt.step()
    trained[k]={k:v.clone() for k,v in head.state_dict().items()};res['trained_weight_sha256'][k]=fingerprint(trained[k])
    with torch.no_grad():final=[score(i).item() for i in range(3)]
    res['train'][k]={'before':initloss,'after':final}
    print('train',k,res['train'][k],flush=True);save()
res['same_weights']={'mae':float(np.abs(base['cpu']-base['tt']).mean()),'maxabs':float(np.abs(base['cpu']-base['tt']).max()),'cpu':base['cpu'].tolist(),'tt':base['tt'].tolist()}
res['trained_max_weight_difference']=float(max((trained['cpu'][k]-trained['tt'][k]).abs().max() for k in orig))
res['device_counts_training']=dict(backend.counts);save()
for tr,ev in [('cpu','cpu'),('tt','tt'),('cpu','tt'),('tt','cpu')]:
    if arm!='all' and arm!=tr+'-'+ev: continue
    rec=Recorder(work/'videos'/(kind+'-isolated-'+tr+'-'+ev+'.mp4'),25 if act else 10)
    model.eval();model.reset();head.load_state_dict(trained[tr]);backend.enabled=ev=='tt'
    e=gym.make('gym_aloha/AlohaTransferCube-v0' if act else 'gym_pusht/PushT-v0',obs_type='pixels_agent_pos')
    obs,_=e.reset(seed=42);torch.manual_seed(31);done=False;n=0;best=0.;succ=False;start=time.monotonic()
    while not done:
        img=obs['pixels']['top'] if act else obs['pixels']
        if (not act) or n%2==0:rec.write(img if act else e.unwrapped._get_img(e.unwrapped._draw(),384,384,render_action=False))
        if n==0:digest=hashlib.sha256(img.tobytes()+obs['agent_pos'].tobytes()).hexdigest()
        x=torch.from_numpy(np.array(img)).permute(2,0,1)[None].float()/255
        st=torch.tensor(obs['agent_pos'][None],dtype=torch.float32)
        with torch.no_grad():action=model.select_action({key:x,'observation.state':st})[0].numpy()
        obs,r,term,trunc,info=e.step(action)
        n+=1;best=max(best,float(r));succ=succ or bool(info.get('is_success',term));done=term or trunc
    rec.write(obs['pixels']['top'] if act else e.unwrapped._get_img(e.unwrapped._draw(),384,384,render_action=False))
    rec.close()
    e.close()
    res['rollouts'].append(dict(train=tr,eval=ev,success=succ,steps=n,max_reward=best,initial_observation_sha256=digest,seconds=time.monotonic()-start));save();print(res['rollouts'][-1],flush=True)
backend.close()
