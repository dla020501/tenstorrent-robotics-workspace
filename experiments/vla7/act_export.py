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
from tt_smolvla.tt_backend import TTBackend,TTLinear
import gymnasium as gym,gym_aloha,gym_pusht
kind=sys.argv[1];act=kind=='act';root=Path(__file__).resolve().parent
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

class OriginalACT(nn.Module):
    def __init__(self,policy):
        super().__init__()
        self.policy=policy
    def forward(self,x,s):
        return self.policy.predict_action_chunk({key:x,'observation.state':s})
r=sample(1,20);inputs=(r[key],r['observation.state'])
net=OriginalACT(model.eval())
with torch.no_grad():
    y=net(*inputs)
    j=torch.jit.trace(net,inputs,check_trace=False)
    assert torch.equal(j(*inputs),y)
    j.save(str(root/'generated/act_inference.pt'))
    torch.save((inputs,y),root/'generated/act_io.pt')
