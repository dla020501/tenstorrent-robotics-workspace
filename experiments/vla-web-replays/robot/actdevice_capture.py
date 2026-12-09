"""Fit a freshly initialized ACT output head to all 50 public demonstration episodes split by episode, then cross-evaluate in ALOHA."""
from pathlib import Path
import sys,os,torch,json,hashlib,time
import numpy as np
import pyarrow.parquet as pq
import av
from safetensors.torch import load_file
from torch import nn
import torch.nn.functional as F
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.configs.types import PolicyFeature,FeatureType,NormalizationMode
from tt_smolvla.tt_backend import TTBackend,TTLinear
import gymnasium as gym,gym_aloha
from capture_video import Recorder
work=Path(__file__).parent.resolve()
root=Path('/data/s2/minseok/vla7');ds=root/'demos/aloha_sim_transfer_cube_human'
base=root/'downloads/act_aloha_sim_transfer_cube_human'
out=Path('/workspace/workspace/outputs/vla7/act_relearned_head.json')
torch.set_num_threads(4);torch.manual_seed(410)
key='observation.images.top'
c=json.loads((base/'config.json').read_text());c.pop('type');c['device']='cpu'
for prop in ('input_features','output_features'):c[prop]={k:PolicyFeature(type=FeatureType(v['type']),shape=tuple(v['shape'])) for k,v in c[prop].items()}
c['normalization_mapping']={k:NormalizationMode(v) for k,v in c['normalization_mapping'].items()};c['pretrained_backbone_weights']=None
m=ACTPolicy(ACTConfig(**c)).eval().requires_grad_(False);m.load_state_dict(load_file(base/'model.safetensors'),strict=True)
original=m.model.action_head; horizon=c['chunk_size']
out=work/'records/act-device.json'
record={'scope':'ALOHA Transfer Cube with a fresh ACT head trained for 1,200 updates using device-resident TTNN AdamW. Only action projection dispatched on TT during TT evaluation.','rollouts':[]}
def save():out.write_text(json.dumps(record,indent=2))
be=TTBackend(device_ids=[0]);head=TTLinear(original,be);m.model.action_head=head
weights=torch.load(root/'generated/act_device_trained.pt',weights_only=True)
for tr,ev in [('device_adamw','cpu'),('device_adamw','tt')]:
  for seed in [0,1,2]:
    m.eval();m.reset();head.load_state_dict(weights);be.enabled=ev=='tt'
    e=gym.make('gym_aloha/AlohaTransferCube-v0',obs_type='pixels_agent_pos')
    obs,_=e.reset(seed=seed);torch.manual_seed(31);done=False;n=0;best=0;success=False;t0=time.monotonic()
    video=Recorder(work/'videos'/f'act-device-{ev}-{seed}.mp4',25)
    while not done:
        img=obs['pixels']['top']
        if n%2==0:video.write(img)
        if not n:digest=hashlib.sha256(img.tobytes()+obs['agent_pos'].tobytes()).hexdigest()
        x=torch.from_numpy(np.array(img)).permute(2,0,1)[None].float()/255
        with torch.no_grad():action=m.select_action({key:x,'observation.state':torch.tensor(obs['agent_pos'][None],dtype=torch.float32)})[0].numpy()
        obs,r,term,trunc,info=e.step(action);n+=1;best=max(best,float(r));success=success or bool(info.get('is_success',term));done=term or trunc
    video.write(obs['pixels']['top']);video.close()
    e.close();record['rollouts'].append(dict(train=tr,eval=ev,seed=seed,initial_observation_sha256=digest,steps=n,success=success,max_reward=best,seconds=time.monotonic()-t0));save();print(tr,ev,seed,n,success,flush=True)
be.close()
