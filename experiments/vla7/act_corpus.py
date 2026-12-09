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
root=Path(__file__).parent.resolve();ds=root/'demos/aloha_sim_transfer_cube_human'
base=root/'downloads/act_aloha_sim_transfer_cube_human'
out=Path('/workspace/workspace/outputs/vla7/act_relearned_head.json')
torch.set_num_threads(4);torch.manual_seed(410)
key='observation.images.top'
c=json.loads((base/'config.json').read_text());c.pop('type');c['device']='cpu'
for prop in ('input_features','output_features'):c[prop]={k:PolicyFeature(type=FeatureType(v['type']),shape=tuple(v['shape'])) for k,v in c[prop].items()}
c['normalization_mapping']={k:NormalizationMode(v) for k,v in c['normalization_mapping'].items()};c['pretrained_backbone_weights']=None
m=ACTPolicy(ACTConfig(**c)).eval().requires_grad_(False);m.load_state_dict(load_file(base/'model.safetensors'),strict=True)
original=m.model.action_head; horizon=c['chunk_size']
record={'scope':'Previously trained ACT backbone frozen in inference mode; discard the released output head and learn all 7182 fresh output parameters from normalized demonstration actions. Episode split 0..39 / 40..49. No latent posterior, no backbone or CVAE retraining. Real ALOHA camera and action data, same minibatch sequence on both backends.', 'dataset_revision':'8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed','observations_per_episode':16,'horizon':horizon,'train_episodes':40,'heldout_episodes':10,'training':{},'rollouts':[]}
def save():out.write_text(json.dumps(record,indent=2))
cache=root/'generated/act_corpus_features.pt'
if not cache.exists():
    allx=[[],[]];ally=[[],[]]
    @torch.no_grad()
    def capture(mod,inputs):stash.append(inputs[0].detach().float().clone())
    handle=original.register_forward_pre_hook(capture)
    for ep in range(50):
        parquet=pq.read_table(ds/'data/chunk-000'/f'episode_{ep:06d}.parquet')
        a=torch.tensor(parquet['action'].to_pylist());st=torch.tensor(parquet['observation.state'].to_pylist())
        normalized=m.normalize_targets({'action':a})['action'].float()
        with av.open(str(ds/'videos/chunk-000'/key/f'episode_{ep:06d}.mp4')) as v:
            for t,frame in enumerate(v.decode(video=0)):
                if t%25 or t>=len(st):continue
                img=torch.from_numpy(frame.to_ndarray(format='rgb24')).permute(2,0,1)[None].float()/255
                stash=[]
                with torch.no_grad():m.predict_action_chunk({key:img,'observation.state':st[t:t+1]})
                n=min(horizon,len(st)-t);s=int(ep>=40)
                allx[s].append(stash[0][0,:n]);ally[s].append(normalized[t:t+n])
        if (ep+1)%10==0: print('cached episodes',ep+1,flush=True)
    handle.remove()
    torch.save([(torch.cat(x),torch.cat(y)) for x,y in zip(allx,ally)],cache)
train,val=torch.load(cache,weights_only=True)
record['train_feature_rows']=len(train[0]);record['heldout_feature_rows']=len(val[0])
torch.manual_seed(82)
new=nn.Linear(original.in_features,original.out_features);initial={k:v.detach().clone() for k,v in new.state_dict().items()}
be=TTBackend(device_ids=[0]);head=TTLinear(new,be);m.model.action_head=head
states={};batch_size=512;updates=1200
record.update(batch_size=batch_size,updates=updates,optimizer='AdamW lr0.001 weight_decay0.01 L1')
def score():
    x,y=val
    with torch.no_grad():
        return sum((head(xx)-yy).abs().sum().item() for xx,yy in zip(x.split(512),y.split(512)))/y.numel()
for mode in ('cpu','tt'):
    head.load_state_dict(initial);be.enabled=mode=='tt';opt=torch.optim.AdamW(head.parameters(),lr=.001)
    rng=torch.Generator().manual_seed(12);record['training'][mode]={'heldout_l1':{'0':score()}};save()
    for step in range(1,updates+1):
        inds=torch.randint(len(train[0]),(batch_size,),generator=rng)
        opt.zero_grad();loss=F.l1_loss(head(train[0][inds]),train[1][inds]);loss.backward();opt.step()
        if step in (100,400,1200):
            record['training'][mode]['heldout_l1'][str(step)]=score();save();print(mode,step,record['training'][mode],flush=True)
    states[mode]={k:v.detach().clone() for k,v in head.state_dict().items()}
record['tt_counts']=dict(be.counts);record['max_weight_difference']=max((states['cpu'][k]-states['tt'][k]).abs().max().item() for k in states['cpu'])
save()
for tr,ev in [('untrained','cpu'),('untrained','tt'),('cpu','cpu'),('cpu','tt'),('tt','cpu'),('tt','tt')]:
  for seed in ([0] if tr=='untrained' else [0,1,2]):
    m.eval();m.reset();head.load_state_dict(initial if tr=='untrained' else states[tr]);be.enabled=ev=='tt'
    e=gym.make('gym_aloha/AlohaTransferCube-v0',obs_type='pixels_agent_pos')
    obs,_=e.reset(seed=seed);torch.manual_seed(31);done=False;n=0;best=0;success=False;t0=time.monotonic()
    while not done:
        img=obs['pixels']['top']
        if not n:digest=hashlib.sha256(img.tobytes()+obs['agent_pos'].tobytes()).hexdigest()
        x=torch.from_numpy(np.array(img)).permute(2,0,1)[None].float()/255
        with torch.no_grad():action=m.select_action({key:x,'observation.state':torch.tensor(obs['agent_pos'][None],dtype=torch.float32)})[0].numpy()
        obs,r,term,trunc,info=e.step(action);n+=1;best=max(best,float(r));success=success or bool(info.get('is_success',term));done=term or trunc
    e.close();record['rollouts'].append(dict(train=tr,eval=ev,seed=seed,initial_observation_sha256=digest,steps=n,success=success,max_reward=best,seconds=time.monotonic()-t0));save();print(tr,ev,seed,n,success,flush=True)
be.close()
