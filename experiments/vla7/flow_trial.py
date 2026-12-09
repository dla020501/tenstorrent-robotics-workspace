import sys,json,copy,os
from pathlib import Path
import numpy as np, torch,zarr
from torch import nn
from omegaconf import OmegaConf
from tt_smolvla.tt_backend import TTBackend,TTLinear
root=Path(__file__).parent.resolve();sys.path.insert(0,str(root/'src/FlowPolicy/FlowPolicy'))
from flow_policy_3d.policy.flowpolicy import FlowPolicy
from flow_policy_3d.model.common.normalizer import LinearNormalizer
torch.set_num_threads(4)
data=zarr.open(str(root/'demos/flow/adroit_hammer_expert.zarr'),'r');state=data['data/state'][:];act=data['data/action'][:];cloud=data['data/point_cloud'][:];ends=data['meta/episode_ends'][:]
cfgdir=root/'src/FlowPolicy/FlowPolicy/flow_policy_3d/config'
cfg=OmegaConf.load(cfgdir/'flowpolicy.yaml');meta=OmegaConf.load(cfgdir/'task/adroit_hammer.yaml').shape_meta
cfg.shape_meta=meta
params=OmegaConf.to_container(cfg.policy,resolve=True);params.pop('_target_')
params['shape_meta']=meta
params['pointcloud_encoder_cfg']=OmegaConf.create(params['pointcloud_encoder_cfg'])
norm=LinearNormalizer()
norm.fit(data={'action':act[:ends[-2]],'point_cloud':cloud[:ends[-2]],'agent_pos':state[:ends[-2]]},last_n_dims=1,mode='limits')
def getbatch(t):
    return {'action':torch.tensor(act[t:t+4][None]).float(),'obs':{'point_cloud':torch.tensor(cloud[t:t+4][None]).float(),'agent_pos':torch.tensor(state[t:t+4][None]).float()}}
samples=[getbatch(25),getbatch(int(ends[0])+25),getbatch(int(ends[-2])+25)]
be=TTBackend(device_ids=[0])
output=Path('/workspace/workspace/outputs/vla7/flow.json')
res={'checkpoint':'random initialization; 2 matched updates of all parameters','samples':[25,int(ends[0])+25,int(ends[-2])+25],'training':{},'rollouts':[]}
def make():
    torch.manual_seed(11);m=FlowPolicy(**params);m.set_normalizer(norm)
    for parent in list(m.modules()):
        for k,l in list(parent.named_children()):
            if isinstance(l,nn.Linear):setattr(parent,k,TTLinear(l,be))
    return m
def loss(m,i):
    torch.manual_seed(88+i);return m.compute_loss(samples[i])[0]
def predict(m,i):
    torch.manual_seed(88+i);return m.predict_action({k:v[:,:2] for k,v in samples[i]['obs'].items()})['action'].detach()
if __name__=='__main__':
    actions={};trained={}
    for mode in ['cpu','tt']:
        be.enabled=mode=='tt';m=make()
        opt=torch.optim.AdamW(m.parameters(),lr=1e-4,betas=(.95,.999),eps=1e-8,weight_decay=1e-6,foreach=False)
        with torch.no_grad():v0=[float(loss(m,i)) for i in range(3)];actions[mode]=predict(m,2)
        for i in range(2):
            opt.zero_grad();l=loss(m,i);l.backward();opt.step()
        with torch.no_grad():vf=[float(loss(m,i)) for i in range(3)]
        res['training'][mode]={'before':v0,'after':vf,'trainable':sum(p.numel() for p in m.parameters() if p.requires_grad)}
        print(mode,res['training'][mode],flush=True);output.write_text(json.dumps(res,indent=2))
        torch.save(m.state_dict(),root/'downloads'/('flow-trained-'+mode+'.pt'))
        del opt,m
        for _,cached in list(be.cache.values()):be.tt.deallocate(cached)
        be.cache.clear()
    d=actions['cpu']-actions['tt'];res.update(mae=float(abs(d).mean()),maxabs=float(abs(d).max()),counts=dict(be.counts));output.write_text(json.dumps(res,indent=2));be.close()
