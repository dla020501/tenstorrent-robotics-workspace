import sys,json,copy,os
from pathlib import Path
import numpy as np, torch,zarr
from torch import nn
from omegaconf import OmegaConf
from common import *
root=OLD;sys.path.insert(0,str(root/'src/FlowPolicy/FlowPolicy'))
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
be=TTBackend()
class ConvReadout(nn.Module):
    def __init__(self,conv):
        super().__init__()
        assert conv.kernel_size==(1,) and conv.groups==1 and conv.stride==(1,) and conv.padding==(0,)
        self.weight=conv.weight;self.bias=conv.bias
    def forward(self,x):
        if not be.enabled:return torch.nn.functional.conv1d(fp(x),self.weight,self.bias)
        from tt_smolvla.tt_backend import _Linear
        return _Linear.apply(fp(x).transpose(1,2),self.weight[:,:,0],self.bias,be).transpose(1,2).contiguous()
def build():
    torch.manual_seed(11);m=FlowPolicy(**params)
    m.set_normalizer(norm)
    ck=root/'generated/flow-extended-cpu.pt'
    m.load_state_dict(torch.load(ck,mmap=True,weights_only=True,map_location='cpu'),strict=True)
    m.eval().requires_grad_(False)
    h=ConvReadout(m.model.final_conv[-1]);m.model.final_conv[-1]=h;h.requires_grad_(True)
    assert all(p.dtype==torch.float32 for p in m.parameters())
    return m,h
def loss(m,i):
    torch.manual_seed(88+i);return fp(m.compute_loss(samples[i])[0])
def predict(m,i):
    torch.manual_seed(88+i);return fp(m.predict_action({k:v[:,:2] for k,v in samples[i]['obs'].items()})['action']).detach()
def train():
    m,head=build();init=snap(head);pred={};gs={};weights={};r={}
    for mode in ('cpu','tt'):
        be.enabled=mode=='tt';head.load_state_dict(init)
        with torch.no_grad():before=[loss(m,i).item() for i in range(3)];pred[mode]=predict(m,2)
        for i in range(2):
            head.zero_grad();loss(m,i).backward();d=gradient(head)
            if i==0:gs[mode]=d
            update(head,be,mode,.0001,d)
        with torch.no_grad():after=[loss(m,i).item() for i in range(3)]
        weights[mode]=snap(head);torch.save(weights[mode],ROOT/'weights'/('flow-'+mode+'.pt'))
        r[mode]=dict(before=before,after=after,changed=metric(flatten(weights[mode]),flatten(init)))
        print(mode,r[mode],flush=True)
    cross={}
    for tr in weights:
        head.load_state_dict(weights[tr]);be.enabled=False
        with torch.no_grad():a=predict(m,2);be.enabled=True;b=predict(m,2)
        cross[tr]=metric(a,b)
    be.close()
    ck=root/'generated/flow-extended-cpu.pt'
    with ck.open('rb') as fd: fhash=hashlib.file_digest(fd,'sha256').hexdigest()
    save('flow',dict(scope='Full upstream FlowPolicy from earlier 128-minibatch CPU checkpoint, shared unchanged; two new FP32 SGD updates to final native time-wise 1x1 convolution; other weights frozen on CPU. Real Adroit-Hammer expert windows, separate validation episode.',base_sha256=fhash,trainable=sum(p.numel() for p in head.parameters()),total=sum(p.numel() for p in m.parameters()),initial_sha256=digest(init),training=r,initial_actions=metric(pred['cpu'],pred['tt']),trained_actions_same_weights=cross,first_gradient=metric(flatten(gs['cpu']),flatten(gs['tt'])),updated_params=metric(flatten(weights['cpu']),flatten(weights['tt'])),hardware=dict(be.counts)))
if __name__=='__main__':train()
