import sys,json
from pathlib import Path
import torch
from torch import nn
from omegaconf import OmegaConf
from tt_smolvla.tt_backend import TTBackend,TTLinear
root=Path(__file__).parent;sys.path.insert(0,str(root/'src/HumanVLA'))
from models.dagger.vla_network import VLANetwork
cfg=OmegaConf.load(root/'src/HumanVLA/cfg/student_rearrangement.yaml').student_network
cfg.prop_dim=223;cfg.text_dim=768
net=VLANetwork(cfg);net.load_state_dict(torch.load(root/'downloads/HumanVLA/student.pth',map_location='cpu',weights_only=True)['weight'])
net.eval().requires_grad_(False);torch.set_num_threads(3)
be=TTBackend(device_ids=[0])
for parent in list(net.modules()):
    for key,m in list(parent.named_children()):
        if isinstance(m,nn.Linear):setattr(parent,key,TTLinear(m,be))
torch.manual_seed(33)
obs=[torch.randn(2,223),torch.randn(2,3,256,256),torch.randn(2,768),torch.zeros(2,28)]
target=torch.zeros(2,28)
head=net.actor_mlp[-1].requires_grad_(True);initial={k:v.clone() for k,v in head.state_dict().items()}
results={};actions={}
for mode in ['cpu','tt']:
    be.enabled=mode=='tt';head.load_state_dict(initial);head.zero_grad()
    a=net(*obs);actions[mode]=a.detach()
    loss=(a-target).square().mean();loss.backward()
    opt=torch.optim.SGD(head.parameters(),lr=0.0001);opt.step()
    with torch.no_grad():after=net(*obs).square().mean().item()
    results[mode]={'before':loss.item(),'after':after}
d=actions['cpu']-actions['tt']
results.update(synthetic=True,checkpoint='humanvla.pth official student',shape=list(d.shape),mae=float(abs(d).mean()),maxabs=float(abs(d).max()),tt_ops=dict(be.counts),trainable=sum(x.numel() for x in head.parameters()))
Path('/workspace/workspace/outputs/vla7/human.json').write_text(json.dumps(results,indent=2));be.close()
