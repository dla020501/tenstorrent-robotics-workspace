import torch,sys
from omegaconf import OmegaConf
from common import *
sys.path.insert(0,str(OLD/'src/HumanVLA'))
from models.dagger.vla_network import VLANetwork
cfg=OmegaConf.load(OLD/'src/HumanVLA/cfg/student_rearrangement.yaml').student_network
cfg.prop_dim=223;cfg.text_dim=768
net=VLANetwork(cfg).eval().requires_grad_(False);torch.set_num_threads(3)
ck=OLD/'downloads/HumanVLA/student.pth'
sd=torch.load(ck,map_location='cpu',weights_only=True)['weight'];net.load_state_dict(sd,strict=True)
be=TTBackend()
head=TTLinear(net.actor_mlp[-1],be);net.actor_mlp[-1]=head;head.requires_grad_(True)
torch.manual_seed(33)
obs=[torch.randn(8,223),torch.randn(8,3,256,256),torch.randn(8,768),torch.zeros(8,28)]
target=torch.zeros(8,28)
init=snap(head);pred={};grads={};trained={};after={};r={}
for mode in ('cpu','tt'):
    be.enabled=mode=='tt';head.load_state_dict(init)
    with torch.no_grad():pred[mode]=fp(net(*obs));before=(pred[mode]-target).square().mean().item()
    losses=[]
    for step in range(2):
        head.zero_grad();ix=slice(2*step,2*step+2)
        loss=(fp(net(*[t[ix] for t in obs]))-target[ix]).square().mean()
        fp(loss).backward();gs=gradient(head)
        if step==0:grads[mode]=gs
        update(head,be,mode,.0001,gs);losses.append(loss.item())
    with torch.no_grad():after[mode]=fp(net(*obs))
    trained[mode]=snap(head);torch.save(trained[mode],ROOT/'weights'/('human-'+mode+'.pt'))
    r[mode]=dict(before=before,after=(after[mode]-target).square().mean().item(),step_losses=losses,changed=metric(flatten(init),flatten(trained[mode])))
cross={}
for t in ('cpu','tt'):
    head.load_state_dict(trained[t]);be.enabled=False
    with torch.no_grad():a=net(*obs);be.enabled=True;b=net(*obs)
    cross[t]=metric(a,b)
be.close()
save('human',dict(scope='Published HumanVLA student; all state_dict entries loaded with strict=True; actual 1024x28 action readout; rest FP32 CPU. Synthetic observations and zero actions, no teacher demonstrations.',checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),loaded=len(sd),trainable=sum(p.numel() for p in head.parameters()),actions=metric(pred['cpu'],pred['tt']),trained_actions_same_weights=cross,first_grad=metric(flatten(grads['cpu']),flatten(grads['tt'])),updated_weights=metric(flatten(trained['cpu']),flatten(trained['tt'])),initial_sha256=digest(init),training=r,hardware=dict(be.counts),rollouts=[]))
