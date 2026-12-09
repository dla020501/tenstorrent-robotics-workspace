"""Capture real hidden states and incoming gradients of the same policy layer from its training loss."""
from pathlib import Path
import sys, torch, os
from torch import nn
D=Path(__file__).resolve().parent
G=Path('/data/s2/minseok/port-nov30/regression')
E=Path('/data/s2/minseok/port-nov30/expert')
name=sys.argv[1]
def original(mod,unused=None):
    assert type(mod) is nn.Linear, type(mod)
    return mod
def capture(head,loss,lr,provenance):
    xs=[];ys=[]
    def hook(mod,inputs,output):
        xs.append(inputs[0].detach().clone())
        output.retain_grad();ys.append(output)
    h=head.register_forward_hook(hook)
    score=loss()
    score.backward();h.remove()
    assert len(ys)==1,len(ys)
    obj=dict(x=xs[0].reshape(-1,head.in_features),w=head.weight.detach().clone(),dy=ys[0].grad.detach().reshape(-1,head.out_features),
             b=None if head.bias is None else head.bias.detach().clone(),y=ys[0].detach().reshape(-1,head.out_features),
             gold_weight_grad=head.weight.grad.detach().clone(),loss=score.detach().item(),lr=lr,provenance=provenance)
    assert obj['dy'].abs().max()>0
    torch.save(obj,D/'fixtures'/f'{name}.pt')
    print(name,score.item(),tuple(obj['x'].shape),tuple(obj['w'].shape),flush=True)
def context(source,path):
    env={'__file__':str(path),'__name__':'__main__','original':original}
    exec(compile(source,str(path),'exec'),env)
    return env
if name in ['dexvla','divla']:
    src=G/'dex.py'
    text=src.read_text().split('    assert all(p.dtype==torch.float32')[0]
    text=text.replace('[(47,24),(47,68),(48,42)]+[(48,t) for t in (0,64,128,192,256,320)]','[(47,24)]').replace('head=TTLinear(getattr(parent,layer),be)','head=original(getattr(parent,layer))')
    ctx=context(text,src);capture(ctx['head'],lambda:ctx['loss'](0),.0001,'Author diffusion loss on episode 47, window at step 24, noise seed 210. DexVLA PyTorch FP32 timestep adaptation, Stage 1, initialized last layer; Diffusion-VLA initialized U-Net from author code.')
elif name=='edgevla':
    src=G/'edge_train.py';text=src.read_text().split('r={};previous=')[0].replace('[(8,24),(9,48),(46,32)]+[(ep,32) for ep in (0,1,2,3,4,5,6,7,10,11,12,13)]','[(8,24)]').replace('head=TTLinear(projector.projector[2],be)','head=original(projector.projector[2])')
    ctx=context(text,src);capture(ctx['head'],lambda:ctx['forward'](0),.0001,'LIBERO Spatial demo 8 frame 24, full Qwen action-token CE through registered native EdgeVLA MLPProjector linear; initialized projector, replacement decoder.')
elif name=='humanvla':
    src=G/'human_motion.py';text=src.read_text().split('r={};saved=')[0].replace('head=TTLinear(net.actor_mlp[-1],be)','head=original(net.actor_mlp[-1])')
    ctx=context(text,src);idx=ctx['split'][:32]
    capture(ctx['head'],lambda:(ctx['action'](ctx['pa'][idx],ctx['aa'][idx])-ctx['aa'][idx+1]).square().mean(),.001,'32 OMOMO 011 training samples; real proprioception and source student checkpoint, blank RGB/no language, supervised next-joint target.')
elif name=='dreamvla':
    src=E/'dream_save.py';text=src.read_text().split('obs=[];ys=[]')[0].replace('head=TTLinear(m.action_model.net.final_layer.linear,be)','head=original(m.action_model.net.final_layer.linear)')
    ctx=context(text,src);f=ctx['h5py'].File(ctx['p']);q=f['data/demo_8'];o=q['obs'];t=24;np=ctx['np']
    ctx['estimate'](ctx['task'],o['agentview_rgb'][t][::-1,::-1],o['eye_in_hand_rgb'][t][::-1,::-1],np.r_[o['ee_states'][t],o['gripper_states'][t]])
    z=ctx['conditions'][-1][:1].clone();ctx['handle'].remove();a=q['actions'][t+1:t+4].copy();a[:,6]=(a[:,6]+1)/2
    torch.manual_seed(33);capture(ctx['head'],lambda:ctx['m'].action_model.loss(torch.tensor(a[None],dtype=torch.float32),z),.0001,'Author DiT.loss and final linear, released LIBERO Object checkpoint, demo 8 frame 24, seed 33. Frozen vision uses original evaluation mixed precision.')
