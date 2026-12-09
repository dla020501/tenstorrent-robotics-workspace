import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import ttnn
from safetensors.torch import save_file
from tt_vla_jepa.reference.action_head import ActionHead
from tt_vla_jepa.reference.weights import LazyCheckpoint
from tt_vla_jepa.ttaw.device import open_device,close_device

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from train import save_checkpoint


def velocity(token, cond, action, step, head):
    const = head.prepare(cond)
    table = head.tables[step]
    x = torch.cat((token[None],head.future,head.encode_actions(action,table)))
    out = head.dit(x,table,const)[-7:]
    return F.linear(F.relu(F.linear(out,*head.dec1)),*head.dec2)


def load_data(root):
    stats=json.loads(Path('/workspace/vla-jepa-base-p150/demo/harness/official_libero_action_stats.json').read_text())['action']
    lo,hi=torch.tensor(stats['min']),torch.tensor(stats['max'])
    groups=[[],[]]
    for p in sorted(root.glob('demo_*.pt')):
        ep=int(p.stem[-2:])
        demo=torch.load(p)
        s=torch.load(root/'state'/p.with_suffix('.state').name)
        raw=demo['action']
        a=(2*(raw-lo)/(hi-lo)-1).clamp(-1,1)
        a[...,6]=(raw[...,6]<0).float()
        groups[int(ep>=46)].append((s,demo['cond'],a))
    return [tuple(torch.cat(v) for v in zip(*rows)) for rows in groups]


def validation(weights, val, head):
    g=torch.Generator().manual_seed(3010)
    results=[]
    for i in range(16):
        idx=torch.randint(len(val[0]),(8,),generator=g)
        s,c,goal=(v[idx].float() for v in val)
        k=i%4
        noise=torch.randn(goal.shape,generator=g)
        h=F.relu(F.linear(s,*weights[:2]))
        token=F.linear(h,*weights[2:])
        pred=torch.vmap(velocity,in_dims=(0,0,0,None,None))(token,c,torch.lerp(noise,goal,k/4),k,head)
        results.append((pred-(goal-noise)).square().mean())
    return float(torch.stack(results).mean())


def export_encoder(a,b):
    return [a[:8].T.contiguous(),a[8].contiguous(),b[:1024].T.contiguous(),b[1024].contiguous()]


def train_encoder(backend,root,work,dataset):
    checkpoint=root/'state'/backend
    head=ActionHead(LazyCheckpoint(str(checkpoint)),True)
    a=F.pad(torch.cat((head.state1[0].T,head.state1[1][None])),(0,0,0,23))
    b=F.pad(torch.cat((head.state2[0].T,head.state2[1][None])),(0,0,0,31))
    extra=torch.zeros(32,32)
    extra[:,0]=1
    npu=backend=='npu'
    ops=ttnn if npu else torch
    config={}
    metrics={0:validation(export_encoder(a,b),dataset[1],head)}
    print(backend,0,metrics[0],flush=True)
    if npu:
        device=open_device(device_id=0,dispatch='eth',allow_fallback=False)
        upload=dict(device=device,layout=ttnn.TILE_LAYOUT,dtype=ttnn.float32)
        config['compute_kernel_config']=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                            math_approx_mode=False,fp32_dest_acc_en=True)
        a,b,extra=[ttnn.from_torch(v,**upload) for v in (a,b,extra)]
        choice=json.loads((work/'cpu-training.json').read_text())['selected_update']
        print('training',device.arch(),device.id(),flush=True)
    avg=[ops.zeros_like(a),ops.zeros_like(b)]
    sq=[ops.zeros_like(a),ops.zeros_like(b)]
    generator=torch.Generator().manual_seed(84306)
    val_best=float('inf')
    train=dataset[0]
    for step in range(1,321):
        k=(step-1)%4
        idx=torch.randint(len(train[0]),(8,),generator=generator)
        s,c,goal=(v[idx].float() for v in train)
        nz=torch.randn(goal.shape,generator=generator)
        x=F.pad(F.pad(s,(0,1),value=1),(0,23,0,24))
        if npu:
            x=ttnn.from_torch(x,**upload)
        u=ops.matmul(x,a,**config)
        hidden=ops.relu(u)
        augmented=ttnn.concat([hidden,extra],dim=1) if npu else torch.cat((hidden,extra),dim=1)
        token=ops.matmul(augmented,b,**config)
        host=(ttnn.to_torch(token) if npu else token)[:8].detach().requires_grad_()
        pred=torch.vmap(velocity,in_dims=(0,0,0,None,None))(host,c,torch.lerp(nz,goal,k/4),k,head)
        loss=(pred-(goal-nz)).square().mean()
        dt=F.pad(torch.autograd.grad(loss,host)[0],(0,0,0,24))
        assert torch.isfinite(dt).all()
        if npu:
            dt=ttnn.from_torch(dt,**upload)
        dh=ops.matmul(dt,ops.transpose(b,-2,-1),**config)[:,:1024]*ops.gt(u,0.)
        ga=ops.matmul(ops.transpose(x,-2,-1),dh,**config)
        gb=ops.matmul(ops.transpose(augmented,-2,-1),dt,**config)
        for j,g in enumerate((ga,gb)):
            avg[j]=avg[j]*.9+g*.1
            sq[j]=sq[j]*.999+g*g*.001
        factor=(1-.999**step)**.5/(1-.9**step)
        a=a-(avg[0]/(ops.sqrt(sq[0])+1.e-8))*(.002*factor)
        b=b-(avg[1]/(ops.sqrt(sq[1])+1.e-8))*(.002*factor)
        if step%40==0:
            print(backend,step,'batch_mse',float(loss.detach()),flush=True)
        if step not in (80,160,320):
            continue
        aa,bb=(ttnn.to_torch(a),ttnn.to_torch(b)) if npu else (a,b)
        weights=[v.bfloat16().float() for v in export_encoder(aa,bb)]
        value=validation(weights,dataset[1],head)
        print(backend,step,'validation',value,flush=True)
        metrics[step]=value
        if (npu and step==choice) or (not npu and value<val_best):
            chosen,val_best=step,value
            keys=['layer1.weight','layer1.bias','layer2.weight','layer2.bias']
            delta={'model.action_model.state_encoder.'+key:w.contiguous().bfloat16() for key,w in zip(keys,weights)}
    if npu:
        close_device(device)
    result=dict(backend=backend,loss_by_step=metrics,selected_update=chosen,seed=84306,batch_size=8,
                steps=320,training='native state encoder forward,backward and Adam on named backend; frozen DiT VJP on CPU',
                validation='128 fixed held-out demonstration windows; flow velocity MSE')
    (work/(backend+'-training.json')).write_text(json.dumps(result,indent=2))
    save_file(delta,work/(backend+'.safetensors'))
    save_checkpoint(checkpoint,root/'state'/'encoder'/backend,delta)


if __name__ == '__main__':
    torch.set_num_threads(8)
    root=Path('/data/s2/minseok/vla-jepa/single-task')
    work=Path(__file__).parent
    dataset=load_data(root)
    for backend in ('cpu','npu'):
        if not (root/'state'/'encoder'/backend/'model.safetensors').exists():
            train_encoder(backend,root,work,dataset)
