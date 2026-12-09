"""Expand the original one-frame verification to a cyclic head-only run on six recorded frames; identical CPU/Blackhole batches."""
import hashlib,json,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
import torch_xla
from safetensors import safe_open
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
from pcie import check
from worker import mm

root=Path(__file__).resolve().parent
old=Path('/data/s2/minseok/fp32-nov29/tasks/strict')
base=Path('/data/s2/minseok/vla7/downloads/openvla-7b-finetuned-libero-spatial')
f=torch.load(old/'features.pt',weights_only=True)
torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
device=torch_xla.device()
result={'scope':'Frozen FP32 CPU image/text backbone and 31,808 non-action head rows, action 256 rows optimized on selected device. Six real labeled frames from demo_8/9/11, 7 token targets each, deterministic cyclic SGD 1e-4. Anchors 1, 6, 24, 96 updates.','before':check(),'rows':{}}
km=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'];key=next(k for k in km if k.endswith('lm_head.weight'))
with safe_open(base/km[key],framework='pt') as rd:full=rd.get_tensor(key).float()
assert torch.equal(full[31744:32000],f['w'])
all_logits=f['x']@full.T;mx=all_logits.max(-1,keepdim=True).values
outside=torch.cat([all_logits[...,:31744],all_logits[...,32000:]],dim=-1)
part=(outside-mx).exp().sum(-1,keepdim=True)
del all_logits,outside,full
def psum(v):
    while v.shape[-1]>1:v=v[...,0::2]+v[...,1::2]
    return v
def step(h,w,y,maxima,constant):
    blocks=[]
    for sub in w.split(64):
        partial=[mm(a,b.T) for a,b in zip(h.split(1024,dim=1),sub.split(1024,dim=1))]
        blocks.append((partial[0]+partial[1])+(partial[2]+partial[3]))
    z=torch.cat(blocks,dim=1)
    ex=(z-maxima).exp()
    den=psum(ex)+constant
    residual=(ex/den-y)*(1./7.)
    grads=[mm(delta.T,h) for delta in residual.split(32,dim=1)]
    return w-torch.cat(grads)*.0001
def measured(w):
    logits=f['x']@w.T
    shifted=logits-mx
    chosen=shifted.gather(-1,f['targets'][...,None])[:,:,0]
    return ((shifted.exp().sum(-1)+part[:,:,0]).log()-chosen).mean().item()
for mode,dev in [('cpu',torch.device('cpu')),('tt',device)]:
    w=f['w'].to(dev)
    samples=[tuple(t.to(dev) for t in [f['x'][i],F.one_hot(f['targets'][i],256).float(),mx[i],part[i]]) for i in range(6)]
    result['rows'][mode]={'0':{'train_ce':measured(f['w'])}}
    for i in range(1,97):
        h,y,maxima,const=samples[(i-1)%6]
        w=step(h,w,y,maxima,const)
        if mode=='tt':
            if i==1:
                hlo=xm.get_stablehlo([w]);assert not any(t in hlo for t in ['stablehlo.dot','bf16','xf16','xf64','stablehlo.custom_call'])
            torch_xla.sync(wait=True)
        if i in [1,6,24,96]:
            cpu=w.cpu().clone();assert torch.isfinite(cpu).all()
            delta=(cpu-f['w']).abs()
            entry={'train_ce':measured(cpu),'max_update':delta.max().item(),'num_changed':int(delta.count_nonzero())}
            if i==1:entry['vs_original_single_frame_max_delta']=(cpu-torch.load(old/'rl-OpenVLA.pt',weights_only=True)[mode]).abs().max().item()
            if mode=='tt':
                delta_cpu=(cpu-torch.load(root/f'long-cpu-{i}.pt',weights_only=True)).abs();entry['max_cpu_tt_weight_error']=delta_cpu.max().item()
            torch.save(cpu,root/f'long-{mode}-{i}.pt')
            result['rows'][mode][str(i)]=entry
            (root/'long-train.json').write_text(json.dumps(result,indent=2))
            print(mode,i,entry,flush=True)
result['after']=check();result['fallback']=executed_fallback_ops();assert not result['fallback']
(root/'long-train.json').write_text(json.dumps(result,indent=2))
