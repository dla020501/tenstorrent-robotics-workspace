"""Device-resident replay update; compare the specialized one-step math with the three upstream CPU trainers."""
from pathlib import Path
import json,os
import torch
import torch.nn.functional as F
import torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
from worker import mm
out=Path(__file__).parent/'strict'
torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
f=torch.load(out/'features.pt',weights_only=True)
x0=f['x'];w0=f['w'];ids=f['targets'];labels=F.one_hot(ids,256).float().reshape(42,256)
reward=torch.tensor(f['rewards'],dtype=torch.float32)
a=reward.view(3,2);advantage=((a-a.mean(1,keepdim=True))/(a.std(1,keepdim=True)+1e-6)).reshape(6,1)
cpu_logits=F.linear(x0,w0);old=cpu_logits.log_softmax(-1).gather(-1,ids.unsqueeze(-1)).squeeze(-1)
pivot=cpu_logits.reshape(-1,256).max(-1,keepdim=True).values
def psum(x,dim):
    z=x.movedim(dim,-1);k=z.shape[-1];p=1<<(k-1).bit_length()
    z=F.pad(z,(0,p-k))
    while z.shape[-1]>1:
        z=z.reshape(*z.shape[:-1],z.shape[-1]//2,2)
        z=z[...,0]+z[...,1]
    return z.movedim(-1,dim)
def forward(x,w):
    rows=[]
    for a in x.split(7):
        pieces=[]
        for b in w.split(32):
            parts=[mm(c,d.T) for c,d in zip(a.split(1024,1),b.split(1024,1))]
            pieces.append((parts[0]+parts[1])+(parts[2]+parts[3]))
        rows.append(torch.cat(pieces,1))
    return torch.cat(rows,0)
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
refs=json.loads((out/'rl.json').read_text())['methods']
result={'protocol':'Same 42 recorded token decisions and checkpoint as upstream trainer runs. One replay update. Group advantages, old reference log-probabilities and constant softmax shift are prepared on CPU. FP32 forward, entropy, critic at initial zero state, gradient, clipping and SGD on selected device. Verified ratios are inside the unclipped region on this batch. These resident weights are not the checkpoints used for the separate four-arm rollout.','methods':{}}
for name,dev in [('cpu','cpu'),('tt',torch_xla.device())]:
    x,w,hot,oldlp,adv,base,rews=[t.to(dev) for t in [x0.reshape(42,4096),w0,labels,old,advantage,pivot,reward]]
    logits=forward(x,w);raw=logits-base;ex=raw.exp();normal=psum(ex,1);probs=ex/normal;lp=raw-normal.log();chosen=psum(hot*lp,1).reshape(6,7)
    ent=-psum(probs*lp,1);pgrad=hot-probs
    # Evaluate the exact first update for the released replay; assert its clip regime below.
    for method in refs:
        if method=='RL4VLA':
            ratios=(psum(chosen,1)-psum(oldlp,1)).exp()
            loss=-psum((ratios*adv).reshape(-1),0)/6+psum(rews.square(),0)/12-.01*psum(ent.reshape(-1),0)/42
            coefficient=(-ratios*adv/6).expand(6,7).reshape(42,1)
            gl=pgrad*coefficient+.01/42*probs*(lp+ent)
            last=x.reshape(6,7,4096)[:,-1]
            # Huber dL/dv at zero critic for rewards 0 and 1, both equal at the boundary.
            cv=-rews/6;gc=mm(cv.reshape(1,6),last);gb=psum(cv,0)
        else:
            ratios=(chosen-oldlp).exp()
            loss=-psum((ratios*adv).reshape(-1),0)/42
            gl=pgrad*(-ratios*adv/42).reshape(42,1)
        lo,hi=ratios.cpu().min().item(),ratios.cpu().max().item()
        assert .8<lo and hi<1.2
        gs=[];norms=[]
        for g in gl.split(16,1):
            grad=mm(g.T,x);gs.append(grad);norms.append(psum(grad.square().reshape(-1),0))
        square=psum(torch.cat(norms),0)
        if method=='RL4VLA':square=square+psum(gc.square().reshape(-1),0)+gb.square()
        n=square.sqrt()
        if method=='RL4VLA':
            inv=(1./(n+1.e-6));scale=torch.minimum(torch.ones_like(inv),inv)
        else:scale=torch.ones_like(n)
        updated=[v-1.e-5*scale*g for v,g in zip(w.split(16),gs)]
        if name=='tt':
            hlo=xm.get_stablehlo(updated);assert all(t not in hlo for t in ('stablehlo.dot','xf64','bf16','xf16','stablehlo.custom_call'))
            (out/f'{method}-resident-ir.txt').write_text(json.dumps({'f32':True,'dot_general':hlo.count('stablehlo.dot_general'),'multiply':hlo.count('stablehlo.multiply'),'add':hlo.count('stablehlo.add'),'chars':len(hlo)}))
        ww=torch.cat(updated).cpu();ref=torch.load(out/f'rl-{method}.pt',weights_only=True)['cpu'];delta=(ww-ref).abs()
        assert torch.isfinite(ww).all() and delta.max()<1e-6
        rec={'loss_f32':loss.cpu().item(),'upstream_cpu_loss':refs[method]['cpu']['loss'],'gradient_norm':n.cpu().item(),'ratio_min':lo,'ratio_max':hi,'max_delta_to_upstream_cpu':delta.max().item(),'mae_to_upstream_cpu':delta.mean().item(),'max_update':(ww-w0).abs().max().item()}
        result['methods'].setdefault(method,{})[name]=rec
        result['fallback_ops']=executed_fallback_ops() if name=='tt' else []
        (out/'rl_resident.json').write_text(json.dumps(result,indent=2))
