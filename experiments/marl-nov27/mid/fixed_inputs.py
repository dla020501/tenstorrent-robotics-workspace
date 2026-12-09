"""Fixed-observation comparisons for the public policy and each trained weight snapshot; no simulator-conditioned drift."""
from pathlib import Path
import torch
from resident_ppo import ROOT,Engine,setup,cpu,save
from accurate_ops import patch,AccurateNorm
from decplm_mujoco.backend import AccurateLinear
from mapush_policy import Policy

def metric(x,y):
    x=x.double().reshape(-1);y=y.double().reshape(-1)
    mask=torch.isfinite(x)&torch.isfinite(y)
    nonfinite=int((~mask).sum())
    if not bool(mask.any()):
        return dict(mae=None,rmse=None,max_abs=None,cosine=None,all_finite=False,nonfinite=nonfinite)
    x,y=x[mask],y[mask];z=x-y
    return dict(mae=float(z.abs().mean()),rmse=float(z.square().mean().sqrt()),max_abs=float(z.abs().max()),
        cosine=float(torch.nn.functional.cosine_similarity(x,y,dim=0)),all_finite=nonfinite==0,nonfinite=nonfinite)

def infer(pi,obs,device):
    mu=cpu(pi.mean(obs.to(device)));v=cpu(pi.value(obs.to(device)))
    return dict(actor=mu,value=v,command=.5*(.5*mu).clamp(-1,1))

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    x=torch.load(ROOT/'data/native-batch-cpu.pt',weights_only=True)['obs']
    e=Engine('xla')
    table={}
    for label in ('original','cpu','xla','online'):
        ref=Policy();tt=setup(e)
        if label!='original':
            sd=torch.load(ROOT/'data'/f'{label}-trained.pt',weights_only=True);ref.load_state_dict(sd);tt.load_state_dict(sd)
        a=infer(ref,x,torch.device('cpu'));b=infer(tt,x,e.device);e.sync()
        table[label]={k:metric(a[k],b[k]) for k in a}
    ablation={}
    ref=Policy()
    expected=infer(ref,x,torch.device('cpu'))
    for typ in ('unpatched','pairwise_linear_only','pairwise_layernorm_only'):
        pi=Policy()
        for n,m in list(pi.named_modules()):
            if typ=='pairwise_linear_only' and isinstance(m,torch.nn.Linear):pi.set_submodule(n,AccurateLinear.from_linear(m))
            if typ=='pairwise_layernorm_only' and isinstance(m,torch.nn.LayerNorm):pi.set_submodule(n,AccurateNorm(m))
        pi=pi.to(e.device)
        vals=infer(pi,x,e.device);e.sync()
        ablation[typ]={k:metric(expected[k],vals[k]) for k in vals}
    save('fixed-inputs.json',dict(observations=len(x),weights=table,public_forward_ablation=ablation,counters=e.counters()))
if __name__=='__main__':main()
