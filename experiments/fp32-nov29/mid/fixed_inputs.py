"""Fixed-observation comparisons for the public policy and each trained weight snapshot; no simulator-conditioned drift."""
from pathlib import Path
import torch
from resident_ppo import ROOT,Engine,setup,cpu,save
from accurate_ops import patch,AccurateNorm
from decplm_mujoco.backend import AccurateLinear
from mapush_policy import Policy
from low_bits import run as low_bits

from precision_contract import fp32,metric

def infer(pi,obs,device):
    mu=cpu(pi.mean(obs.to(device)));v=cpu(pi.value(obs.to(device)))
    return dict(actor=mu,value=v,command=.5*(.5*mu).clamp(-1,1))

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    x=torch.load(ROOT/'data/native-batch-cpu.pt',weights_only=True)['obs']
    e=Engine('xla')
    table={}
    for label in ('original','cpu','xla'):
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
    for label,pi in [('vector',setup(e)),('native',Policy().to(e.device))]:
        t=fp32(x,'public observation').to(e.device)
        e.ir([fp32(pi.mean(t),'actor output'),fp32(pi.value(t),'critic output')],'public-'+label+'.mlir')
    save('fixed-inputs.json',dict(low_bits=low_bits(e),observations=len(x),weights=table,public_forward_ablation=ablation,counters=e.counters()))
if __name__=='__main__':main()
