"""Compare the HumanoidBench TD-MPC2 dynamics block, with two research edits."""
import copy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch_xla
import torch_xla.debug.metrics as metrics

out = Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'humanoid-bench'/'tdmpc2'))
from tdmpc2.common.layers import SimNorm, mlp, ShiftAug

case = sys.argv[1]
torch.set_num_threads(1)
torch.manual_seed(1729)
device = torch_xla.device()
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
metrics.clear_all()
report = {'case': case,'torch':torch.__version__,'torch_xla':torch_xla.__version__,'device':str(device)}
if case == 'rgb':
    images = torch.arange(4*3*64*64).reshape(4,3,64,64).float().remainder(256)
    x=ShiftAug()(images.to(device))
    torch_xla.sync(wait=True)
    report.update(shape=list(x.shape), finite=bool(torch.isfinite(x.cpu()).all()))
else:
    horizon = 1 if case=='one' else 3
    block = mlp(38,[64,64],32,act=SimNorm(SimpleNamespace(simnorm_dim=8)))
    z=torch.randn(32,32)
    actions=torch.randn(horizon,32,6)
    targets=torch.rand(horizon,32,32).reshape(horizon,32,4,8).softmax(-1).reshape(horizon,32,32)
    results=[]
    health=[]
    for backend in ['cpu',device]:
        model=copy.deepcopy(block).to(backend)
        optim=torch.optim.Adam(model.parameters(),lr=0.001,foreach=False)
        act=actions.to(backend)
        y=targets.to(backend)
        losses=[]
        checks=[]
        for step in range(4):
            state=z.to(backend)
            loss=0.
            for t in range(horizon):
                state=model(torch.cat((state,act[t]),dim=-1))
                e=state-y[t]
                loss=loss+(e.square().mean() if case=='one' else torch.nn.functional.smooth_l1_loss(state,y[t],beta=.1))
            loss=loss/horizon
            optim.zero_grad()
            loss.backward()
            optim.step()
            if backend!='cpu':torch_xla.sync(wait=True)
            losses.append(float(loss.detach().cpu()))
            with torch.no_grad():
                weights=torch.cat([p.detach().cpu().flatten() for p in model.parameters()])
                grads=torch.cat([p.grad.cpu().flatten() for p in model.parameters()])
            checks.append(dict(nonfinite_weights=int((~weights.isfinite()).sum()),nonfinite_grads=int((~grads.isfinite()).sum())))
        health.append(checks)
        results.append((losses,torch.cat([p.detach().cpu().flatten() for p in model.parameters()]),torch.cat([p.grad.cpu().flatten() for p in model.parameters()])))
        print(backend,losses,flush=True)
    c,n=results
    report.update(cpu_finiteness=health[0],tt_finiteness=health[1])
    report.update(cpu_losses=c[0],tt_losses=n[0],param_max_abs=float((c[1]-n[1]).abs().max()),grad_max_abs=float((c[2]-n[2]).abs().max()),param_count=c[1].numel())
report['aten_counters']={k:metrics.counter_value(k) for k in metrics.counter_names() if k.startswith('aten::')}
for key,value in list(report.items()):
    if isinstance(value,float) and not math.isfinite(value):report[key]=str(value)
(out/('wm_checked_'+case+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
print(report)
