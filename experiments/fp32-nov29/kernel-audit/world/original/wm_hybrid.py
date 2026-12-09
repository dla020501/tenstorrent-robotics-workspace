"""Numerically compare a TT-NN linear port of the TD-MPC2 latent transition across two loss/horizon choices."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

out = Path(__file__).resolve().parent
sys.path[:0]=[str(out.parents[1]),str(out.parents[1]/'humanoid-bench'/'tdmpc2')]
from tdmpc2.common.layers import mlp, SimNorm
from tt_smolvla.tt_backend import TTBackend, TTLinear

torch.set_num_threads(1)
backend=TTBackend(device_ids=[0])
results=[]
try:
    for horizon in [1,3]:
        torch.manual_seed(1729)
        model=mlp(38,[64,64],32,act=SimNorm(SimpleNamespace(simnorm_dim=8)))
        tt_model=copy.deepcopy(model)
        for i,layer in enumerate(tt_model):
            tt_model[i]=torch.nn.Sequential(TTLinear(layer,backend),layer.ln,layer.act)
        z=torch.randn(32,32)
        actions=torch.randn(horizon,32,6)
        targets=torch.rand(horizon,32,4,8).softmax(-1).reshape(horizon,32,32)
        trajectories=[]
        for m in [model,tt_model]:
            optim=torch.optim.Adam(m.parameters(),lr=.001,foreach=False)
            losses=[]
            for step in range(4):
                state=z
                loss=0
                for t in range(horizon):
                    state=m(torch.cat([state,actions[t]],dim=-1))
                    loss+=((state-targets[t]).square().mean() if horizon==1 else torch.nn.functional.smooth_l1_loss(state,targets[t],beta=.1))
                loss=loss/horizon
                optim.zero_grad()
                loss.backward()
                optim.step()
                losses.append(loss.item())
            trajectories.append((losses,torch.cat([p.detach().reshape(-1) for p in m.parameters()])))
        a,b=trajectories
        results.append(dict(horizon=horizon,cpu_losses=a[0],hybrid_losses=b[0],param_max_abs=(a[1]-b[1]).abs().max().item(),parameter_count=a[1].numel()))
    report=dict(results=results,backend=backend.statistics())
    (out/'wm_hybrid.json').write_text(json.dumps(report,indent=2))
    print(report)
finally:
    backend.close()
