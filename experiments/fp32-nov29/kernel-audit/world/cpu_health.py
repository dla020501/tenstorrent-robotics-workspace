import json,sys,torch
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,'/workspace/workspace/humanoid-bench/tdmpc2')
from tdmpc2.common.layers import SimNorm,mlp
torch.set_num_threads(1);torch.manual_seed(1729)
m=mlp(38,[64,64],32,act=SimNorm(SimpleNamespace(simnorm_dim=8)))
z=torch.randn(32,32);a=torch.randn(3,32,6);y=torch.rand(3,32,32).reshape(3,32,4,8).softmax(-1).reshape(3,32,32)
opt=torch.optim.Adam(m.parameters(),lr=.001,foreach=False);rows=[]
for _ in range(4):
 s=z;loss=0.
 for t in range(3):
  s=m(torch.cat([s,a[t]],-1));loss=loss+torch.nn.functional.smooth_l1_loss(s,y[t],beta=.1)
 loss=loss/3;opt.zero_grad();loss.backward();g=torch.cat([p.grad.flatten() for p in m.parameters()]);opt.step()
 rows.append(dict(grad_max_abs=g.abs().max().item(),nonfinite_grad=(~g.isfinite()).sum().item(),loss=loss.item()))
Path(__file__).with_name('cpu-health.json').write_text(json.dumps(rows,indent=2))
