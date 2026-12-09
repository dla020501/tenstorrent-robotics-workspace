"""Matched stock experiment with a single source-level change: explicit centered LayerNorm."""
import copy,json,sys,torch,torch_xla
from pathlib import Path
from types import SimpleNamespace
import torch.nn.functional as F
from torch_xla.debug.metrics import executed_fallback_ops
base=Path(__file__).parent;sys.path.insert(0,'/workspace/workspace/humanoid-bench/tdmpc2')
from tdmpc2.common.layers import mlp,SimNorm
torch.set_num_threads(1);torch.manual_seed(1729);dev=torch_xla.device();torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
block=mlp(38,[64,64],32,act=SimNorm(SimpleNamespace(simnorm_dim=8)))
z=torch.randn(32,32);a=torch.randn(3,32,6);y=torch.rand(3,32,32).reshape(3,32,4,8).softmax(-1).reshape(3,32,32)
class Centered(torch.nn.LayerNorm):
    @staticmethod
    def mean(x):
        k=x.shape[-1]
        while x.shape[-1]>1:
            x=x.reshape(*x.shape[:-1],x.shape[-1]//2,2);x=x[...,0]+x[...,1]
        return x/k
    def forward(self,x):
        center=x-self.mean(x);return (center*torch.rsqrt(self.mean(center*center)+self.eps))*self.weight+self.bias
def run(d,replace):
    m=copy.deepcopy(block)
    if replace:
        for sub in m:
            layer=Centered(sub.ln.normalized_shape);layer.load_state_dict(sub.ln.state_dict());sub.ln=layer
    m.to(d);opt=torch.optim.Adam(m.parameters(),lr=.001,foreach=False)
    acts=a.to(d);ys=y.to(d);rows=[]
    for _ in range(4):
        state=z.to(d);loss=0.
        for t in range(3):
            state=m(torch.cat((state,acts[t]),dim=-1));loss=loss+F.smooth_l1_loss(state,ys[t],beta=.1)
        loss=loss/3;opt.zero_grad();loss.backward();opt.step()
        if d!='cpu':torch_xla.sync(wait=True)
        w=torch.cat([p.detach().cpu().flatten() for p in m.parameters()])
        g=torch.cat([p.grad.cpu().flatten() for p in m.parameters()])
        l=loss.detach().cpu();rows.append(dict(loss=l.item() if l.isfinite() else str(l.item()),nonfinite_weights=(~w.isfinite()).sum().item(),nonfinite_grads=(~g.isfinite()).sum().item()))
    return rows
r={}
for name,d,replace in [('cpu_stock','cpu',False),('cpu_centered','cpu',True),('tt_centered',dev,True)]:
 r[name]=run(d,replace);r['fallback']=executed_fallback_ops();(base/'ablation.json').write_text(json.dumps(r,indent=2,allow_nan=False));print(name,r[name],flush=True)
