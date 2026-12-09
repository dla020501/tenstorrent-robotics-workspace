"""One full-vocabulary CE update of OpenVLA action rows; frozen non-action logits on the FP32 CPU."""
import json,os
from pathlib import Path
import torch
import torch.nn.functional as F
import torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
from safetensors import safe_open
from worker import mm

here=Path(__file__).parent/'strict'
torch.set_num_threads(6);torch.set_float32_matmul_precision('highest')
f=torch.load(here/'features.pt',map_location='cpu',weights_only=True)
base=Path('/data/s2/minseok/vla7/downloads/openvla-7b-finetuned-libero-spatial')
index=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
key=next(k for k in index if k.endswith('lm_head.weight'))
with safe_open(base/index[key],framework='pt') as r: full=r.get_tensor(key).float()
x=f['x'][0];ids=f['targets'][0];one=F.one_hot(ids,256).float();w=f['w']
assert torch.equal(w,full[31744:32000]) and x.dtype==w.dtype==torch.float32
all_logits=x@full.T
outside=torch.cat([all_logits[:,:31744],all_logits[:,32000:]],1)
pivot=all_logits.max(1,keepdim=True).values
constant=(outside-pivot).exp().sum(1,keepdim=True)
del full,outside,all_logits
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
result={'revised_scope':'Single original demonstration demo_8 frame 24, seven token labels, original 32064-way CE, update action rows only, one SGD step at 1e-4. Frozen other logits and shared stabilization pivot precomputed on CPU. Actor head gradient, parameters and SGD on each selected device.','rows':{}}
weights={}
def total(v):
    while v.shape[1]>1:v=v[:,0::2]+v[:,1::2]
    return v
for name,dev in [('cpu',torch.device('cpu')),('tt',torch_xla.device())]:
    h,weight,mx,part,y=[t.to(dev) for t in [x,w,pivot,constant,one]]
    def logits(W):
        outs=[]
        for block in W.split(64):
            partial=[mm(a,b.T) for a,b in zip(h.split(1024,dim=1),block.split(1024,dim=1))]
            outs.append((partial[0]+partial[1])+(partial[2]+partial[3]))
        return torch.cat(outs,1)
    def evaluate(W):
        pred=logits(W);expo=(pred-mx).exp();den=total(expo)+part
        return total((den.log()+mx-pred)*y),expo/den
    ce,probs=evaluate(weight);resid=(probs-y)*(1./7)
    updates=[]
    for d,wblock in zip(resid.split(32,dim=1),weight.split(32)):
        grad=mm(d.T,h);updates.append(wblock-grad*0.0001)
    if name=='tt':
        hlo=xm.get_stablehlo(updates);(here/'open_update.mlir').write_text(hlo)
        assert all(x not in hlo for x in ('stablehlo.dot','xf64','bf16','xf16'))
    new=torch.cat(updates,0)
    post,_=evaluate(new)
    ce,post,new=[t.cpu() for t in (ce,post,new)]
    assert all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in (ce,post,new))
    weights[name]=new
    result['rows'][name]={'ce_before':ce.mean(dtype=torch.float32).item(),'ce_after':post.mean(dtype=torch.float32).item(),'update_max':(new-w).abs().max().item()}
delta=(weights['cpu']-weights['tt']).abs()
result.update(mae_weight=delta.mean().item(),max_weight=delta.max().item(),fallback=executed_fallback_ops())
torch.save(weights,here/'rl-OpenVLA.pt')
(here/'open_update.json').write_text(json.dumps(result,indent=2))
