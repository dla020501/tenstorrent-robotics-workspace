"""Unchanged torch.nn.functional.linear vs the skill-guided pairwise FP32 lowering on the very same final action projection."""
import json,sys,hashlib,os
from pathlib import Path
import torch,torch_xla
import torch.nn.functional as F
from torch_xla.debug.metrics import executed_fallback_ops
base=Path(__file__).parent
sys.path.insert(0,str(base.parents[1]/'demo'))
from worker import mm
from hardware import attest_worker
torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
dev=torch_xla.device()
def tree(a,b):
 parts=[mm(a[:,k:k+1024],b[k:k+1024]) for k in range(0,b.shape[0],1024)]
 while len(parts)>1:parts=[parts[i]+parts[i+1] if i+1<len(parts) else parts[i] for i in range(0,len(parts),2)]
 return parts[0]
result={}
for name in ['adapter_torch','oft_torch','merge_tall']:
 r=torch.load(base/(name+'-features.pt'),weights_only=True)
 x=r['x'].reshape(-1,r['x'].shape[-1]).contiguous();target=r['y'].reshape(-1,7);w=r['weight'];b=r['bias'];refs={}
 for arm in ['native-cpu','native-tt','skill-tt']:
  device=torch.device('cpu') if arm=='native-cpu' else dev
  x1,y1=x.to(device),target.to(device);w1=w.to(device).detach().requires_grad_();b1=b.to(device).detach().requires_grad_()
  if arm=='skill-tt':torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
  else:torch_xla.set_custom_compile_options({})
  if arm=='skill-tt':
   y=tree(x1,w1.T)+b1;error=y-y1;dy=torch.sign(error)/error.numel();dw=mm(dy.T,x1);db=dy.sum(0);loss=error.abs().mean()
  else:
   y=F.linear(x1,w1,b1);loss=(y-y1).abs().mean();dw,db=torch.autograd.grad(loss,[w1,b1])
  new=w1-1e-5*dw
  values={'output':y.detach().cpu(),'dw':dw.detach().cpu(),'weight_after':new.detach().cpu()};ref=values if arm=='native-cpu' else refs
  if arm=='native-cpu':refs=values
  result.setdefault(name,{})[arm]={'shape':list(x1.shape),'loss':float(loss.detach().cpu()),'vs_cpu_max':{k:float((v-ref[k]).abs().max()) for k,v in values.items()},'fallback':executed_fallback_ops(),'finite':all(bool(v.isfinite().all()) for v in values.values()),'source_weight_sha256':hashlib.sha256(w.contiguous().numpy().tobytes()).hexdigest()}
  (base/'fixed.json').write_text(json.dumps(result,indent=2))
attest_worker(base/'fixed-hw')
