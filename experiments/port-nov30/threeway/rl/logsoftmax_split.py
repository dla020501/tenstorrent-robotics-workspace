"""Freeze a real tensor at each ATen boundary to separate log_softmax and gather, then test two input layouts."""
import hashlib,json,torch,torch_xla
from torch.nn import functional as F
from torch_xla.debug import metrics
from pcie import check
from pathlib import Path
root=Path(__file__).parent;f=torch.load(root/'strict/features.pt',weights_only=True)
torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
d=torch_xla.device();h=check();c=F.linear(f['x'],f['w']).contiguous();ids=f['targets']
def delta(a,b):
 a=a.cpu();b=b.cpu();t=(a-b).abs()
 return dict(mae=float(t.mean()),max=float(t.max()),n=t.numel(),finite=int(t.isfinite().sum()))
rows={}
for tag in ('original_shape','flattened_tokens'):
 logits=c if tag=='original_shape' else c.reshape(-1,256);idx=ids if tag=='original_shape' else ids.reshape(-1)
 idx=idx.unsqueeze(-1);gold=logits.log_softmax(-1);target=gold.gather(-1,idx)
 nlog=logits.to(d).log_softmax(-1).cpu()
 native_gather=gold.to(d).gather(-1,idx.to(d)).cpu()
 fused=logits.to(d).log_softmax(-1).gather(-1,idx.to(d)).cpu()
 maxrow=torch.unravel_index((fused-target).abs().argmax(),target.shape)
 rr=tuple(a.item() for a in maxrow)
 rows[tag]=dict(shape=list(logits.shape),logsoftmax_all_same_input=delta(nlog,gold),host_gather_of_npu_logsoftmax=delta(nlog.gather(-1,idx),target),npu_gather_of_cpu_logsoftmax=delta(native_gather,target),both_operations_npu=delta(fused,target),worst_index=rr,values_at_worst={'gold':target[rr].item(),'only_logsoftmax_on_npu':nlog.gather(-1,idx)[rr].item(),'only_gather_on_npu':native_gather[rr].item(),'both_npu':fused[rr].item()})
r=dict(inputs_sha256=hashlib.sha256(c.numpy().tobytes()).hexdigest(),device_before=h,device_after=check(),rows=rows,fallback_ops=metrics.executed_fallback_ops())
(root/'logsoftmax-split.json').write_text(json.dumps(r,indent=2));print(rows)
