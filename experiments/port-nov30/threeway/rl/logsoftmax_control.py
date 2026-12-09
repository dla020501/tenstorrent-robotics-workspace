"""Freeze both input and output logits separately to locate the change in selected-token log probabilities."""
import hashlib,json,torch,torch_xla
from torch.nn import functional as F
from torch_xla.debug import metrics
from pathlib import Path
from pcie import check
torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
d=torch_xla.device();link=check();root=Path(__file__).parent
fixture=torch.load(root/'strict/features.pt',weights_only=True)
x=fixture['x'];w=fixture['w'];ids=fixture['targets']
c=F.linear(x,w);n=F.linear(x.to(d),w.to(d)).cpu()
def chosen(sc):return sc.log_softmax(-1).gather(-1,ids.to(sc.device)[...,None]).squeeze(-1).cpu()
cpu=chosen(c);results={}
for name,logits in [('same_cpu_scores',c),('stock_npu_scores',n)]:
 ct=chosen(logits)
 nt=chosen(logits.to(d));delta=(nt-ct).abs();new=(nt-cpu).abs();h=(ct-cpu).abs()
 results[name]=dict(scores_sha256=hashlib.sha256(logits.numpy().tobytes()).hexdigest(),log_softmax_cpu_vs_npu_identical_scores_mae=float(delta.mean()),log_softmax_cpu_vs_npu_identical_scores_max=float(delta.max()),end_to_end_npu_vs_cpu_mae=float(new.mean()),end_to_end_npu_vs_cpu_max=float(new.max()),cpu_log_softmax_for_this_input_vs_original_target_mae=h.mean().item())
r=dict(scope='42 correct demonstration tokens, same real FP32 logits, stock torch.log_softmax and torch.gather, common float32 inputs; vary one stage at a time.',device_before=link,device_after=check(),results=results,fallback=metrics.executed_fallback_ops())
(root/'logsoftmax-control.json').write_text(json.dumps(r,indent=2));print(r['results'])
