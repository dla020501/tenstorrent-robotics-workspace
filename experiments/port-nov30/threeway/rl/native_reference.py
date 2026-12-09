"""Audit PPO reference log-probability drift at the initial, byte-identical actor weight."""
from pathlib import Path
from pcie import check
import hashlib,json,torch,torch_xla
from torch.nn import functional as F
from torch_xla.debug import metrics
root=Path(__file__).resolve().parent
f=torch.load(root/'strict/features.pt',weights_only=True)
torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
d=torch_xla.device();dev=check()
def stock(x,w,t):
 score=F.linear(x,w);lp=score.log_softmax(-1);z=lp.gather(-1,t.unsqueeze(-1)).squeeze(-1)
 return score,z,z.sum(1,keepdim=True)
x=f['x'];w=f['w'];idx=f['targets'];c=stock(x,w,idx);args=[a.to(d) for a in [x,w,idx]];n=stock(*args)
def compare(delta):
 delta=delta.detach().cpu()
 return dict(min=float(delta.min()),max=float(delta.max()),absmean=float(delta.abs().mean()))
def ratio(a,b):
 v=(a-b).exp().detach().cpu()
 return dict(min=v.min().item(),max=v.max().item(),outside_clip=int(((v<.8)|(v>1.2)).sum()),decisions=v.numel())
r=dict(scope='Same initial actor; CPU generated old log-probabilities in the cross-backend update. Replaying both old/new on stock NPU isolates that choice.',device_before=dev,score_delta=compare(n[0].cpu()-c[0]),logp_delta=compare(n[1].cpu()-c[1]),cross_reference_token_ratios=ratio(n[1],c[1].to(d)),cross_reference_seq_ratios=ratio(n[2],c[2].to(d)),self_reference_token_ratios=ratio(n[1],stock(*args)[1]),self_reference_seq_ratios=ratio(n[2],stock(*args)[2]))
r.update(device_after=check(),fallback=metrics.executed_fallback_ops(),score_top_id_mismatches=int((n[0].cpu().argmax(-1)!=c[0].argmax(-1)).sum()),total_decisions=idx.numel())
(root/'native-reference.json').write_text(json.dumps(r,indent=2))
