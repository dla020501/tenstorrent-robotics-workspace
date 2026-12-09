"""Prepare archived real SmolVLA flow gradients and GR00T LIBERO projection input for the device replay."""
from pathlib import Path
import torch,gguf,hashlib,ast
import numpy as np
D=Path(__file__).resolve().parent
archive=Path('/data/s2/minseok/fp32-nov29/policies-b/generated')
s=torch.load(archive/'smol_expert_layer_inputs.pt',weights_only=True)
s.update(b=None,lr=.0001,provenance='Author SmolVLA flow loss, LIBERO Object demo 46 at 32. First expert block gate_proj, recorded hidden state and actual incoming gradient with W of released checkpoint.')
torch.save(s,D/'fixtures/smolvla.pt')
source=D/'work/source_groot.py'
cl=next(x for x in ast.parse(source.read_text()).body if isinstance(x,ast.ClassDef) and x.name=='CategorySpecificLinear')
(D/'groot_author_linear.py').write_text('import torch\nfrom torch import nn\n'+ast.get_source_segment(source.read_text(),cl)+'\n')
p=Path('/data/s2/minseok/vla7/downloads/gr00tn1d5-libero-object-gguf')
t={x.name:x for x in gguf.GGUFReader(str(next(p.glob('*.gguf')))).tensors if 'act_dec.l2' in x.name}
ws=torch.from_numpy(t['aex.act_dec.l2.W'].data.copy());bs=torch.from_numpy(t['aex.act_dec.l2.b'].data.copy())
f=torch.load(archive/'groot_real_inputs.pt',weights_only=True);x,w=f['pairs'][-1]
dist=torch.stack([(m.T-w).abs().mean() for m in ws]);i=int(dist.argmin())
print('category',i,float(dist[i]),ws.shape,x.shape)
b=bs[i]
if not torch.equal(ws[i].T,w):
    assert torch.equal(ws[i].T.bfloat16().float(),w) or float(dist[i])<1e-5
demo=np.load(D/'work/groot-real-actions.npy')
target=torch.from_numpy(demo.copy());pred=x@w.T+b
# The published port captured activations for all 49 marked transformer tokens.
# Attach a labeled, local readout probe to the final 16 action outputs. Scaling/flow
# interpretation differs from the upstream training recipe, so report as VJP probe.
dy=torch.zeros_like(pred);dy[-16:,:6]=2*(pred[-16:,:6]-target)/target.numel()
g=dict(x=x,w=w,b=b,dy=dy,gold_weight_grad=dy.T@x,y=pred,category=i,full_ws=ws,full_bs=bs,loss=float((pred[-16:,:6]-target).square().mean()),lr=.0001,
       provenance='Official N1.5 CategorySpecificLinear.forward from tag 4af2b622; captured LIBERO Object demo11 frame32 GGUF denoiser activations, selected embodiment output; output on real inputs. Backward uses a local next-action MSE on final 16x6 values, not the upstream flow-matching objective.')
torch.save(g,D/'fixtures/groot.pt')
