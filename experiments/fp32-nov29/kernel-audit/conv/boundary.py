"""Hold the transformed kernel fixed and vary only its logical batch, using subsets of the true layer inputs."""
from pathlib import Path
import torch,torch_xla,torch.nn.functional as F
import json,sys
from torch_xla.debug.metrics import executed_fallback_ops
R=Path(__file__).resolve().parent
n=int(sys.argv[1]);p=torch.load(R/'inputs/model.encoder_img_feat_input_proj.pt',weights_only=True)
x=p['x'][0,:n].unsqueeze(1).contiguous();w=p['dy'].transpose(0,1).contiguous()
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
d=torch_xla.device();g=F.conv2d(x,w)
r=dict(batch=n,input=list(x.shape),weight=list(w.shape),output=list(g.shape),cpu_finite=bool(g.isfinite().all()),note='Counterfactual subset of original projection feature channels, preserving actual values.')
try:
 y=F.conv2d(x.to(d),w.to(d)).cpu();e=(y-g).float()
 r.update(success=True,finite=bool(y.isfinite().all()),relative_l2=float(e.norm()/g.norm()))
except Exception as e:r.update(success=False,error=repr(e))
r['fallback']=executed_fallback_ops();(R/'traces'/f'boundary{n}.json').write_text(json.dumps(r,indent=2)+'\n');print('RESULT',r,flush=True)
