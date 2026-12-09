"""Forward and both contractions of one separately tested real expert block, under the flow loss; this does not train the whole expert."""
from pathlib import Path
p=Path(__file__).with_name('smol_matched.py')
exec(compile(p.read_text().split('res=dict(')[0],str(p),'exec'))
import time,os
layer=model.model.vlm_with_expert.lm_expert.layers[0].mlp.gate_proj
model.requires_grad_(False);backend.enabled=False;layer.requires_grad_(True)
seen=[]
def tap(module,args,result):
    if args[0].requires_grad:args[0].retain_grad()
    result.retain_grad()
    seen.append((args[0],result))
h=layer.register_forward_hook(tap)
model.train();v=loss(2);v.backward();h.remove()
x,y=seen[0];dy=y.grad.detach().view(-1,y.shape[-1]);x=x.detach().view(-1,x.shape[-1]);w=layer.weight.detach();y=y.detach().view(-1,w.shape[0])
assert dy.abs().sum()>0 and torch.isfinite(dy).all()
if os.getenv('CAPTURE_ONLY'):
    torch.save({'x':x,'dy':dy,'w':w,'y':y,'gold_weight_grad':layer.weight.grad,'loss':float(v.detach())},root/'generated'/'smol_expert_layer_inputs.pt')
    raise SystemExit
