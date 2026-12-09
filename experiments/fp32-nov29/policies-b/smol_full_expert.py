"""Two flow-matching updates of every learned parameter in original action expert block 0 (plus final head), on matched native CPU and SFPU projections."""
import hashlib
import os
import time
from pathlib import Path
p=Path(__file__).with_name('smol_matched.py')
base=p.read_text().split('res=dict(')[0]
base=base.replace('model.requires_grad_(False)','').replace('backend=TTBackend(device_ids=[0]);head=TTLinear(model.model.action_out_proj,backend);model.model.action_out_proj=head;head.requires_grad_(True)','backend=TTBackend(device_ids=[0])')
anchor='pars=[v for v in model.parameters() if v.requires_grad]'
block="""changed=[]
for parent_name,parent in list(model.named_modules()):
    for name,layer in list(parent.named_children()):
        if isinstance(layer,torch.nn.Linear) and layer.weight.requires_grad:
            setattr(parent,name,TTLinear(layer,backend));changed.append(parent_name+'.'+name)
"""
exec(compile(base.replace(anchor,block+anchor),str(p),'exec'))
def flat(values):return torch.cat([x.detach().flatten() for x in values]).float()
def summary(a,b):
    d=(a-b).abs();return dict(mae=float(d.mean(dtype=torch.float32)),max=float(d.max()),changed=int(d.count_nonzero()),l2=float(torch.linalg.vector_norm(d)))
def sha(v):return hashlib.sha256(v.numpy().tobytes()).hexdigest()
output=root/'results/smol_full_expert.json'
summary_out=dict(scope='Original SmolVLA full unfrozen action expert. All trainable linear projections use the selected backend; CPU hosts native SGD, layernorm, attention core and frozen VLM. Matching two updates from the same step-1000 checkpoint on two real demonstrations.',layers=changed,trained_parameters=sum(v.numel() for v in pars),num_trainable_tensors=len(pars),initial_sha256=sha(flat(initial)),arms={})
def write():output.write_text(json.dumps(summary_out,indent=2,allow_nan=False)+'\n')
write()
host=None
for mode in ('cpu','tt'):
    model.train();restore(initial);backend.enabled=mode=='tt';opt=torch.optim.SGD(pars,lr=.0001)
    b=[];grads=[];times=[]
    for i in range(2):
        start=time.monotonic();opt.zero_grad(set_to_none=True);value=loss(i);b.append(float(value.detach()));value.backward()
        gradients=flat([z.grad for z in pars if z.grad is not None]);grads.append(dict(parameters_with_gradient=sum(z.grad.numel() for z in pars if z.grad is not None),finite=bool(gradients.isfinite().all()),l2=float(torch.linalg.vector_norm(gradients))))
        opt.step();times.append(time.monotonic()-start)
        summary_out['arms'][mode]=dict(train_loss=b,gradient=grads,update_seconds=times,counts=dict(backend.counts));write()
        print(mode,i,b[-1],times[-1],dict(backend.counts),flush=True)
    with torch.no_grad():heldout=float(loss(2))
    w=flat(pars)
    dest=root/'generated'/f'smol_full_expert_{mode}.pt'
    torch.save({n:z.detach().clone() for n,z in model.named_parameters() if z.requires_grad},dest)
    summary_out['arms'][mode].update(heldout_flow_loss=heldout,finite=bool(w.isfinite().all()),weight_sha256=sha(w),change_from_initial=summary(w,flat(initial)),counts=dict(backend.counts))
    if mode=='cpu':host=w
    else:summary_out['trained_weights_cpu_vs_npu']=summary(host,w)
    write()
backend.close()
