"""Capture the final native Conv1d input, output and loss sensitivity from a real policy training window."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import torch
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('policy',choices=['flow','diffusion'])
args=parser.parse_args()
study=Path('/data/s2/minseok/fp32-nov29')
if args.policy=='diffusion':
    src=study/'tasks/diffusion.py'
    sys.path.insert(0,str(src.parent))
    code=src.read_text()
    # Build the upstream LeRobot model and datasets but keep its original Conv1d module.
    prefix=code.split('backend=TTBackend')[0]
    prepare=code[code.index('def sample('):code.index('def single(')]
    ctx={'__file__':str(src)}
    sys.argv=['diffusion.py','diffusion']
    exec(compile(prefix+'\n'+prepare,str(src),'exec'),ctx)
    model=ctx['model'];head=model.diffusion.unet.final_conv[-1]
    def training_loss():return ctx['score'](0)
    info={'checkpoint':str(ctx['checkpoint']/'model.safetensors'),'sample':'PushT demonstration episode 0, frame 20, published diffusion_pusht weights, model training objective seed 101, BatchNorm frozen'}
else:
    src=study/'policies-c/flow.py'
    sys.path.insert(0,str(src.parent))
    import flow
    model, wrapped=flow.build()
    # Restore the original torch.nn.Conv1d at this site with identical parameters.
    head=torch.nn.Conv1d(wrapped.weight.shape[1],wrapped.weight.shape[0],1)
    head.load_state_dict(wrapped.state_dict());model.model.final_conv[-1]=head
    def training_loss():return flow.loss(model,0)
    info={'checkpoint':str(flow.root/'generated/flow-extended-cpu.pt'),'sample':'Adroit Hammer expert episode 0, frame 25, four time steps. Common earlier 128-minibatch CPU checkpoint, upstream compute_loss seed 88.'}
assert isinstance(head,torch.nn.Conv1d) and head.kernel_size==(1,) and head.groups==1
model.requires_grad_(False);head.requires_grad_(True)
records=[]
def tap(module,args,out):
    if not out.requires_grad:return
    row={'x':args[0].detach().contiguous(),'expected_y':out.detach().contiguous()}
    records.append(row)
    out.register_hook(lambda grad: row.update(dy=grad.detach().contiguous()))
head.register_forward_hook(tap)
model.zero_grad(set_to_none=True)
loss=training_loss();loss.backward()
records=[r for r in records if 'dy'in r]
assert records
pack={'w':head.weight.detach().clone(),'b':head.bias.detach().clone(),'dw':head.weight.grad.detach().clone(),'db':head.bias.grad.detach().clone(),'records':records}
torch.save(pack,root/'inputs'/(args.policy+'.pt'))
with Path(info['checkpoint']).open('rb') as f:info['checkpoint_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
info['unmodified_cpu_training_loss']=float(loss.detach());info['head_calls_with_gradient']=len(records);info['shape']=[list(r['x'].shape) for r in records]
(root/'inputs'/(args.policy+'-source.json')).write_text(json.dumps(info,indent=2))
print(info,flush=True)
