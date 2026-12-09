"""Matched FP32 vector training of the last VLA-Adapter action layer."""
import argparse, hashlib, json, os
from pathlib import Path
import torch
from torch.nn.functional import pad
root=Path(__file__).parent
data=torch.load(root/'features.pt',weights_only=True)
torch.set_num_threads(2)
device=torch.device('cpu')
parser=argparse.ArgumentParser();parser.add_argument('arm',choices=['cpu','tt'])
arm=parser.parse_args().arm
if arm=='tt':
    import torch_xla
    from torch_xla.core import xla_model as xm
    from torch_xla.debug.metrics import executed_fallback_ops
    from linkcheck import check
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    device=torch_xla.device()
    (root/'active-device.json').write_text(json.dumps(check(),indent=2))
def paired_sum(t,dim):
    t=t.movedim(dim,-1)
    n=t.size(-1);size=1<<((n-1).bit_length())
    if n<size:t=pad(t,(0,size-n))
    while t.size(-1)>1:
        t=t.reshape(*t.shape[:-1],-1,2);t=t[...,0]+t[...,1]
    return t.squeeze(-1)
def mm(a,b):
    return paired_sum(a.unsqueeze(-1)*b.unsqueeze(0),1)
def update(x,y,w,b,lr):
    e=mm(x,w.T)+b-y
    grad=torch.sign(e)*(1/y.numel())
    return w-lr*mm(grad.T,x),b-lr*paired_sum(grad,0)
def measure(w,b):
    w=w.detach().cpu();b=b.detach().cpu()
    result={}
    for split in ['train','holdout']:
        ds=data[split];pred=torch.nn.functional.linear(ds['features'],w,b)
        err=(pred-ds['targets']).abs();m=err.mean(dim=(1,2)).reshape(-1,3)
        result[split]={'action_l1':err.mean().item(),'per_trajectory':m.mean(dim=1).tolist(),'arm_l1':err[:,:,:6].mean().item(),'gripper_l1':err[:,:,6].mean().item()}
    return result
def digest(w,b):
    return hashlib.sha256(w.cpu().numpy().tobytes()+b.cpu().numpy().tobytes()).hexdigest()
g=torch.Generator().manual_seed(631)
schedule=torch.randint(72,(256,4),generator=g)
w0,b0=data['weight'],data['bias']
w=w0.to(device);b=b0.to(device)
record={'device':str(device),'seed':631,'learning_rate':0.0001,'steps':256,'windows_per_batch':4,'data':{s:data[s]['ids'] for s in ('train','holdout')},'weights_before':digest(w0,b0),'schedule_sha256':hashlib.sha256(schedule.numpy().tobytes()).hexdigest(),'common_evaluator':'CPU torch.nn.functional.linear; normalized action L1 across 8x7 entries','curve':{0:measure(w,b)}}
for i,idx in enumerate(schedule,1):
    x=data['train']['features'][idx].reshape(32,896);y=data['train']['targets'][idx].reshape(32,7)
    if i==1:
        wt=w0.clone().requires_grad_();bt=b0.clone().requires_grad_()
        torch.nn.functional.l1_loss(torch.nn.functional.linear(x,wt,bt),y).backward()
        ref=(wt.detach()-0.0001*wt.grad,bt.detach()-0.0001*bt.grad)
    w,b=update(x.to(device),y.to(device),w,b,0.0001)
    if arm=='tt':
        if i==1:
            hlo=xm.get_stablehlo([w,b]);assert all(term not in hlo for term in ['bf16','xf16','xf64','stablehlo.dot_general'])
            (root/'head-update.mlir').write_text(hlo)
        torch_xla.sync(wait=True)
    if i==1:record['first_update_vs_cpu_autograd_max_abs']=max((w.cpu()-ref[0]).abs().max().item(),(b.cpu()-ref[1]).abs().max().item())
    if i in (2,16,64,128,256):record['curve'][i]=measure(w,b)
record['weights_after']=digest(w,b);record['updated_values']=int((w0!=w.cpu()).sum()+(b0!=b.cpu()).sum())
record['delta_weight_max']=float((w0-w.cpu()).abs().max())
if arm=='tt':
    record['fallback_ops']=executed_fallback_ops()
    assert not record['fallback_ops']
torch.save({'weight':w.cpu(),'bias':b.cpu()},root/f'trained-{arm}.pt')
(root/f'curve-{arm}.json').write_text(json.dumps(record,indent=2))
