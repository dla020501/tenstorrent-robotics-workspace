"""Run strict FP32 action projections for original and updated heads, then read out one held-fixed rollout at all its prefixes."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
from pcie import check
root=Path(__file__).resolve().parent
old=Path('/data/s2/minseok/fp32-nov29/tasks/strict')
parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['holdout','rollout','rollout96','partial']);a=parser.parse_args()
torch.set_num_threads(3)
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
dev=torch_xla.device()
before=check()
orig=torch.load(old/'features.pt',weights_only=True)['w']
heads={'original':orig}
for m in ['OpenVLA','RL4VLA','VLA-RFT','RLinf-VLA']:
    heads[m]=torch.load(old/('rl-'+m+'.pt'),weights_only=True)['tt']
if a.phase=='holdout':
    heads['OpenVLA-96-updates']=torch.load(root/'long-tt-96.pt',weights_only=True)
if a.phase=='rollout':
    for m in ['OpenVLA','RL4VLA','VLA-RFT','RLinf-VLA']:
        heads[m+'/cpu-trained']=torch.load(old/('rl-'+m+'.pt'),weights_only=True)['cpu']
if a.phase=='rollout96':
    heads={'96-updates':torch.load(root/'long-tt-96.pt',weights_only=True),'96-updates/cpu-trained':torch.load(root/'long-cpu-96.pt',weights_only=True)}
paths={'holdout':'heldout-features.pt','rollout':'rollout-prefixes.pt','rollout96':'trained96/rollout-prefixes.pt','partial':'rollout-prefixes.pt'}
p=root/paths[a.phase]
if a.phase.startswith('rollout'):
    assert 'mp4_sha256' in json.loads((p.parent/'new-control.json').read_text())
f=torch.load(p,weights_only=True)
features=f['x'].reshape(-1,4096)
def proj(x,w):
    z=x.reshape(-1,1,4096)*w.reshape(1,-1,4096)
    while z.shape[-1]>1:
        z=z.view(z.shape[0],z.shape[1],-1,2)
        z=z[...,0]+z[...,1]
    return z.reshape(-1,w.shape[0])
records={};by_hash={};evaluated=0
for name,w in heads.items():
    digest=hashlib.sha256(w.contiguous().numpy().tobytes()).hexdigest()
    if digest not in by_hash:
        device_w=[block.to(dev) for block in w.split(64)]
        outputs=[];refs=[]
        for k,chunk in enumerate(features.split(4,dim=0)):
            pad=F.pad(chunk,(0,0,0,4-len(chunk)))
            input_x=pad.to(dev)
            cols=[proj(input_x,col) for col in device_w]
            y=torch.cat(cols,dim=-1)
            if k==0 and evaluated==0:
                hlo=xm.get_stablehlo([y]);assert all(t not in hlo for t in ['stablehlo.dot','bf16','xf16','xf64','stablehlo.custom_call'])
            outputs.append(y.cpu()[:len(chunk)])
            refs.append(torch.cat([proj(chunk,col) for col in w.split(64)],dim=-1))
        vals=torch.cat(outputs)
        ref=torch.cat(refs)
        diff=(vals-ref).abs()
        flat1,flat2=vals.flatten().double(),ref.flatten().double()
        pcc=float(torch.corrcoef(torch.stack([flat1,flat2]))[0,1])
        by_hash[digest]=(vals,{'compared_logits':vals.numel(),'max_abs_error_vs_same_order_cpu':diff.max().item(),'mean_abs_error':diff.mean().item(),'PCC':pcc})
        assert pcc>.999 and not diff.count_nonzero()
        evaluated+=1
    vals,meta=by_hash[digest]
    row=meta.copy()
    if a.phase!='holdout':
        hi,t=vals.max(-1)
        chosen=torch.where(hi>f['outside'],t+31744,f['outside_token'])
        # PyTorch argmax selects the first ID in the event of an exact tie.
        tied=hi==f['outside']
        chosen[tied]=torch.minimum((t+31744)[tied],f['outside_token'][tied])
        host_logits=torch.cat([F.linear(x.reshape(1,4096),w) for x in features])
        host_max,host_local=host_logits.max(-1)
        host_id=torch.where(host_max>f['outside'],host_local+31744,f['outside_token'])
        ties=host_max==f['outside']
        host_id[ties]=torch.minimum((host_local+31744)[ties],f['outside_token'][ties])
        row.update(compared_greedy_tokens=len(t),mismatch_vs_original_cpu=int((chosen!=f['chosen']).sum()),npu_mismatch_vs_driver_tokens=int((chosen!=f['chosen']).sum()),outside_ties=int(tied.sum()),default_cpu_mismatch_vs_driver_tokens=int((host_id!=f['chosen']).sum()))
    records[name]=row
result={'phase':a.phase,'as_run':'projection on TT PJRT, frozen backbone and unchanged full-vocabulary outside-row max on host; matched pairwise FP32 host arithmetic','input_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'device_before':before,'device_after':check(),'fallback_ops':executed_fallback_ops(),'results':records,'xla_graph_calls':int((len(features)+3)//4)*evaluated}
assert not result['fallback_ops']
(root/('npu-'+a.phase+'.json')).write_text(json.dumps(result,indent=2))
