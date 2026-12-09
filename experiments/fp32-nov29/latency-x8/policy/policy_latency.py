"""Synchronized host-observation to host-action latency on a recorded MAPush policy path."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter_ns
import numpy as np
import torch
import torch.nn.functional as F
from vector_ops import network
from link_proof import link_snapshot

root=Path(__file__).resolve().parent
def native_network(x,p,primitive):
    for offset in (0,4):
        x=F.linear(x,p[offset],p[offset+1])
        if offset==0: x=x.relu()
        if primitive:
            center=x-x.mean(-1,keepdim=True)
            x=center*(center.square().mean(-1,keepdim=True)+1e-5).rsqrt()*p[offset+2]+p[offset+3]
        else:
            x=F.layer_norm(x,(64,),p[offset+2],p[offset+3],1e-5)
    return F.linear(x,p[8],p[9])

def evaluate(x,weights,form):
    if form=='vector':return network(x,weights)
    return native_network(x,weights,form=='dot_primitive')

def score(x,gold):
    diff=np.abs(x-gold)
    finite=bool(np.isfinite(diff).all())
    mean_abs=float((diff*(np.float32(1.)/np.float32(diff.size))).sum(dtype=np.float32)) if finite else None
    return dict(finite=finite,nonfinite_values=int((~np.isfinite(x)).sum()),mae=mean_abs,
                max_abs=float(diff.max()) if finite else None,different_values=int((x!=gold).sum()),values=int(x.size))

def main(device_name,form,batch):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    dev=torch.device('cpu')
    options={'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'}
    if form=='native_no_const_eval':options['enable_const_eval']='false'
    tag=f'{form}_{device_name}_b{batch}'
    if device_name=='tt':
        import torch_xla
        import torch_xla.debug.metrics as metrics
        import torch_xla.core.xla_model as xm
        torch_xla.set_custom_compile_options(options)
        dev=torch_xla.device()
        assert torch_xla.runtime.device_type()=='TT'
    state=torch.load(root/'data/resident_xla_vector.pt',weights_only=True)['policy']
    keys=[k for k in state if k!='act.action_out.logstd._bias']
    assert [tuple(state[k].shape) for k in keys]==[(64,26),(64,),(64,),(64,),(64,64),(64,),(64,),(64,),(2,64),(2,)]
    weights=[state[k].to(dev) for k in keys]
    with np.load(root/'data/replay.npz') as f:
        obs=np.ascontiguousarray(f['obs'] if batch==4 else f['obs'][:,1:2])
        archive=np.ascontiguousarray(f['action'] if batch==4 else f['action'][:,1:2])
    if device_name=='tt':torch_xla.sync(wait=True)
    attest=link_snapshot(tag,'ready',device_required=device_name=='tt')
    def step(host_ob):
        x=torch.from_numpy(host_ob).to(dev)
        y=evaluate(x,weights,form)
        if device_name=='tt':torch_xla.sync(wait=True)
        return y.cpu().numpy()
    raw=[]; actions=[]
    with torch.no_grad():
        tic=perf_counter_ns();step(obs[0]);first=(perf_counter_ns()-tic)*1e-6
        for ob in obs[1:17]:step(ob)
        counts={}
        if device_name=='tt':
            y=evaluate(torch.from_numpy(obs[0]).to(dev),weights,form)
            hlo=xm.get_stablehlo([y])
            (root/'ir'/f'{tag}.mlir').write_text(hlo)
            counts={op:len(re.findall(r'stablehlo\.'+op+r'\b',hlo)) for op in ['dot_general','reduce','multiply','add','rsqrt']}
            torch_xla.sync(wait=True); y.cpu();del y
            metrics.clear_all()
        link_snapshot(tag,'before',device_required=device_name=='tt',expected_boot=attest['boot_id'])
        for ob in obs:
            tic=perf_counter_ns(); action=step(ob); raw.append(perf_counter_ns()-tic)
            actions.append(action.copy())
    link_snapshot(tag,'after',device_required=device_name=='tt',expected_boot=attest['boot_id'])
    results=np.stack(actions)
    fallbacks=metrics.executed_fallback_ops() if device_name=='tt' else []
    elapsed=np.asarray(raw,dtype=np.float64)*1e-6
    met={}
    if device_name=='tt':
        for key in ('CompileTime','ExecuteTime','TransferToDeviceTime','TransferFromDeviceTime'):
            m=metrics.metric_data(key)
            if m is not None:met[key]=int(m[0])
    with (root/'logs'/f'{tag}.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['chronological_frame','elapsed_ns'])
        writer.writerows(enumerate(raw))
    np.save(root/'logs'/f'{tag}.npy',results)
    result=dict(tag=tag,device=device_name,form=form,batch=batch,n=len(raw),warmup_calls=17,
        first_call_ms=first,median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),
        q25_ms=float(np.percentile(elapsed,25)),q75_ms=float(np.percentile(elapsed,75)),
        min_ms=float(elapsed.min()),max_ms=float(elapsed.max()),host_timing='perf_counter_ns single-flight',
        affinity=sorted(os.sched_getaffinity(0)),torch_intra=torch.get_num_threads(),torch_inter=torch.get_num_interop_threads(),
        torch_version=str(torch.__version__),cpu_model=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),
        weights_used=sum(state[k].numel() for k in keys),weight_key_order=keys,
        obs_sha256=hashlib.sha256(obs.tobytes()).hexdigest(),action_sha256=hashlib.sha256(results.tobytes()).hexdigest(),
        archive_parity=score(results,archive),fallbacks=fallbacks,hlo=counts,metrics_sample_counts=met,options=options if device_name=='tt' else {})
    (root/'logs'/f'{tag}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(tag,result['n'],result['median_ms'],result['p95_ms'],result['archive_parity'],fallbacks,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('device',choices=['cpu','tt']);p.add_argument('form',choices=['vector','dot_primitive','native','native_no_const_eval']);p.add_argument('batch',type=int,choices=[1,4]);a=p.parse_args()
    main(a.device,a.form,a.batch)
