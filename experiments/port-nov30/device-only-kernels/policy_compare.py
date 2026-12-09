"""Replay each policy's native head and original archived FP32 port with the same real activation, weights, upstream loss gradient and SGD rate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from importlib.metadata import version

import numpy as np
import torch
from torch.nn.functional import conv1d
from linkcheck import check

folder=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('policy',choices=['diffusion','flow'])
parser.add_argument('method',choices=['native','port'])
parser.add_argument('--single-thread-autograd',action='store_true')
args=parser.parse_args()
if args.single_thread_autograd:
    torch.autograd.set_multithreading_enabled(False)
name=args.policy+'-'+args.method+('-singlethread' if args.single_thread_autograd else '')
data=torch.load(folder/'inputs'/(args.policy+'.pt'),weights_only=True)
torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
def stats(t):
    t=t.detach().cpu().contiguous()
    return dict(shape=list(t.shape),n=t.numel(),finite=int(t.isfinite().sum()),sha256=hashlib.sha256(t.numpy().tobytes()).hexdigest(),
                max_abs=float(t.abs().max()) if t.isfinite().all() else None)
def diff(x,y):
    t=(x.detach().cpu().double()-y.detach().cpu().double()).abs();good=t[t.isfinite()]
    return dict(finite_pairs=good.numel(),mae=float(good.mean()) if good.numel() else None,max_abs=float(good.max()) if good.numel() else None)
records=data['records']
def op(xs,w,b,backend):
    if backend is None:return [conv1d(x,w,b) for x in xs]
    return [_Linear.apply(x.transpose(1,2),w[:,:,0],b,backend).transpose(1,2).contiguous() for x in xs]
def compute(dev,backend=None):
    w=data['w'].to(dev).detach().requires_grad_();b=data['b'].to(dev).detach().requires_grad_()
    xs=[r['x'].to(dev) for r in records];dys=[r['dy'].to(dev) for r in records]
    ys=op(xs,w,b,backend)
    saved=[y.detach().cpu() for y in ys]
    out['forward_'+('cpu' if dev=='cpu' and backend is None else 'npu')]=[
        {'stats':stats(y),'vs_author_cpu':diff(y,r['expected_y'])} for y,r in zip(saved,records)]
    save()
    dw,db=torch.autograd.grad(ys,(w,b),dys)
    if backend is not None and args.policy=='flow':
        backend.con.send(dict(type='sgd',initial={k:v.detach().numpy() for k,v in dict(weight=w,bias=b).items()},grad={k:v.detach().numpy() for k,v in dict(weight=dw,bias=db).items()},lr=np.float32(1e-4)))
        new=backend.con.recv()
        updated=(torch.from_numpy(new['weight'].copy()),torch.from_numpy(new['bias'].copy()))
    elif dev=='cpu':
        # Native optimizer and the stored Diffusion Policy port use PyTorch SGD.
        updated=(w.detach().clone().add_(dw,alpha=-1e-4),b.detach().clone().add_(db,alpha=-1e-4))
    else:
        updated=(w.detach().clone().add_(dw,alpha=-1e-4),b.detach().clone().add_(db,alpha=-1e-4))
    return [*(v.detach().cpu() for v in (dw,db)),*(v.detach().cpu() for v in updated)]
def save():
    (folder/'results'/(name+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False))
out=dict(policy=args.policy,method=args.method,autograd_multithreading=torch.autograd.is_multithreading_enabled(),torch_version=torch.__version__,pjrt=version('pjrt-plugin-tt'),
         torch_xla=version('torch-xla'),sample=json.loads((folder/'inputs'/(args.policy+'-source.json')).read_text()),
         inputs=[{'x':stats(r['x']),'upstream_gradient':stats(r['dy'])} for r in records],weight=stats(data['w']),bias=stats(data['b']),
         placement='Author CPU Conv1d followed by same source on TT-XLA' if args.method=='native' else
         ('NPU projected GEMM forward/weight gradient, CPU bias and SGD' if args.policy=='diffusion' else 'NPU projected GEMM forward/weight gradient and SGD, CPU bias gradient and host gradient accumulation'))
gold=compute('cpu')
out['native_replay_dweight_vs_original_full_model']=diff(gold[0],data['dw'])
out['native_replay_dbias_vs_original_full_model']=diff(gold[1],data['db'])
torch.testing.assert_close(gold[0],data['dw'],rtol=1e-5,atol=1e-7)
torch.testing.assert_close(gold[1],data['db'],rtol=1e-5,atol=1e-7)
worker=None
try:
    if args.method=='native':
        import torch_xla
        from torch_xla.debug.metrics import executed_fallback_ops
        torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
        dev=torch_xla.device();out['device_before']=check()
        results=compute(dev)
    else:
        run=folder/'runtime'/name;run.mkdir(exist_ok=True);os.environ['FP32_RUN']=str(run)
        sys.path.insert(0,str(folder/(args.policy+'_bridge')))
        from vector_backend import TTBackend
        from tt_smolvla.tt_backend import _Linear
        worker=TTBackend();worker.start()
        out['device_before']=check(worker.proc.pid)
        results=compute('cpu',worker)
    out['grad_and_update']={n:{'candidate':stats(a),'cpu_original':stats(b),'error':diff(a,b)} for n,a,b in zip(['dw','db','updated_w','updated_b'],results,gold)}
except (RuntimeError,OSError,EOFError) as e:
    out['error']=str(e)
if args.method=='native':
    out['device_after']=check()
    out['torch_xla_reported_fallback_operations']=executed_fallback_ops()
else:
    out['device_after']=check(worker.proc.pid);out['manual_bridge_counts']=dict(worker.counts)
    worker.close();out['worker']=json.loads((run/'worker.json').read_text())
save()
print(name,out.get('error'),out.get('grad_and_update',{}).get('dw'),flush=True)
