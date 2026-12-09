from pcie_proof import inspect
from importlib.metadata import version
from pathlib import Path
import hashlib,json,math,os,statistics,time
import torch
import torch.nn.functional as F
import torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug import metrics
root=Path(__file__).resolve().parent
fixture=torch.load(root/'act-head-fixture.pt',map_location='cpu',weights_only=True)
names=('loss','weight_gradient','bias_gradient','updated_weight','updated_bias')
input_keys=('hidden','target','mask','w','b','kl_const')
args=tuple(fixture[k] for k in input_keys)
rate=1e-4
N,W=60,10
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.autograd.set_multithreading_enabled(False)
def cpu_auto(x,y,pad,w,b,kl):
    ww=w.detach().requires_grad_();bb=b.detach().requires_grad_()
    pred=x@ww.T+bb
    loss=((pred-y).abs()*(~pad[:,None])).mean()+kl
    dw,db=torch.autograd.grad(loss,(ww,bb))
    return (loss.detach(),dw,db,w-rate*dw,b-rate*db)
def pairreduce(a,axis):
    n=a.shape[axis]
    largest=1<<(n.bit_length()-1)
    a=a.movedim(axis,-1)
    tail=pairreduce(a[...,largest:],-1) if n!=largest else None
    a=a[...,:largest] if tail is not None else a
    while a.shape[-1]>1:
        a=a.reshape(*a.shape[:-1],a.shape[-1]//2,2)
        a=a.select(-1,0)+a.select(-1,1)
    first=a.squeeze(-1)
    return first+tail if tail is not None else first
def tree_mm(a,b):
    # Same binary tree of FP32 multiplies/adds as the previous ACT projection;
    # temporary transposition only changes memory layout, not contraction order.
    return pairreduce(a.unsqueeze(-1)*b.unsqueeze(0),1)
def vector_update(x,y,pad,w,b,kl):
    pred=tree_mm(x,w.T)+b
    mask=(~pad[:,None]).float()
    err=pred-y
    inv=1./y.numel()
    loss=pairreduce((err.abs()*mask).reshape(-1),0)*inv+kl
    dydw=torch.sign(err)*mask*inv
    dw=tree_mm(dydw.T,x)
    db=pairreduce(dydw,0)
    return loss,dw,db,w-rate*dw,b-rate*db
def err(x,y):
    t=x.detach().cpu().contiguous()
    d=(t-y.detach().cpu()).abs()
    return dict(elements=t.numel(),finite=int(t.isfinite().sum()),exact=int((d==0).sum()),mae=float(d.float().mean()),max_abs=float(d.max()),sha256=hashlib.sha256(t.numpy().tobytes()).hexdigest(),**({'value':float(t)} if t.numel()==1 else {}))
ref=cpu_auto(*args)
orig_ref=(fixture['full_cpu_loss'],fixture['full_cpu_dw'],fixture['full_cpu_db'],args[3]-rate*fixture['full_cpu_dw'],args[4]-rate*fixture['full_cpu_db'])
def trace(a,b):return {k:err(t,u) for k,t,u in zip(names,a,b)}
def counts():
    return {n:int(metrics.metric_data(n)[0]) for n in metrics.metric_names() if n in ('ExecuteTime','ExecuteReplicatedTime','CompileTime','TransferFromDeviceTime','TransferToDeviceTime','ExecuteParallelTime')}
def cct():
    return {n:int(metrics.counter_value(n)) for n in metrics.counter_names() if n in ('CachedCompile','UncachedCompile','MarkStep','ExecuteComputation','SyncTensorsToData')}
opts={'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'}
torch_xla.set_custom_compile_options(opts)
report={'scope':'A single supervised ACT action-readout update from the same released weights and recorded ALOHA window on every call. L1, exact analytic head gradients, stateless SGD and the frozen KL scalar are included. Excludes frozen backbone, rollout, optimizer momentum, dataset loading. CPU-native uses autograd; vector CPU and XLA use explicit FP32 multiply/pairwise-add for contractions and an analytic L1 gradient. This makes the original vector projection/gradient arithmetic resident together with loss and SGD.','n':N,'warmup':W,'torch':torch.__version__,'torch_xla':version('torch-xla'),'pjrt':version('pjrt-plugin-tt'),'cpu_affinity':sorted(os.sched_getaffinity(0)),'threads':torch.get_num_threads(),'selector':os.getenv('TT_VISIBLE_DEVICES'),'opts':opts,'rate':rate,'provenance':json.loads((root/'provenance.json').read_text()),'original_cpu_autograd_vs_this_cpu':trace(ref,orig_ref),'cases':{}}
def save(): (root/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
def run(name,fn,accel,host):
    inspect('before:'+name,'act',accel)
    sync=(lambda:torch_xla.sync(wait=True)) if accel else (lambda:None)
    for i in range(W):
        out=fn();sync()
    if accel:metrics.clear_all()
    dur=[];proof=[]
    for i in range(N):
        start=time.perf_counter_ns()
        out=fn();sync()
        dur.append(time.perf_counter_ns()-start)
        if accel:proof.append(counts())
    cc=cct() if accel else {}
    falls={s:int(metrics.counter_value(s)) for s in metrics.executed_fallback_ops()} if accel else {}
    row={'latency_ns':dur,'p50_ms':statistics.median(dur)/1e6,'p95_ms':sorted(dur)[math.ceil(.95*N)-1]/1e6,'explicit_input_upload_and_output_readback_timed':host,'device_resident_input_and_output_boundary':bool(accel and not host),'synchronized_after_every_sample':True,'fallback_counts':falls,'metric_counts_per_sample':proof,'counters':cc,'original_autograd_comparison':trace(out,orig_ref),'cpu_reference_comparison':trace(out,ref)}
    if accel:
        row['execution_metric_increments']=dict()
        for k in ('ExecuteTime','ExecuteReplicatedTime','ExecuteParallelTime'):
            if k in proof[-1]:
                cumul=[z.get(k,0) for z in proof]; increments=[b-a for a,b in zip([0]+cumul[:-1],cumul)]
                row['execution_metric_increments'][k]=dict(min=min(increments),max=max(increments),total=cumul[-1])
    inspect('after:'+name,'act',accel)
    report['cases'][name]=row;save()
    print(name,row['p50_ms'],row['p95_ms'],row.get('execution_metric_increments'),cc,falls,flush=True)
run('cpu_native_autograd',lambda:cpu_auto(*args),False,False)
run('cpu_matched_vector',lambda:vector_update(*args),False,False)
tt=torch_xla.device()
report['fd']=sorted({str(p.resolve()) for p in Path('/proc/self/fd').iterdir() if 'tenstorrent' in str(p.resolve())})
xargs=tuple(a.to(tt) for a in args)
torch_xla.sync(wait=True)
probe=vector_update(*xargs)
h=xm.get_stablehlo(list(probe));(root/'act-update.mlir').write_text(h)
report['hlo_check']={'argument_signature':next(l.strip() for l in h.splitlines() if 'func.func @main' in l),'dot_general':h.count('stablehlo.dot_general'),'low_precision_float_or_f64_types':sum(h.count(k) for k in ('bf16','xf16','xf64')),'multiply':h.count('stablehlo.multiply'),'add':h.count('stablehlo.add')}
assert not report['hlo_check']['dot_general'] and not report['hlo_check']['low_precision_float_or_f64_types']
torch_xla.sync(wait=True)
run('xla_resident_vector',lambda:vector_update(*xargs),True,False)
def roundtrip():
    result=vector_update(*(a.to(tt) for a in args))
    # Materialize all five outputs in the same graph, then actually copy them to host.
    torch_xla.sync(wait=True)
    return tuple(a.cpu() for a in result)
run('xla_host_roundtrip_vector',roundtrip,True,True)
