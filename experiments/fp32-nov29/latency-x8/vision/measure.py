from pcie_proof import inspect
from pathlib import Path
from importlib.metadata import version
import hashlib,json,math,os,platform,statistics,sys,time
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.autograd.set_multithreading_enabled(False)
root=Path(__file__).resolve().parent
backend=sys.argv[1]
N,W=200,25
rng=torch.Generator().manual_seed(217)
image=torch.rand(1,3,32,32,generator=rng)
src=F.pad(image,(4,4,4,4),'replicate')
v=torch.linspace(-1+1/40,1-1/40,40)[:32]
uv=torch.stack((v[None,:].expand(32,-1),v[:,None].expand(-1,32)),-1).unsqueeze(0)
grid=uv+torch.tensor([2.,5.]).view(1,1,1,2)*2/40
grad=torch.rand(1,3,32,32,generator=rng)*2-1
def sample(x,coords): return F.grid_sample(x,coords,mode='bilinear',padding_mode='zeros',align_corners=False)
def fwd_grad(x,coords,up):
    out=sample(x,coords)
    return (out,)+tuple(torch.autograd.grad(out,(x,coords),up))
ref=fwd_grad(src.clone().requires_grad_(),grid.clone().requires_grad_(),grad)
def digest(x):return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()
def err(x,y):
    x=x.detach().cpu().contiguous();y=y.detach().cpu()
    d=(x-y).abs()
    return {'elements':x.numel(),'exact':int((d==0).sum()),'mae':float(d.mean()),'max_abs':float(d.max()),'sha256':digest(x)}
def masks():
    d={}
    for f in Path('/proc/self/task').glob('*/status'):
        try:
            v=next(l.split(':',1)[1].strip() for l in f.read_text().splitlines() if l.startswith('Cpus_allowed_list:'))
            d[v]=d.get(v,0)+1
        except (StopIteration,FileNotFoundError):pass
    return d
res={'backend':backend,'torch':torch.__version__,'shape':{'source':list(src.shape),'grid':list(grid.shape),'output':list(ref[0].shape)},'fixture':{'seed':217,'shift_xy':[2,5],'replicate_pad_source_pixels':4,'map_align_corners':False,'sha256_source':digest(src),'sha256_grid':digest(grid),'sha256_cpu_output':digest(ref[0]),'sha256_grad_output':digest(grad)},'n':N,'warmup':W,'cpu_affinity':sorted(os.sched_getaffinity(0)),'torch_threads':torch.get_num_threads(),'omp_threads':os.getenv('OMP_NUM_THREADS'),'host_cpu':next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown'),'selector':os.getenv('TT_VISIBLE_DEVICES'),'cases':{}}
def save(): (root/(backend+'.json')).write_text(json.dumps(res,indent=2))
noop=lambda:None
def bench(name,op,sync,read,refs,flags,clear=noop,counters=lambda:{}):
    inspect('before:'+name,backend,not name.startswith('cpu_'))
    # Use a fixed materialized fixture for each backend; each call computes a new result.
    for i in range(W):
        out=op();sync()
    clear()
    samples=[]
    for i in range(N):
        t=time.perf_counter_ns()
        out=op();sync()
        samples.append(time.perf_counter_ns()-t)
    metrics=counters()
    cpu=read(out)
    delta=[err(a,b) for a,b in zip(cpu,refs)]
    v=sorted(samples)
    percentile=lambda p:v[math.ceil(len(v)*p)-1]/1e6
    res['cases'][name]=dict(flags=flags,latency_ms_p50=statistics.median(samples)/1e6,latency_ms_p95=percentile(.95),latency_ns=samples,
                            mean_ms=statistics.mean(samples)/1e6,sync_in_timer=flags['sync'],executed_fallback_counts=metrics,output_or_grad_errors=delta,
                            affinity_after_timing=sorted(os.sched_getaffinity(0)),thread_affinity=masks())
    inspect('after:'+name,backend,not name.startswith('cpu_'))
    save();print(name,round(res['cases'][name]['latency_ms_p50'],6),round(res['cases'][name]['latency_ms_p95'],6),metrics,flush=True)
def flags(resident,host_transfer,stage,sync,backend,crop=False,back=False):
 return dict(backend=backend,resident_in_out=resident,upload_and_download_timed=host_transfer,includes_nhwc_pad32_crop_rgb=crop,prebuilt_spatial_padding_and_grid=True,stage=stage,grad_input_and_grid=back,sync=sync)
if backend=='torch_xla':
 import torch_xla
 from torch_xla.debug import metrics
 opts={'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'}
 torch_xla.set_custom_compile_options(opts)
 res['torch_xla']=version('torch-xla');res['pjrt_plugin_tt']=version('pjrt-plugin-tt');res['compile_options']=opts
 cx=src.clone().requires_grad_();cg=grid.clone().requires_grad_()
 bench('cpu_forward',lambda:sample(src,grid),noop,lambda t:[t],ref[:1],flags(False,False,'forward','CPU synchronous','CPU'))
 bench('cpu_forward_backward',lambda:fwd_grad(cx,cg,grad),noop,lambda t:t,ref,flags(False,False,'forward+autograd','CPU synchronous','CPU',back=True))
 tt=torch_xla.device()
 devsrc=src.to(tt);devgrid=grid.to(tt);d_grad=grad.to(tt)
 xx=src.clone().to(tt).requires_grad_();gg=grid.clone().to(tt).requires_grad_()
 sync=lambda:torch_xla.sync(wait=True)
 sync()
 count=lambda:{s:int(metrics.counter_value(s)) for s in metrics.executed_fallback_ops()}
 res['fd']=sorted({str(f.resolve()) for f in Path('/proc/self/fd').iterdir() if 'tenstorrent' in str(f.resolve())})
 bench('xla_resident_forward',lambda:sample(devsrc,devgrid),sync,lambda t:[t.cpu()],ref[:1],flags(True,False,'forward','torch_xla.sync(wait=True)','TT-XLA'),metrics.clear_all,count)
 bench('xla_host_roundtrip_forward',lambda:sample(src.to(tt),grid.to(tt)).cpu(),sync,lambda t:[t],ref[:1],flags(False,True,'forward','output.cpu() and torch_xla.sync(wait=True)','TT-XLA'),metrics.clear_all,count)
 bench('xla_resident_forward_backward',lambda:fwd_grad(xx,gg,d_grad),sync,lambda t:[a.cpu() for a in t],ref,flags(True,False,'forward+autograd','torch_xla.sync(wait=True)','TT-XLA',back=True),metrics.clear_all,count)
 def roundtrip_grad():
    x=src.to(tt).requires_grad_();u=grid.to(tt).requires_grad_()
    return tuple(t.cpu() for t in fwd_grad(x,u,grad.to(tt)))
 bench('xla_host_roundtrip_forward_backward',roundtrip_grad,sync,lambda t:t,ref,flags(False,True,'forward+autograd','outputs.cpu() and torch_xla.sync(wait=True)','TT-XLA',back=True),metrics.clear_all,count)
elif backend=='ttnn082':
 import ttnn
 res['ttnn']=version('ttnn')
 assert res['ttnn']=='0.82.0',res['ttnn']
 with torch.no_grad():
    bench('cpu_forward_native_runtime',lambda:sample(src,grid),noop,lambda t:[t],ref[:1],flags(False,False,'forward','CPU synchronous','CPU'))
    dev=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        res['fd']=sorted({str(f.resolve()) for f in Path('/proc/self/fd').iterdir() if 'tenstorrent' in str(f.resolve())})
        def host_pack():return F.pad(src.permute(0,2,3,1),(0,29)).contiguous()
        def load(x):return ttnn.from_torch(x,dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=dev)
        def host_read(y):return ttnn.to_torch(y)[...,:3].permute(0,3,1,2).contiguous()
        def kernel(data,uv):return ttnn.grid_sample(data,uv,mode='bilinear',padding_mode='zeros',align_corners=False,use_precomputed_grid=False)
        sync=lambda:ttnn.synchronize_device(dev)
        ds=load(host_pack());dg=load(grid);sync()
        bench('ttnn_resident_forward',lambda:kernel(ds,dg),sync,lambda t:[host_read(t)],ref[:1],flags(True,False,'forward','ttnn.synchronize_device','native TTNN'))
        bench('ttnn_host_roundtrip_forward',lambda:host_read(kernel(load(host_pack()),load(grid))),sync,lambda t:[t],ref[:1],flags(False,True,'forward','ttnn.to_torch and synchronize_device','native TTNN',crop=True))
    finally:ttnn.close_mesh_device(dev)
save()
