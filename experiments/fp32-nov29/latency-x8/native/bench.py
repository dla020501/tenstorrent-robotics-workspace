"""Single-request CPU and TTNN application latency. All durations are in microseconds."""
from linkcheck import check
import argparse
import hashlib
import json
import os
import random
import statistics
import time
from importlib.metadata import version
from pathlib import Path
import torch
import ttnn
from safetensors import safe_open

p=argparse.ArgumentParser()
p.add_argument('--openvla',type=Path,required=True,help='Directory with head_inputs.pt and cpu_fp32.json from the original OpenVLA replay')
p.add_argument('--case',action='append')
p.add_argument('--out',type=Path,default=Path('results.json'))
p.add_argument('--blocks',type=int,default=3)
p.add_argument('--repeats',type=int,default=25)
args=p.parse_args()
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision('highest')
torch.manual_seed(9322)
SHAPES={'mm32':32,'mm256':256,'mm1024':1024,'mm2048':2048}
order=['cdf','pow','prod','gelu',*SHAPES,'openvla_action','openvla_vocab']
device=ttnn.open_mesh_device(ttnn.MeshShape(1,1),physical_device_ids=[0])
config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=True)
def upload(x):
    dt=ttnn.bfloat16 if x.dtype==torch.bfloat16 else ttnn.float32
    return ttnn.from_torch(x,dtype=dt,layout=ttnn.TILE_LAYOUT,device=device)
def sync():
    ttnn.synchronize_device(device)
def sha(x):
    return hashlib.sha256(memoryview(x.contiguous().view(torch.uint8).numpy())).hexdigest()
def percentile(values,q):
    s=sorted(values); location=(len(s)-1)*q
    low=int(location); frac=location-low
    return s[low]+frac*(s[min(low+1,len(s)-1)]-s[low])
def metrics(x,ref):
    x=x.float();ref=ref.float()
    delta=(x-ref).abs()
    return {'shape':list(ref.shape),'finite':int(x.isfinite().sum()),'total':ref.numel(),'mae':float(delta.mean()),'max_abs':float(delta.max()),'cpu_abs_mean':float(ref.abs().mean()),'argmax_match_rows':int((x.argmax(-1)==ref.argmax(-1)).sum())}
def make_case(case):
    if case in SHAPES or case.startswith('openvla_'):
        if case in SHAPES:
            n=SHAPES[case]
            x=torch.randn(n,n);w=torch.randn(n,n)/n**0.5
        else:
            state=torch.load(args.openvla/'head_inputs.pt',map_location='cpu',weights_only=True)
            x=state['hidden']
            if case=='openvla_action':
                w=state['action_rows']
            else:
                base=Path(json.loads((args.openvla/'cpu_fp32.json').read_text())['checkpoint'])
                key='language_model.lm_head.weight'
                shard=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'][key]
                with safe_open(base/shard,framework='pt',device='cpu') as f:
                    w=f.get_tensor(key).float()
                assert torch.equal(w[31744:32000],state['action_rows'])
        tw=upload(w.T.contiguous());sync()
        return [x],lambda a:torch.nn.functional.linear(a,w),lambda a:ttnn.matmul(a,tw,dtype=ttnn.float32,compute_kernel_config=config),{'resident_weight_shape':list(w.shape),'weight_sha256':sha(w)}
    if case=='gelu':
        x=torch.linspace(-5,5,1024).reshape(32,32).bfloat16()
        return [torch.ones_like(x),x],lambda g,a:torch.ops.aten.gelu_backward(g,a,approximate='none'),lambda g,a:ttnn.gelu_bw(g,a,variant=ttnn.GeluVariant.Accurate)[0],{}
    if case=='cdf':
        x=torch.softmax(torch.tensor([-.9,.2,1.1,-.4]),0).reshape(1,1,1,4)
        return [x],lambda a:a.cumsum(-1),lambda a:ttnn.cumsum(a,dim=3),{}
    x=torch.ones(1,1,32,32);x[...,0]=0.
    if case=='prod':
        x[...,1]=2.
        # Use the actual PyTorch autograd backward with the matching precomputed forward graph.
        g=torch.ones_like(x[...,:1])
        a=x.detach().requires_grad_(); y=a.prod(dim=-1,keepdim=True)
        return [g,x],lambda go,_:torch.autograd.grad(y,a,go,retain_graph=True)[0],lambda go,a:ttnn.prod_bw(go,a,dim=3)[0],{}
    x[...,1]=-2.
    g=torch.ones_like(x)
    a=x.detach().requires_grad_();y=a.pow(2.0)
    return [g,x],lambda go,_:torch.autograd.grad(y,a,go,retain_graph=True)[0],lambda go,a:ttnn.pow_bw(go,a,2.)[0],{}

def bench(case):
    xs,cpu,npu,info=make_case(case)
    stored=[upload(x) for x in xs];sync()
    def resident():
        y=npu(*stored);sync();return y
    def host():
        ins=[upload(x) for x in xs]; y=npu(*ins)
        result=ttnn.to_torch(y);sync();return result
    ref=cpu(*xs)
    from_res=ttnn.to_torch(resident())
    from_host=host()
    row={'case':case,'inputs':[{'shape':list(x.shape),'dtype':str(x.dtype),'sha256':sha(x)} for x in xs],
         **info,'error_against_timed_cpu':metrics(from_res,ref),'host_matches_resident':torch.equal(from_host,from_res),'paths':{}}
    if case.startswith('openvla_'):
        state=torch.load(args.openvla/'head_inputs.pt',weights_only=True)
        target=state.get('reference_full_logits' if case=='openvla_vocab' else 'reference_logits')
        if target is not None:
            row['against_original_seven_prefix_logits']=metrics(from_res,target)
    calls={'cpu1':lambda:cpu(*xs),'cpu4':lambda:cpu(*xs),'resident':resident,'host':host}
    durations={k:[] for k in calls}
    stages=[]
    for b in range(args.blocks):
        keys=list(calls);random.Random(910+b).shuffle(keys); stages.append(keys)
        for path in keys:
            torch.set_num_threads(1 if path=='cpu1' else 4)
            fn=calls[path]
            for _ in range(6):fn()
            for _ in range(args.repeats):
                begin=time.perf_counter_ns(); y=fn();elapsed=(time.perf_counter_ns()-begin)/1000
                del y
                durations[path].append(elapsed)
    for k,v in durations.items():
        row['paths'][k]={'n':len(v),'p50_us':statistics.median(v),'p95_us':percentile(v,.95),'samples_us':v}
    row['block_order']=stages
    return row

data={'environ':{'ttnn':version('ttnn'),'torch':torch.__version__,'affinity':sorted(os.sched_getaffinity(0)),'cpu':next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'tt_visible':os.environ['TT_VISIBLE_DEVICES'],'threads_cpu':[1,4],'npu_host_threads':4,'blocks':args.blocks,'n_per_block':args.repeats,'warmups_per_block':6,'devices_open':[str(p.resolve()) for p in Path('/proc/self/fd').iterdir() if 'tenstorrent' in str(p.resolve())],'config':str(config),'scope':'One Python request at a time; warm synchronized wall latency, host inputs and outputs or resident device tensors. Matmul weights remain prepared on both sides. No simulation, queue batching, initialization or compiler time. CPU prod and pow use autograd on a prebuilt graph; TTNN uses direct backward; GELU uses a direct backward call on both sides. Population p95 with linear interpolation.'},'results':{}}
try:
    for case in args.case or order:
        before=check()
        try:
            row=bench(case);data['results'][case]=row
            print(case,{n:round(v['p50_us'],2) for n,v in row['paths'].items()},row['error_against_timed_cpu'],flush=True)
        except (ValueError,RuntimeError,TypeError,AttributeError) as e:
            data['results'][case]={'error':str(e).split('backtrace')[0][:1800]}
            print(case,data['results'][case],flush=True)
        data['results'][case]['link_before']=before
        data['results'][case]['link_after']=check()
        args.out.write_text(json.dumps(data,allow_nan=False,indent=2))
finally:
    ttnn.close_mesh_device(device)
