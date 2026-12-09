import sys,json,re,traceback,os
from pathlib import Path
from importlib.metadata import version
import torch
import torch.nn.functional as F
import torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug import metrics
import torchvision
from torchvision.ops import roi_align
root=Path(__file__).resolve().parent
case=sys.argv[1]
work=root/'cases'/case
work.mkdir(parents=True,exist_ok=True)
opts={'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'}
torch_xla.set_custom_compile_options(opts)
torch.autograd.set_multithreading_enabled(False)
torch.set_num_threads(1)
g=torch.Generator().manual_seed(217)
rand=lambda *shape: torch.rand(*shape,generator=g,dtype=torch.float32)
img=rand(1,3,32,32)
grid=rand(1,16,24,2)*2.1-1.05
theta=torch.tensor([[[0.81,-0.21,0.12],[0.13,0.87,-0.06]]],dtype=torch.float32)
output_hw=(16,24)
def fixture():
    if case=='grid-dream-bilinear':
        pad=4;side=32
        src=F.pad(img,(pad,)*4,'replicate')
        v=torch.linspace(-1+1/40,1-1/40,40)[:side]
        coords=torch.stack((v[None,:].expand(side,-1),v[:,None].expand(-1,side)),-1).unsqueeze(0)
        coords=coords+torch.tensor([2.,5.]).view(1,1,1,2)*2/40
        return [src,coords],[True,True],lambda x,uv:F.grid_sample(x,uv,mode='bilinear',padding_mode='zeros',align_corners=False)
    if case=='grid-3d':
        return [rand(1,2,8,12,16),rand(1,4,6,8,3)*2-1],[True,True],lambda x,uv:F.grid_sample(x,uv,mode='bilinear',padding_mode='zeros',align_corners=False)
    if case=='grid-bicubic':
        return [img,grid],[True,True],lambda x,uv:F.grid_sample(x,uv,mode='bicubic',padding_mode='zeros',align_corners=False)
    if case=='affine-grid':
        return [theta],[True],lambda t:F.affine_grid(t,(1,3,16,24),align_corners=False)
    if case=='roi-align':
        boxes=torch.tensor([[0.,1.5,1.25,22.5,26.25],[0.,6.25,8.5,30.,24.75]])
        return [img,boxes],[True,False],lambda x,b:roi_align(x,b,(4,6),spatial_scale=1.,sampling_ratio=2,aligned=True)
    if case.startswith('interpolate-'):
        mode=case.split('-')[1]
        if mode=='nearest': return [img],[True],lambda x:F.interpolate(x,size=output_hw,mode=mode)
        return [img],[True],lambda x:F.interpolate(x,size=output_hw,mode=mode,align_corners=False,antialias=case.endswith('-aa'))
    if case=='positive':
        return [img],[True],lambda x:x*2+1
    raise ValueError(case)
row={'case':case,'scope':'Synthetic one-operator FP32, identical input and upstream gradient. No model or rollout.','seed':217,'torch':torch.__version__,'torch_xla':version('torch-xla'),'pjrt':version('pjrt-plugin-tt'),'torchvision':torchvision.__version__,'selector':os.environ['TT_VISIBLE_DEVICES'],'compile_options':opts,'stage':'cpu_forward'}
def save():
    (work/'result.json').write_text(json.dumps(row,indent=2,allow_nan=False))
def stats(x):
    x=x.detach().cpu()
    return dict(elements=x.numel(),finite=int(x.isfinite().sum()),abs_mean=float(x.abs().mean()) if x.isfinite().all() else None)
def compare(x,ref):
    x=x.detach().cpu();d=(x-ref.detach().cpu()).abs()
    return stats(x)|dict(mae=float(d.mean()) if d.isfinite().all() else None,max=float(d.max()) if d.isfinite().all() else None,exact=int((d==0).sum()))
def capture(stage,x):
    h=xm.get_stablehlo(x);(work/(stage+'.mlir')).write_text(h)
    return dict(sorted((k,h.count('stablehlo.'+k+' ')) for k in set(re.findall(r'stablehlo\.(\w+)',h))))
def fallbacks():
    return {str(s):metrics.counter_value(s) for s in metrics.executed_fallback_ops()}
try:
    src,need,op=fixture()
    row['shape']=[list(s.shape) for s in src];row['requires_grad']=need
    def prepare(dev):
        return [s.detach().to(dev).clone().requires_grad_(n) for s,n in zip(src,need)]
    cpu=prepare('cpu')
    y=op(*cpu); grad=rand(*y.shape)*2-1
    row['cpu_forward']=stats(y);row['output_shape']=list(y.shape);row['stage']='cpu_backward';save()
    ygrads=torch.autograd.grad(y,[t for t,n in zip(cpu,need) if n],grad)
    row['cpu_gradients']=[stats(i) for i in ygrads];row['stage']='tt_forward';save()
    tt=torch_xla.device()
    row['fd']=sorted({str(p.resolve()) for p in Path('/proc/self/fd').iterdir() if 'tenstorrent' in str(p.resolve())})
    tx=prepare(tt);tg=grad.to(tt);torch_xla.sync(wait=True);metrics.clear_all()
    a=op(*tx)
    row['forward_ops']=capture('forward',[a])
    row['forward_error']=compare(a,y)
    row['forward_cpu_fallback']=fallbacks();row['stage']='tt_backward';save()
    ag=torch.autograd.grad(a,[t for t,n in zip(tx,need) if n],tg)
    row['backward_ops']=capture('backward',list(ag))
    row['gradient_errors']=[compare(x,y) for x,y in zip(ag,ygrads)]
    row['cumulative_cpu_fallback']=fallbacks()
    row['stage']='complete'
except Exception as e:
    row['exception']=type(e).__name__
    row['error']=str(e)[:8000]
    row['traceback_tail']=traceback.format_exc()[-5100:]
    row['cpu_fallback_at_exception']=fallbacks()
save()
print(case,row['stage'],row.get('forward_cpu_fallback'),row.get('cumulative_cpu_fallback'),str(row.get('error',''))[:260],flush=True)
