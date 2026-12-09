from pathlib import Path
from contextlib import nullcontext
from importlib.metadata import version
import json, math, os, re, time, traceback
import torch
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.debug.metrics as metrics
from torch.nn.attention import sdpa_kernel, SDPBackend
opts={'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'}
torch_xla.set_custom_compile_options(opts)
torch.autograd.set_multithreading_enabled(False)
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
report={'torch':torch.__version__,'torch_xla':version('torch-xla'),'pjrt':version('pjrt-plugin-tt'),'visible_chip':os.getenv('TT_VISIBLE_DEVICES'),'compile_options':opts,'seed':17,'cases':{},'scope':'FP32 isolated operator probes on common synthetic inputs. No model training, parameter updates, or rollout.'}
def save():
    (root/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False))
def stats(value,ref):
    value=value.detach().cpu()
    ref=ref.detach().cpu()
    d=(value-ref).abs()
    return {'elements':ref.numel(),'finite':int(value.isfinite().sum()),'cpu_finite':int(ref.isfinite().sum()),'mae':float(d.mean()) if d.isfinite().all() else None,'max_abs':float(d.max()) if d.isfinite().all() else None,'cpu_abs_mean':float(ref.abs().mean())}
def snap(case,stage,vals):
    h=xm.get_stablehlo(vals)
    (root/(case+'-'+stage+'.mlir')).write_text(h)
    return {k:h.count('stablehlo.'+k) for k in ('custom_call','dot_general','convolution','reduce','exponential','rsqrt')}
def run(case,op,initial,grad):
    row=report['cases'][case]={'input_shapes':[list(t.shape) for t in initial],'grad_shape':list(grad.shape),'stage':'cpu_forward'}
    torch.manual_seed(17)
    def init(dev):
        return [t.detach().to(dev).clone().requires_grad_() for t in initial]
    c=init('cpu')
    try:
        y=op(*c)
        cg=torch.autograd.grad(y,c,grad)
        row['cpu_forward_abs_mean']=float(y.detach().abs().mean())
        row['stage']='tt_forward'
        metrics.clear_all()
        n=init(tt)
        z=op(*n)
        row['npu_forward_hlo']=snap(case,'forward',[z])
        row['forward']=stats(z,y)
        row['fallback_after_forward']=metrics.executed_fallback_ops()
        save()
        row['stage']='tt_backward'
        gradient=torch.autograd.grad(z,n,grad.to(tt))
        row['npu_backward_hlo']=snap(case,'backward',list(gradient))
        row['gradients']=[stats(a,b) for a,b in zip(gradient,cg)]
        row['fallback_after_backward']=metrics.executed_fallback_ops()
        row['status']='pass'
    except Exception as e:
        row['status']='exception'
        row['exception_type']=str(type(e).__name__)
        row['message']=str(e)[:16000]
        row['trace']=traceback.format_exc()[-4500:]
        row['fallback_after_exception']=metrics.executed_fallback_ops()
    save()
    print(case,row['status'],row['stage'],row.get('forward'),row.get('gradients'),row.get('message','')[:220],flush=True)
g=torch.Generator().manual_seed(17)
def rnd(*size): return torch.randn(*size,generator=g,dtype=torch.float32)
tt=torch_xla.device()
report['fds']=sorted({str(p.resolve()) for p in Path('/proc/self/fd').iterdir() if 'tenstorrent' in str(p.resolve())})
save()
qkv=[rnd(1,2,128,64) for _ in range(3)]
grad=rnd(1,2,128,64)
def attn(q,k,v): return F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
def math_attn(q,k,v):
    with sdpa_kernel(SDPBackend.MATH):
        return attn(q,k,v)
def eager(q,k,v):
    s=(q@k.transpose(-2,-1))/math.sqrt(q.shape[-1])
    mask=torch.ones(s.shape[-2:],device=q.device,dtype=torch.bool).tril()
    return s.masked_fill(~mask,float('-inf')).softmax(-1)@v
for name,f in [('attention-default',attn),('attention-math',math_attn),('attention-manual',eager)]:
    run(name,f,qkv,grad)
x=rnd(1,512,16)
w,b=rnd(512),rnd(512)
run('diffusion-groupnorm',lambda x,w,b:F.group_norm(x,8,w,b,1e-5),[x,w,b],rnd(*x.shape))
print('done',flush=True)
