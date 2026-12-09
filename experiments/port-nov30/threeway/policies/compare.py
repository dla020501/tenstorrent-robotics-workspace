"""Run one real trained layer on CPU, default TT-XLA and the explicit FP32 contraction path."""
import os,json,sys,hashlib,traceback,math,importlib.metadata
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from groot_author_linear import CategorySpecificLinear
D=Path(__file__).resolve().parent
torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
name,arm=sys.argv[1:3];d=torch.device('cpu')
if arm!='cpu':
    import torch_xla
    from torch_xla.core import xla_model as xm
    from torch_xla.debug.metrics import executed_fallback_ops
    from linkcheck import check
    if arm=='port':torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    d=torch_xla.device()
r=torch.load(D/'fixtures'/f'{name}.pt',weights_only=True)
def on(t):return t.detach().contiguous().to(d)
def sha(t):return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
def compare(a,b):
    x=a.flatten().double();y=b.flatten().double()
    mask=torch.isfinite(x)&torch.isfinite(y)
    if not torch.all(mask):return dict(n=x.numel(),nonfinite=int((~mask).sum()))
    delta=x-y;return dict(n=x.numel(),nonfinite=0,max=float(delta.abs().max()),mae=float(delta.abs().mean()),rmse=float(delta.square().mean().sqrt()),
                           rel_l2=float(delta.norm()/y.norm().clamp_min(1e-35)),cos=float(torch.nn.functional.cosine_similarity(x,y,dim=0)),atol1e5=int((delta.abs()>1e-5).sum()))
def tree(t,dim):
    t=t.movedim(dim,-1);n=t.shape[-1];k=1<<(int(n)-1).bit_length()
    if n!=k:t=F.pad(t,(0,k-n))
    while t.shape[-1]>1:t=t[...,::2]+t[...,1::2]
    return t.squeeze(-1)
def mm(a,b,op):
    # Same binary-tree products, output blocking and FP32 accumulator as the archived port.
    blocks=[]
    for i in range(0,len(a),64):
        cols=[]
        for j in range(0,b.shape[1],64):
            ps=[]
            for k in range(0,a.shape[1],1024):
                x=on(a[i:i+64,k:k+1024]);y=on(b[k:k+1024,j:j+64])
                ps.append(tree(x[:,:,None]*y[None],1))
            while len(ps)>1:
                ps=[ps[p]+ps[p+1] if p+1<len(ps) else ps[p] for p in range(0,len(ps),2)]
            if i==0 and j==0:
                hlo=xm.get_stablehlo([ps[0]]);assert not any(x in hlo for x in ('stablehlo.dot','bf16','xf16'))
                (D/'results'/f'{name}-{op}.mlir').write_text(hlo)
            cols.append(ps[0].cpu())
        blocks.append(torch.cat(cols,1))
    return torch.cat(blocks,0)
lr=r.get('lr',.0001);x,w,b,dy=r['x'],r['w'],r.get('b'),r['dy']
report=dict(model=name,arm=arm,input_sha256=sha(x),weight_sha256=sha(w),cotangent_sha256=sha(dy),logical_shape=[len(x),w.shape[1],len(w)],upstream_loss=r['loss'],fixture=r['provenance'],learning_rate=lr,torch=torch.__version__,native_path='Unmodified source-selected nn.Linear with its normal Torch forward/autograd/SGD, or original CategorySpecificLinear for GR00T.',port_path='Explicit FP32 elementwise products and padded binary sums for both contractions, then device-side SGD; host joins output blocks; real saved loss cotangent held identical across arms.')
try:
    if arm=='port':
        pred=mm(x,w.T,'forward')
        if b is not None:pred=(on(pred)+on(b)).cpu()
        grad=mm(dy.T,x,'backward')
        new=(on(w)-lr*on(grad)).cpu()
        if b is not None:
            gb=tree(on(dy),0).cpu();bb=(on(b)-lr*on(gb)).cpu()
    else:
        if name=='groot':
            mod=CategorySpecificLinear(*r['full_ws'].shape)
            with torch.no_grad():mod.W.copy_(r['full_ws']);mod.b.copy_(r['full_bs']);mod.W[r['category']].copy_(w.T);mod.b[r['category']].copy_(b)
            mod=mod.to(d);choice=torch.tensor([r['category']],dtype=torch.long,device=d)
            y=mod(on(x)[None],choice)[0]
        else:
            mod=nn.Linear(w.shape[1],len(w),bias=b is not None)
            with torch.no_grad():
                mod.weight.copy_(w)
                if b is not None:mod.bias.copy_(b)
            mod=mod.to(d);y=mod(on(x))
        if arm=='native':
            hlo=xm.get_stablehlo([y]);(D/'results'/f'{name}-native.mlir').write_text(hlo)
            report['native_hlo_has_dot']='stablehlo.dot' in hlo
        pred=y.detach().cpu()
        y.backward(on(dy))
        if name=='groot':g=mod.W.grad.detach().cpu()[r['category']].T;gg=mod.b.grad.detach().cpu()[r['category']]
        else:g=mod.weight.grad;gg=mod.bias.grad if b is not None else None
        grad=g.detach().cpu().clone()
        if b is not None:gb=gg.detach().cpu().clone()
        optimizer=torch.optim.SGD(mod.parameters(),lr=lr,foreach=False);optimizer.step()
        if name=='groot':new=mod.W.detach().cpu()[r['category']].T;bb=mod.b.detach().cpu()[r['category']]
        else:new=mod.weight.detach().cpu();bb=mod.bias.detach().cpu() if b is not None else None
    state=dict(forward=pred,gradient=grad,weight_after=new)
    if b is not None:state.update(bias_gradient=gb,bias_after=bb)
    if arm=='cpu':
        torch.save(state,D/'work'/f'{name}-reference.pt')
    ref=torch.load(D/'work'/f'{name}-reference.pt',weights_only=True)
    report.update(status='completed',error={k:compare(t,ref[k]) for k,t in state.items()},change_count=int((new!=w).sum()),against_original_forward=compare(pred,r['y']),against_original_gradient=compare(grad,r['gold_weight_grad']))
except Exception as e:
    report.update(status='error',exception=type(e).__name__,message=str(e)[:2400]);traceback.print_exc()
if arm!='cpu':
    report.update(pcie=check(),fallback=executed_fallback_ops(),pjrt=importlib.metadata.version('pjrt-plugin-tt'))
(D/'results'/f'{name}-{arm}.json').write_text(json.dumps(report,indent=2,allow_nan=False))
print(name,arm,report['status'],report.get('error',{}).get('forward'),flush=True)
