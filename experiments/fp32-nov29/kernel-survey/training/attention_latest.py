"""Direct TTNN BF16 decomposed SDPA VJP including fixed Bernoulli dropout mask; no fused backward or on-chip RNG."""
from pathlib import Path
import torch,ttnn,os,json,math,sys
r=Path(__file__).parent;torch.set_num_threads(1);torch.manual_seed(792);s=32
length=int(sys.argv[1]);shape=(1,2,s,s)
q,k,v=[torch.randn((1,2,n,s)).to(torch.bfloat16).float().requires_grad_() for n in (s,length,length)]
dy=torch.randn(shape).to(torch.bfloat16).float()
u=torch.rand(1,2,s,length);m=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
def t(x):return ttnn.from_torch(x.detach().to(torch.bfloat16),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=m)
def tr(x):return ttnn.transpose(x,-2,-1)
def stat(a,b):
 a=a.detach().reshape(-1).float();b=ttnn.to_torch(b).reshape(-1).float();d=(a-b).abs()
 return dict(n=a.numel(),mae=d.mean().item(),max=d.max().item(),pcc=torch.corrcoef(torch.stack([a,b]))[0,1].item(),nonfinite=int((~b.isfinite()).sum()))
z={}
try:
 tq,tk,tv,td=map(t,(q,k,v,dy))
 for prob in (0.,.25):
    # Use identical quantized mask scale on all paths to isolate device arithmetic.
    mask=((u>=prob).float()/(1-prob)).to(torch.bfloat16).float();mt=t(mask)
    a=(q@k.transpose(-1,-2)/math.sqrt(s)).softmax(-1);p=a*mask;out=p@v
    g=torch.autograd.grad(out,(q,k,v),dy)
    att=ttnn.softmax(ttnn.multiply(ttnn.matmul(tq,tr(tk)),1/math.sqrt(s)),dim=-1)
    ptt=ttnn.multiply(att,mt);o=ttnn.matmul(ptt,tv);dv=ttnn.matmul(tr(ptt),td)
    da=ttnn.multiply(ttnn.matmul(td,tr(tv)),mt);row=ttnn.sum(ttnn.multiply(att,da),dim=-1,keepdim=True)
    ds=ttnn.multiply(ttnn.multiply(att,ttnn.subtract(da,row)),1/math.sqrt(s))
    dq=ttnn.matmul(ds,tk);dk=ttnn.matmul(tr(ds),tq)
    rec={n:stat(a,b) for n,a,b in zip(('out','dq','dk','dv'),(out,*g),(o,dq,dk,dv))}
    if length==s and prob==0 and hasattr(ttnn.transformer,'scaled_dot_product_attention'):
        rec['native_fused_forward']=stat(out,ttnn.transformer.scaled_dot_product_attention(tq,tk,tv,is_causal=False))
    z[str(prob)]=rec;(r/('attention-latest-'+str(length)+'.json')).write_text(json.dumps(z,indent=2,allow_nan=False));print(prob,rec,flush=True)
finally:ttnn.close_mesh_device(m)
