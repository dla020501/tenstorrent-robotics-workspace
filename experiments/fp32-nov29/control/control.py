"""Compare precision on exact cancellation and random nonconstant parameters on Blackhole."""
import json
from pathlib import Path
import torch
import torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops

def vector(a,b):
    prod=a.unsqueeze(-1)*b.unsqueeze(0)
    while prod.shape[1]>1:
        prod=prod[:,0::2,:]+prod[:,1::2,:]
    return prod[:,0,:]

def summary(a,b):
    assert a.dtype==b.dtype==torch.float32
    d=(a-b).abs()
    return dict(values=d.numel(),mae=d.mean(dtype=torch.float32).item(),maximum=d.max().item(),unequal=(a!=b).sum().item(),nonfinite=(~torch.isfinite(d)).sum().item())

def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    dev=torch_xla.device()
    result={}
    with torch.no_grad():
        for case in ['cancellation','dense']:
            if case=='cancellation':
                a=torch.zeros(32,64);b=torch.zeros(64,32)
                for i in range(16):
                    a[i,0]=1.+2.**-(8+i);a[i,1]=1.
                b[0,:]=1.;b[1,:]=-1.
            else:
                g=torch.Generator().manual_seed(20261129)
                a=torch.randn(32,64,generator=g);b=torch.randn(64,32,generator=g)
            x=a.to(dev);y=b.to(dev)
            torch_xla.sync(wait=True)
            ref=vector(a,b)
            row={}
            for name,fn in [('matrix',torch.mm),('vector',vector)]:
                out=fn(x,y)
                hlo=xm.get_stablehlo([out])
                Path(f'{case}-{name}.mlir').write_text(hlo)
                val=out.cpu()
                row[name]={'cpu_pairwise':summary(ref,val),'cpu_blas':summary(a@b,val),'dtype':str(val.dtype),'dot_general':hlo.count('stablehlo.dot_general')}
                if case=='cancellation':
                    row[name]['retained_exact_k']=[8+i for i in range(16) if val[i,0]==ref[i,0]]
                    row[name]['output']=val[:16,0].tolist()
            result[case]=row
    result['fallback_ops']=executed_fallback_ops();result['chip_visible']=__import__('os').environ['TT_VISIBLE_DEVICES']
    Path('result.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
