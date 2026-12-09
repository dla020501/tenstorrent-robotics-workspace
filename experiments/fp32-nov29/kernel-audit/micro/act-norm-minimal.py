"""Small FP32 replay of the native LayerNorm path, independent of the ACT checkpoint."""
import json
from pathlib import Path
import torch
import torch_xla
from torch_xla.core import xla_model as xm

def error(a,b):
    diff=(a.detach().cpu().double()-b.double()).abs()
    finite=diff.isfinite()
    return {'mae':float(diff[finite].mean()) if finite.any() else None,
            'max':float(diff[finite].max()) if finite.any() else None,'nonfinite':int((~finite).sum())}

def main():
    output=Path(__file__).resolve().parent
    options={'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'}
    torch_xla.set_custom_compile_options(options)
    dev=torch_xla.device()
    report={'run':'Blackhole 15, native_layer_norm, epsilon 1e-5, affine weight 1 and bias 0',
            'options':options,'cases':[]}
    for rows,offset in ((1,0.),(32,0.),(102,0.),(102,4.),(302,0.),(100,0.)):
        x=offset+torch.randn(rows,1,512,generator=torch.Generator().manual_seed(310))
        w,b=torch.ones(512),torch.zeros(512)
        xx,ww,bb=x.to(dev),w.to(dev),b.to(dev)
        y,m,r=torch.native_layer_norm(xx,(512,),ww,bb,1e-5)
        if rows==102 and offset==0:
            (output/'minimal-layernorm.mlir').write_text(xm.get_stablehlo([y,m,r]))
        ref,mean,rstd=torch.native_layer_norm(x,(512,),w,b,1e-5)
        # Inspect both the returned statistics and the normalization actually applied to each row.
        yy=y.cpu()
        result=dict(rows=rows,offset=offset,output=error(yy,ref),mean=error(m,mean),rstd=error(r,rstd),
                    output_row_std=[float(v) for v in yy.std(-1,unbiased=False).flatten()[:8]])
        report['cases'].append(result)
        print(rows,offset,result['output'],flush=True)
        (output/'minimal-layernorm.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()
