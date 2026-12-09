"""Replay the identical LayerNorm, synchronize all outputs before host copies."""
import json
from pathlib import Path
import torch
import torch_xla
from torch_xla.core import xla_model as xm

def main():
    root=Path(__file__).resolve().parent
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4',
                                         'fp32_dest_acc_en':'true','export_path':str(root/'ir')})
    dev=torch_xla.device()
    base=torch.randn(102,1,512,generator=torch.Generator().manual_seed(310))
    w,b=torch.ones(512).to(dev),torch.zeros(512).to(dev)
    rows=[]
    for offset,scale in ((4,1),(4,1),(4,1),(0,1),(0,1),(4,1),(0,2),(0,2),(0,1),(0,1)):
        x=base*scale+offset
        ref,mref,rref=torch.native_layer_norm(x,(512,),torch.ones(512),torch.zeros(512),1e-5)
        xx=x.to(dev)
        y,m,r=torch.native_layer_norm(xx,(512,),w,b,1e-5)
        torch_xla.sync(wait=True)
        y,m,r=[t.cpu() for t in (y,m,r)]
        rstd=(y.std(-1,unbiased=False)/ref.std(-1,unbiased=False)).flatten()
        bias=(y-ref*rstd[:,None,None]).mean(-1).flatten()
        rows.append(dict(offset=offset,scale=scale,output_max_error=float((y-ref).abs().max()),
                         output_mae=float((y-ref).abs().mean()),returned_mean_max_error=float((m-mref).abs().max()),
                         returned_rstd_max_error=float((r-rref).abs().max()),output_first_row_gain=float(rstd[0]),
                         output_first_row_shift=float(bias[0]),previous_same_input_difference=
                         float((y-previous_y).abs().max()) if len(rows)>0 and torch.equal(x,previous_x) else None))
        previous_x,previous_y=x,y
    (root/'norm-repeat.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
if __name__=='__main__':main()
