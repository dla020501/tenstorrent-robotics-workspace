"""Exercise public TTNN gradient APIs on a zero slice and an exact nonzero control."""
from importlib.metadata import version
from pathlib import Path
import json
import torch
import ttnn

def compare(actual, reference, special):
    actual = actual.detach().cpu().to(torch.float64)
    reference = reference.detach().cpu().to(torch.float64)
    assert actual.shape == reference.shape
    delta = (actual-reference).abs()
    finite = actual.isfinite()
    finite_error = delta[finite]
    return dict(elements=actual.numel(), reference_nonfinite=int((~reference.isfinite()).sum()),
                device_nonfinite=int((~finite).sum()), mismatches_over_0p02=int(((delta>0.02)|~finite).sum()),
                special_elements=int(special.sum()), special_nonfinite=int((~finite[special]).sum()),
                special_ref_first=float(reference[special][0]),special_device_first=str(float(actual[special][0])),
                finite_max_error=float(finite_error.max()) if finite_error.numel() else None)

def upload(t, dtype, device):
    return ttnn.from_torch(t,dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device)

def measure(name, dtype, device):
    x=torch.ones(1,1,32,32)
    if name.startswith('prod'):
        x[...,1]=2
        if name.endswith('one_zero'):x[...,0]=0.
        special=torch.zeros_like(x,dtype=torch.bool)
        special[...,0]=True
        x.requires_grad_(True)
        y=x.prod(dim=3,keepdim=True)
        a=ttnn.prod_bw(upload(torch.ones_like(y),dtype,device),upload(x.detach(),dtype,device),dim=3)[0]
    elif name.startswith('norm'):
        if name.endswith('zero_row'):x[...,0,:]=0.
        special=torch.zeros_like(x,dtype=torch.bool)
        special[...,0,:]=True
        x.requires_grad_(True)
        y=torch.linalg.vector_norm(x,ord=2,dim=3,keepdim=True)
        kwargs=dict(p=2.0,dim=[3],keepdim=True)
        # The rounded CPU norm is also transferred as an input to isolate backward.
        a=ttnn.operations.moreh.norm_backward(upload(x.detach(),dtype,device),upload(y.detach(),dtype,device),
                 upload(torch.ones_like(y),dtype,device),**kwargs)
    else:
        x[...,0]=-2.
        x[...,1]=0.
        special=x<0
        x.requires_grad_(True)
        y=x.pow(2.)
        a=ttnn.pow_bw(upload(torch.ones_like(y),dtype,device),upload(x.detach(),dtype,device),2.)[0]
    y.backward(torch.ones_like(y))
    return compare(ttnn.to_torch(a).float(),x.grad,special)

def main():
    release=version('ttnn')
    report={'wheel':release,'torch':torch.__version__,'device':'Blackhole, TT_VISIBLE_DEVICES=15','shape':[1,1,32,32],
            'reference':'CPU FP32 autograd; exactly representable x and upstream gradients; norm output is rounded to selected device dtype for backward','results':{}}
    dest=Path(__file__).resolve().parent/('reduction-'+release+'.json')
    device=ttnn.open_mesh_device(ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        for name in ('prod_nonzero','prod_one_zero','norm_nonzero','norm_zero_row','pow_negative'):
            for label,dtype in [('BF16',ttnn.bfloat16),('FP32',ttnn.float32)]:
                key=name+'_'+label
                try:
                    report['results'][key]=measure(name,dtype,device)
                except (RuntimeError,TypeError,AttributeError) as e:
                    report['results'][key]={'error':str(e).split('backtrace')[0].split('Backtrace')[0][:1300]}
                dest.write_text(json.dumps(report,indent=2,allow_nan=False))
                print(key,report['results'][key],flush=True)
    finally:
        ttnn.close_mesh_device(device)
if __name__=='__main__':main()
