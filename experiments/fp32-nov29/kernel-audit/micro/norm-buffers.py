"""Replay the exact TTNN shape with distinct vs aliased statistic/affine buffers."""
from pathlib import Path
import json
import torch
import ttnn

def upload(x,device):
    return ttnn.from_torch(x,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)

def error(value,ref):
    diff=(value-ref).abs()
    return {'mae':float(diff.mean()),'maximum':float(diff.max())}

def main():
    device=ttnn.open_device(device_id=0)
    opts=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,fp32_dest_acc_en=True)
    x=4+torch.randn(102,1,512,generator=torch.Generator().manual_seed(310))
    ref=torch.nn.functional.layer_norm(x,(512,)).reshape(1,102,16,32)
    tx=upload(x.reshape(1,102,16,32),device)
    zero=torch.zeros(1,102,1,1)
    one=torch.ones_like(zero)
    result={}
    for shared in (False, True):
        mean,var=upload(zero,device),upload(one,device)
        weight,bias=(var,mean) if shared else (upload(one,device),upload(zero,device))
        rows=[]
        for i in range(3):
            y=ttnn.batch_norm(tx,running_mean=mean,running_var=var,training=True,eps=1.e-5,momentum=1.,
                              weight=weight,bias=bias,compute_kernel_config=opts)
            yy=ttnn.to_torch(y).float()
            rows.append(dict(output=error(yy,ref),change=error(yy,previous) if i else None,
                             readback_bias_first=float(ttnn.to_torch(bias).flatten()[0]),
                             readback_weight_first=float(ttnn.to_torch(weight).flatten()[0])))
            previous=yy
        result['shared' if shared else 'distinct']=rows
    ttnn.close_device(device)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
