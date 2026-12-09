"""Exercise the same vector worker at the real final-projection dimension, retaining low mantissa bits."""
import json
import os
from pathlib import Path
import sys
import torch
from vector_backend import TTBackend
base=Path(os.environ['FP32_RUN'])
dims={'pi0_torch':(50,1024,32),'oft_torch':(8,4096,7),'adapter_torch':(8,896,7),'merge_tall':(8,896,7)}
a,k,b=dims[sys.argv[1]]
x=torch.zeros(a,k,dtype=torch.float32)
w=torch.zeros(k,b,dtype=torch.float32)
x[:,0],x[:,1]=1+2**-20,1
w[0,:],w[1,:]=1,-1
be=TTBackend()
try:
 actual=be.mm(x,w)
 expected=torch.full((a,b),2**-20,dtype=torch.float32)
 err=(actual-expected).abs()
 assert actual.dtype==torch.float32 and torch.all(err==0)
 (base/'low_bits.json').write_text(json.dumps(dict(model=sys.argv[1],geometry=[a,k,b],device=os.environ['TT_VISIBLE_DEVICES'],
         expected=2**-20,first=actual[0,0].item(),num_values=actual.numel(),exact=(actual==expected).sum().item(),
         maximum_error_fp32=err.max().item()),indent=2))
finally:be.close()
