"""Isolate 2^-k residuals cancelled by a two-term projection, with exact FP32 closed-form answers."""
import numpy as np
import torch
from decplm_mujoco.backend import pairwise_mm
from precision_contract import fp32
from resident_ppo import cpu

def run(e):
    powers=list(range(1,24))
    data=torch.ones(32,32,dtype=torch.float32)
    for i,k in enumerate(powers):
        data[i,0]=1.+2.**-k
    w=torch.zeros(32,32,dtype=torch.float32)
    w[0,0]=1.;w[1,0]=-1.
    x=data.to(e.device); weight=w.to(e.device)
    native=fp32(x@weight,'native probe'); red=fp32(pairwise_mm(x,weight),'pairwise probe')
    e.ir([native],'lowbits-native.mlir');e.ir([red],'lowbits-vector.mlir')
    e.sync()
    n=cpu(native)[:len(powers),0];v=cpu(red)[:len(powers),0]
    ref=fp32((data@w)[:len(powers),0],'CPU probe')
    expected=torch.tensor([2.**-k for k in powers],dtype=torch.float32)
    assert torch.equal(ref,expected)
    def hex32(z):
        return format(z.numpy().view(np.uint32).item(),'08x')
    return dict(shape=[32,32],calculation='(1+2^-k)*1 + 1*(-1) + zeros; expected=2^-k',precision='torch.float32 for storage, operands, CPU and TT result',native_exact=int((n==expected).sum()),vector_exact=int((v==expected).sum()),n=len(powers),
                rows=[dict(k=k,expected=expected[i].item(),cpu=ref[i].item(),native=n[i].item(),vector=v[i].item(),expected_hex=hex32(expected[i]),native_hex=hex32(n[i]),vector_hex=hex32(v[i])) for i,k in enumerate(powers)])
